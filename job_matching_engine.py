"""
job_matching_engine.py
======================

AI Career Intelligence System - Job Matching Engine

Combines:
    1. Candidate skills   (candidate_skills, skills)
    2. Job skills         (job_skills, skills)
    3. Candidate experience (candidate_experience)
    4. Job experience requirements (jobs.experience_required)

Final Match Score = (Skill Match % * 0.70) + (Experience Score % * 0.30)

    - A job is never rejected purely for an experience mismatch;
      experience only contributes a soft score (see match_score()
      in experience_matching.py for the exact curve).
    - Skills with skills.is_matching_skill = 0 are excluded from matching.
    - Only jobs with at least one matched skill are returned.

Setup:
    Requires experience_matching.py in the same directory (reused rather
    than duplicated, so the parsing rules only live in one place).

    Set credentials via environment variables before running:
        export DB_HOST=localhost
        export DB_USER=root
        export DB_PASSWORD=...          # required, no default
        export DB_NAME=ai_career

        # optional hardening:
        export DB_SSL_DISABLED=1        # only for a trusted local/dev DB;
                                         # encryption is preferred by default

Usage:
    python job_matching_engine.py                     # interactive prompt
    python job_matching_engine.py 42                   # match candidate 42
    python job_matching_engine.py 42 --limit 10
    python job_matching_engine.py 42 --min-score 50
    python job_matching_engine.py 42 --export csv
    python job_matching_engine.py 42 --export json --output results.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import os
import sys
from typing import Any, Optional

from experience_matching import (
    ExperienceRequirement,
    match_score,
    parse_experience_requirement,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# CONFIG
# ============================================================

SKILL_WEIGHT = 0.70
EXPERIENCE_WEIGHT = 0.30

# Not a bare `assert`: asserts are stripped when Python runs with -O,
# which would silently drop this invariant check along with them.
# This guard is cheap and matters, so it's a real exception instead.
if abs(SKILL_WEIGHT + EXPERIENCE_WEIGHT - 1.0) >= 1e-9:
    raise ValueError(
        "SKILL_WEIGHT and EXPERIENCE_WEIGHT must add up to 1.0"
    )


def _load_db_config() -> dict[str, Any]:
    """
    Read DB connection settings from the environment.

    Built fresh on every call (rather than once at import time) so
    that env vars set after this module is imported -- e.g. by a
    test harness, or a caller that loads .env after import -- are
    still picked up, and so the "required, no default" password
    behavior documented above actually holds every time this runs.
    """
    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "user": os.environ.get("DB_USER", "root"),
        # SECURITY: no hardcoded fallback. A literal default here
        # would silently become "the password" whenever DB_PASSWORD
        # isn't set, sitting in plain text in source control. The
        # check in db_cursor() below depends on this staying None.
        "password": os.environ.get("DB_PASSWORD"),
        "database": os.environ.get("DB_NAME", "ai_career"),
        # SECURITY: prefer an encrypted connection by default.
        # DB_SSL_DISABLED=1 opts out explicitly (e.g. a trusted
        # local-only dev database) -- it is never the default.
        "ssl_disabled": os.environ.get(
            "DB_SSL_DISABLED", "0"
        ).strip().lower() in ("1", "true", "yes"),
    }


# ============================================================
# DATABASE
# ============================================================

@contextlib.contextmanager
def db_cursor():
    """
    Yields a dictionary-cursor connection to the database and always
    closes both, even on error.

    mysql.connector is imported lazily here (not at module top level) so
    that the scoring/parsing logic in this file can be imported and unit
    tested in an environment where the connector isn't installed.
    """
    try:
        import mysql.connector
        from mysql.connector import Error as MySQLError
    except ImportError as exc:
        raise RuntimeError(
            "mysql-connector-python is required to run against the "
            "database. Install it with: pip install mysql-connector-python"
        ) from exc

    db_config = _load_db_config()

    if not db_config["password"]:
        raise RuntimeError(
            "DB_PASSWORD is not set. Export it as an environment variable "
            "before running, e.g.:\n"
            "    export DB_PASSWORD='your-password-here'\n"
            "Never hardcode database credentials in source code."
        )

    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(**db_config)
        cursor = connection.cursor(dictionary=True, buffered=True)
        yield cursor
    except MySQLError as exc:
        raise RuntimeError(f"Database error: {exc}") from exc
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


def candidate_exists(cursor, candidate_id: int) -> bool:
    cursor.execute(
        "SELECT 1 FROM candidates WHERE candidate_id = %s LIMIT 1",
        (candidate_id,),
    )
    return cursor.fetchone() is not None


def get_candidate_total_experience(cursor, candidate_id: int) -> float:
    """Sum candidate_experience.years_experience for one candidate."""
    cursor.execute(
        """
        SELECT ROUND(SUM(years_experience), 1) AS total_years
        FROM candidate_experience
        WHERE candidate_id = %s
        """,
        (candidate_id,),
    )
    row = cursor.fetchone()
    if not row or row["total_years"] is None:
        return 0.0
    return float(row["total_years"])


def get_candidate_matching_skills(cursor, candidate_id: int) -> list[dict]:
    """Candidate's skills that are allowed to participate in matching."""
    cursor.execute(
        """
        SELECT cs.skill_id, s.skill_name
        FROM candidate_skills cs
        JOIN skills s ON cs.skill_id = s.skill_id
        WHERE cs.candidate_id = %s
          AND s.is_matching_skill = 1
        ORDER BY s.skill_name
        """,
        (candidate_id,),
    )
    return cursor.fetchall()


def get_job_skill_matches(cursor, candidate_id: int) -> list[dict]:
    """
    Return one row per job that shares at least one matching skill with
    the candidate.

    In addition to the skill-match percentage, this function now returns
    the candidate's missing skills for each job.
    """
    # GROUP_CONCAT silently truncates at group_concat_max_len (MySQL's
    # default is only 1024 bytes) with no error and no indication in
    # the result -- a job with a long skill list could otherwise lose
    # names off the end of matched_skill_names / missing_skill_names
    # without anyone noticing. Raise the session limit before the
    # query that relies on it.
    cursor.execute("SET SESSION group_concat_max_len = 1000000")

    cursor.execute(
        """
        WITH candidate_matching_skills AS (
            SELECT DISTINCT cs.skill_id
            FROM candidate_skills cs
            JOIN skills s ON cs.skill_id = s.skill_id
            WHERE cs.candidate_id = %s
              AND s.is_matching_skill = 1
        ),
        job_required_skills AS (
            -- De-duplicated per (job_id, skill_id). job_skills has no
            -- verified UNIQUE constraint on that pair, so a duplicate
            -- row would otherwise double-count that skill in
            -- total_required_skills (and in matched_skills, if it's
            -- one the candidate has).
            SELECT DISTINCT js.job_id, js.skill_id
            FROM job_skills js
            JOIN skills s ON js.skill_id = s.skill_id
            WHERE s.is_matching_skill = 1
        ),
        job_skill_analysis AS (
            SELECT
                jrs.job_id,
                COUNT(*) AS total_required_skills,
                SUM(
                    CASE
                        WHEN cms.skill_id IS NOT NULL THEN 1
                        ELSE 0
                    END
                ) AS matched_skills,
                GROUP_CONCAT(
                    DISTINCT CASE
                        WHEN cms.skill_id IS NOT NULL THEN s.skill_name
                    END
                    ORDER BY s.skill_name SEPARATOR ', '
                ) AS matched_skill_names,
                GROUP_CONCAT(
                    DISTINCT CASE
                        WHEN cms.skill_id IS NULL THEN s.skill_name
                    END
                    ORDER BY s.skill_name SEPARATOR ', '
                ) AS missing_skill_names
            FROM job_required_skills jrs
            JOIN skills s ON jrs.skill_id = s.skill_id
            LEFT JOIN candidate_matching_skills cms
                ON cms.skill_id = jrs.skill_id
            GROUP BY jrs.job_id
        )
        SELECT
            j.job_id,
            j.job_title,
            j.company,
            j.location,
            j.job_type,
            j.seniority,
            j.experience_required,
            j.salary_min,
            j.salary_max,
            ja.matched_skills,
            ja.total_required_skills,
            ja.total_required_skills - ja.matched_skills AS missing_skills_count,
            ROUND(ja.matched_skills * 100.0
                  / ja.total_required_skills, 2) AS skill_match_percentage,
            COALESCE(ja.matched_skill_names, '') AS matched_skill_names,
            COALESCE(ja.missing_skill_names, '') AS missing_skill_names
        FROM jobs j
        JOIN job_skill_analysis ja ON j.job_id = ja.job_id
        WHERE ja.matched_skills > 0
        ORDER BY j.job_id
        """,
        (candidate_id,),
    )
    return cursor.fetchall()


# ============================================================
# SCORING
# ============================================================

def calculate_job_matches(
    rows: list[dict],
    candidate_years: float,
    *,
    min_score: float = 0.0,
) -> list[dict]:
    """
    Combine each job's skill_match_percentage with an experience score
    into one weighted final_score, and rank the results.

    rows: dicts as returned by get_job_skill_matches (or any dict with
    the same keys) — using dicts instead of positional tuples means a
    reordered SELECT or an added column can't silently corrupt the scoring.
    """
    results = []

    for row in rows:
        skill_score = float(row["skill_match_percentage"]) / 100.0

        requirement: ExperienceRequirement = parse_experience_requirement(
            row["experience_required"]
        )
        # match_score() returns 0-100, while the weighted formula
        # expects both components on a 0-1 scale.
        experience_score = match_score(candidate_years, requirement) / 100.0

        final_score = (skill_score * SKILL_WEIGHT) + (
            experience_score * EXPERIENCE_WEIGHT
        )
        final_score_pct = round(final_score * 100, 2)

        if final_score_pct < min_score:
            continue

        results.append(
            {
                "job_id": row["job_id"],
                "job_title": row["job_title"],
                "company": row["company"],
                "location": row["location"],
                "job_type": row["job_type"],
                "seniority": row["seniority"],
                "experience_required": row["experience_required"],
                "candidate_years": candidate_years,
                "experience_status": requirement.status,
                "experience_score": round(experience_score * 100, 2),
                "matched_skills": row["matched_skills"],
                "total_required_skills": row["total_required_skills"],
                "missing_skills_count": row["missing_skills_count"],
                "skill_match_percentage": float(row["skill_match_percentage"]),
                "final_score": final_score_pct,
                "matched_skill_names": row["matched_skill_names"],
                "missing_skill_names": row["missing_skill_names"],
                "salary_min": row["salary_min"],
                "salary_max": row["salary_max"],
            }
        )

    results.sort(
        key=lambda r: (
            -r["final_score"],
            -r["skill_match_percentage"],
            -r["matched_skills"],
            r["job_id"],
        )
    )
    return results


# ============================================================
# EXPORT
# ============================================================

def export_results_csv(results: list[dict], path: str) -> None:
    if not results:
        logger.warning("No results to export.")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    logger.info("Exported %d results to %s", len(results), path)


def export_results_json(results: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Exported %d results to %s", len(results), path)


# ============================================================
# DISPLAY
# ============================================================

def display_top_matches(results: list[dict], limit: int = 20) -> None:
    print("\n" + "=" * 110)
    print("TOP JOB MATCHES")
    print("=" * 110)

    if not results:
        print("No jobs matched the candidate's skills (or none met --min-score).")
        return

    for rank, r in enumerate(results[:limit], start=1):
        print("\n" + "-" * 110)
        print(f"Rank              : {rank}")
        print(f"Job ID            : {r['job_id']}")
        print(f"Job Title         : {r['job_title']}")
        print(f"Company           : {r['company']}")
        print(f"Location          : {r['location']}")
        print(f"Job Type          : {r['job_type']}")
        print(f"Seniority         : {r['seniority']}")
        print(f"Experience Req.   : {r['experience_required']} ({r['experience_status']})")
        print(f"Candidate Exp.    : {r['candidate_years']} years")
        print(f"Experience Score  : {r['experience_score']:.2f}%")
        print(f"Matched Skills    : {r['matched_skills']} / {r['total_required_skills']}"
              f"  ({r['skill_match_percentage']:.2f}%)")
        print(f"Final Match Score : {r['final_score']:.2f}%")
        print(f"Matched Skill Names: {r['matched_skill_names'] or 'None'}")
        print(f"Missing Skills     : {r['missing_skills_count']} -> {r['missing_skill_names'] or 'None'}")
        print(f"Salary Range      : {r['salary_min']} - {r['salary_max']}")


def display_summary(
    candidate_id: int,
    candidate_years: float,
    candidate_skill_rows: list[dict],
    all_rows: list[dict],
    results: list[dict],
) -> None:
    print("\n" + "=" * 80)
    print("MATCHING SUMMARY")
    print("=" * 80)
    print(f"Candidate ID             : {candidate_id}")
    print(f"Candidate Experience     : {candidate_years} years")
    print(f"Matching Candidate Skills: {len(candidate_skill_rows)}")
    print(f"Jobs Evaluated           : {len(all_rows)}")
    print(f"Jobs In Final Results    : {len(results)}")
    if results:
        print(f"Highest Match Score      : {results[0]['final_score']:.2f}%")
    print(f"\nScoring weights: Skill Match {SKILL_WEIGHT:.0%} / "
          f"Experience {EXPERIENCE_WEIGHT:.0%}")


# ============================================================
# CLI / MAIN
# ============================================================

def run_match(
    candidate_id: int,
    *,
    limit: int = 20,
    min_score: float = 0.0,
    export: Optional[str] = None,
    output: Optional[str] = None,
) -> list[dict]:
    """Run the full matching pipeline for one candidate and return results."""
    with db_cursor() as cursor:
        if not candidate_exists(cursor, candidate_id):
            raise ValueError(f"No candidate found with candidate_id={candidate_id}")

        candidate_years = get_candidate_total_experience(cursor, candidate_id)
        candidate_skill_rows = get_candidate_matching_skills(cursor, candidate_id)

        print("\n" + "=" * 80)
        print("CANDIDATE PROFILE FOR MATCHING")
        print("=" * 80)
        print(f"Candidate ID    : {candidate_id}")
        print(f"Total Experience: {candidate_years} years")
        print("\nMatching Skills:")
        if candidate_skill_rows:
            for row in candidate_skill_rows:
                print(f"  - {row['skill_name']} (skill_id={row['skill_id']})")
        else:
            print("  No matching skills found.")

        print("\nCalculating job skill matches...")
        all_rows = get_job_skill_matches(cursor, candidate_id)
        print(f"Jobs with at least one matching skill: {len(all_rows)}")

    print("\nCalculating final job scores...")
    results = calculate_job_matches(all_rows, candidate_years, min_score=min_score)

    display_summary(candidate_id, candidate_years, candidate_skill_rows, all_rows, results)
    display_top_matches(results, limit=limit)

    if export == "csv":
        export_results_csv(results, output or f"matches_{candidate_id}.csv")
    elif export == "json":
        export_results_json(results, output or f"matches_{candidate_id}.json")

    return results


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Career Intelligence job matcher")
    parser.add_argument(
        "candidate_id", type=int, nargs="?",
        help="Candidate ID to match (prompted interactively if omitted)",
    )
    parser.add_argument("--limit", type=int, default=20, help="Max jobs to display")
    parser.add_argument(
        "--min-score", type=float, default=0.0,
        help="Only include jobs at/above this final match score (0-100)",
    )
    parser.add_argument("--export", choices=["csv", "json"], help="Export full results to a file")
    parser.add_argument("--output", help="Output file path (default: matches_<id>.<ext>)")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()

    candidate_id = args.candidate_id
    if candidate_id is None:
        try:
            raw = input("Enter candidate_id: ").strip()
        except EOFError:
            logger.error("No candidate_id provided and no input available.")
            return 1
        try:
            candidate_id = int(raw)
        except ValueError:
            logger.error("candidate_id must be a number.")
            return 1

    try:
        run_match(
            candidate_id,
            limit=args.limit,
            min_score=args.min_score,
            export=args.export,
            output=args.output,
        )
    except ValueError as exc:
        logger.error(str(exc))
        return 1
    except RuntimeError as exc:
        logger.error(str(exc))
        return 1
    except OSError as exc:
        # Covers export failures: a bad --output path, permission
        # denied, missing directory, etc. Without this, those errors
        # would bypass the clean logger.error(...) handling above and
        # dump a raw traceback instead.
        logger.error("Could not write export file: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())