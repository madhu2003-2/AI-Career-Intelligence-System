"""
ai_job_ranking.py  (v2)

AI Career Intelligence System
--------------------------------
Read-only integration of rule-based matching + semantic AI ranking.

New in v2:
    * CLI options: weights, top-k, minimum score, filters
      (location / job type / seniority)
    * Real old-vs-new ranking comparison (rank movement)
    * Skill-gap analysis per job + "skills to learn" summary
    * Two-stage candidate generation before semantic reranking
      (Top-N existing ranking + minimum matched-skill gate)
    * Configurable semantic/existing weights inside the gated pool
    * Graceful fallback if the semantic model fails (or --no-semantic)
    * Export results to CSV and/or JSON
    * Summary statistics (tier distribution, biggest movers)
    * None-safe display code

Does NOT modify any database data or other project files.

Examples:
    python ai_job_ranking.py resume.docx
    python ai_job_ranking.py resume.docx --candidate-pool-size 100 --min-matched-skills 3
    python ai_job_ranking.py resume.docx --base-weight 0.3 --top-k 10
    python ai_job_ranking.py resume.docx --location Hyderabad --min-score 40
    python ai_job_ranking.py resume.docx --export-csv out.csv --export-json out.json
    python ai_job_ranking.py resume.docx --no-semantic
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import getpass
import json
import logging
import os
import sys
from collections import Counter
from typing import Any, Optional

from job_matching_engine import calculate_job_matches
from semantic_job_matcher import (
    SemanticMatcher,
    MAX_JOBS_PER_BATCH,
)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_BASE_WEIGHT = 0.30          # existing score; semantic weight = 0.70
DEFAULT_CANDIDATE_POOL_SIZE = 100   # stage 1: top existing-score jobs
DEFAULT_MIN_MATCHED_SKILLS = 3      # stage 2: explicit skill gate
DEFAULT_TOP_K = 20
DETAIL_COUNT = 10
MISSING_SKILLS_SHOWN = 5            # per job in detail view
LEARNING_PRIORITY_COUNT = 10        # in "skills to learn" summary

logger = logging.getLogger(__name__)


# ============================================================
# DATABASE
# ============================================================

def get_db_config() -> dict[str, Any]:
    """Read MySQL config from env vars; ask for the password if missing."""

    password = os.environ.get("DB_PASSWORD")

    if password is None:
        password = getpass.getpass("Enter MySQL password: ")

    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": int(os.environ.get("DB_PORT", "3306")),
        "user": os.environ.get("DB_USER", "root"),
        "password": password,
        "database": os.environ.get("DB_NAME", "ai_career"),
    }


@contextlib.contextmanager
def db_cursor():
    """Open a MySQL dictionary cursor and always close it."""

    try:
        import mysql.connector
        from mysql.connector import Error as MySQLError
    except ImportError as exc:
        raise RuntimeError(
            "mysql-connector-python is required. Install it with:\n"
            "pip install mysql-connector-python"
        ) from exc

    connection = None
    cursor = None

    try:
        connection = mysql.connector.connect(**get_db_config())
        cursor = connection.cursor(dictionary=True)
        yield cursor

    except MySQLError as exc:
        raise RuntimeError(f"MySQL error: {exc}") from exc

    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


# ============================================================
# RESUME / CANDIDATE
# ============================================================

def get_resume_for_path(cursor, resume_path: str) -> dict:
    """Find the registered resume by exact file path."""

    cursor.execute(
        """
        SELECT resume_id, candidate_id, extracted_text
        FROM resumes
        WHERE file_path = %s
        ORDER BY resume_id DESC
        LIMIT 1
        """,
        (resume_path,),
    )

    row = cursor.fetchone()

    if row is None:
        raise ValueError(
            "No registered resume was found for:\n"
            f"{resume_path}\n\n"
            "Run candidate_profile_cli.py "
            "with this resume first."
        )

    if not row["extracted_text"]:
        raise ValueError(
            "The resume exists in the database, "
            "but extracted_text is empty."
        )

    return row


def get_candidate_total_experience(cursor, candidate_id: int) -> float:
    """Total years of experience for the candidate."""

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


def get_candidate_skill_names(cursor, candidate_id: int) -> list[str]:
    """Names of the candidate's matching skills (for the report header)."""

    cursor.execute(
        """
        SELECT DISTINCT s.skill_name
        FROM candidate_skills cs
        JOIN skills s ON s.skill_id = cs.skill_id
        WHERE cs.candidate_id = %s
          AND s.is_matching_skill = 1
        ORDER BY s.skill_name
        """,
        (candidate_id,),
    )

    return [r["skill_name"] for r in cursor.fetchall()]


# ============================================================
# JOBS
# ============================================================

def get_matching_jobs(cursor, candidate_id: int) -> list[dict]:
    """
    Same eligible jobs as the existing matching system,
    plus job descriptions for semantic processing.
    """

    cursor.execute(
        """
        WITH required_skills AS (
            SELECT js.job_id, COUNT(*) AS total_required_skills
            FROM job_skills js
            JOIN skills s ON js.skill_id = s.skill_id
            WHERE s.is_matching_skill = 1
            GROUP BY js.job_id
        ),

        candidate_matches AS (
            SELECT
                js.job_id,
                COUNT(*) AS matched_skills,
                GROUP_CONCAT(
                    DISTINCT s.skill_name
                    ORDER BY s.skill_name
                    SEPARATOR ', '
                ) AS matched_skill_names
            FROM job_skills js
            JOIN skills s ON js.skill_id = s.skill_id
            JOIN candidate_skills cs
                ON cs.skill_id = js.skill_id
               AND cs.candidate_id = %s
            WHERE s.is_matching_skill = 1
            GROUP BY js.job_id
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
            j.job_description,

            COALESCE(cm.matched_skills, 0) AS matched_skills,
            rs.total_required_skills,

            ROUND(
                COALESCE(cm.matched_skills, 0) * 100.0
                / rs.total_required_skills,
                2
            ) AS skill_match_percentage,

            COALESCE(cm.matched_skill_names, '') AS matched_skill_names

        FROM jobs j
        JOIN required_skills rs ON j.job_id = rs.job_id
        LEFT JOIN candidate_matches cm ON j.job_id = cm.job_id
        WHERE COALESCE(cm.matched_skills, 0) > 0
        ORDER BY j.job_id
        """,
        (candidate_id,),
    )

    return cursor.fetchall()


def get_missing_skills(
    cursor,
    candidate_id: int,
) -> dict[Any, list[str]]:
    """
    NEW: for every job, the required matching skills the
    candidate does NOT have yet.

    Returns {job_id: [skill_name, ...]}
    """

    cursor.execute(
        """
        SELECT DISTINCT js.job_id, s.skill_name
        FROM job_skills js
        JOIN skills s ON s.skill_id = js.skill_id
        LEFT JOIN candidate_skills cs
            ON cs.skill_id = js.skill_id
           AND cs.candidate_id = %s
        WHERE s.is_matching_skill = 1
          AND cs.skill_id IS NULL
        ORDER BY js.job_id, s.skill_name
        """,
        (candidate_id,),
    )

    missing: dict[Any, list[str]] = {}

    for row in cursor.fetchall():
        missing.setdefault(row["job_id"], []).append(row["skill_name"])

    return missing


# ============================================================
# SEMANTIC AI
# ============================================================

def build_job_semantic_text(job: dict) -> str:
    """Job title + description (title carries strong signal)."""

    title = str(job.get("job_title") or "").strip()
    description = str(job.get("job_description") or "").strip()

    if description and description.lower() != "not available":
        return f"{title}. {description}" if title else description

    return title


def calculate_semantic_scores(
    resume_text: str,
    jobs: list[dict],
) -> dict[Any, dict]:
    """
    Calculate semantic similarity for the gated candidate jobs, in batches.

    Returns {job_id: {"similarity", "semantic_score", "semantic_tier"}}
    """

    matcher = SemanticMatcher()
    results: dict[Any, dict] = {}

    total_jobs = len(jobs)
    total_batches = (
        total_jobs + MAX_JOBS_PER_BATCH - 1
    ) // MAX_JOBS_PER_BATCH

    print("\n" + "=" * 80)
    print("SEMANTIC AI ANALYSIS")
    print("=" * 80)
    print(f"Jobs to analyze : {total_jobs}")
    print("Ranking stage   : semantic reranking inside the gated pool")
    print(f"Batch size      : {MAX_JOBS_PER_BATCH}")

    skipped = 0

    for start in range(0, total_jobs, MAX_JOBS_PER_BATCH):
        end = min(start + MAX_JOBS_PER_BATCH, total_jobs)
        batch_number = start // MAX_JOBS_PER_BATCH + 1

        semantic_jobs = []

        for job in jobs[start:end]:
            text = build_job_semantic_text(job)

            if not text:
                skipped += 1
                continue

            semantic_jobs.append(
                {
                    "job_id": job["job_id"],
                    "job_title": job["job_title"],
                    "description": text,
                }
            )

        print(
            f"Processing batch {batch_number}/{total_batches}: "
            f"jobs {start + 1}-{end}"
        )

        if not semantic_jobs:
            continue

        for row in matcher.rank_jobs(resume_text, semantic_jobs):
            results[row["job_id"]] = {
                "similarity": row["similarity"],
                "semantic_score": row["semantic_score"],
                "semantic_tier": row["semantic_tier"],
            }

    print(f"\nSemantic scores calculated: {len(results)}")

    if skipped:
        print(f"Jobs skipped (no title/description): {skipped}")

    return results


# ============================================================
# COMBINE + COMPARE
# ============================================================

def combine_scores(
    baseline_results: list[dict],
    semantic_results: dict[Any, dict],
    jobs: list[dict],
    missing_skills: dict[Any, list[str]],
    base_weight: float,
    global_baseline_results: Optional[list[dict]] = None,
) -> list[dict]:
    """
    Combine semantic AI with the existing score inside the gated pool.

    AI Enhanced Score =
        existing * base_weight
        + semantic * (1 - base_weight)

    When global_baseline_results is supplied, baseline_rank and rank_change
    are measured against the original full eligible-job ranking. This keeps
    rank movement meaningful even though semantic AI only sees the gated
    candidate pool.

    Adds:
        baseline_rank, ai_rank, rank_change  (+ = moved up)
        job metadata (location, job_type, seniority, salary, ...)
        missing_skills
    """

    semantic_weight = 1.0 - base_weight
    jobs_by_id = {j["job_id"]: j for j in jobs}

    # Use the full eligible-job ranking for the original baseline rank.
    rank_source = (
        global_baseline_results
        if global_baseline_results is not None
        else baseline_results
    )

    baseline_sorted = sorted(
        rank_source,
        key=lambda r: (-r["final_score"], r["job_id"]),
    )

    baseline_rank = {
        r["job_id"]: i for i, r in enumerate(baseline_sorted, start=1)
    }

    meta_fields = (
        "job_title", "company", "location", "job_type", "seniority",
        "experience_required", "salary_min", "salary_max",
    )

    combined = []

    for row in baseline_results:
        job_id = row["job_id"]
        semantic = semantic_results.get(job_id)
        job = jobs_by_id.get(job_id, {})

        if semantic is None:
            semantic_score = None
            final = float(row["final_score"])
        else:
            semantic_score = float(semantic["semantic_score"])
            final = (
                row["final_score"] * base_weight
                + semantic_score * semantic_weight
            )

        merged = dict(row)

        for field in meta_fields:
            if merged.get(field) is None and field in job:
                merged[field] = job[field]

        merged.update(
            {
                "semantic_similarity": (
                    semantic["similarity"] if semantic else None
                ),
                "semantic_score": semantic_score,
                "semantic_tier": (
                    semantic["semantic_tier"] if semantic else "Unavailable"
                ),
                "ai_enhanced_score": round(final, 2),
                "baseline_rank": baseline_rank.get(job_id),
                "missing_skills": missing_skills.get(job_id, []),
            }
        )

        combined.append(merged)

    combined.sort(
        key=lambda r: (
            -r["ai_enhanced_score"],
            -r["final_score"],
            r["job_id"],
        )
    )

    for rank, row in enumerate(combined, start=1):
        row["ai_rank"] = rank
        row["rank_change"] = (row["baseline_rank"] or rank) - rank

    return combined



def select_candidate_pool(
    baseline_results: list[dict],
    jobs: list[dict],
    candidate_pool_size: int,
    min_matched_skills: int,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Stage 1 + Stage 2 candidate generation.

    Stage 1:
        Keep the top candidate_pool_size jobs by the existing score.

    Stage 2:
        Keep only jobs with at least min_matched_skills explicitly matched
        skills.

    Returns:
        candidate_pool_results
            Top-N baseline jobs before the skill gate.

        gated_baseline_results
            Baseline results that pass the explicit skill gate.

        gated_jobs
            Job records corresponding to the gated results.
    """

    if candidate_pool_size < 1:
        raise ValueError("candidate_pool_size must be at least 1.")

    if min_matched_skills < 1:
        raise ValueError("min_matched_skills must be at least 1.")

    baseline_sorted = sorted(
        baseline_results,
        key=lambda r: (-r["final_score"], r["job_id"]),
    )

    candidate_pool_results = baseline_sorted[:candidate_pool_size]

    gated_baseline_results = [
        row
        for row in candidate_pool_results
        if int(row.get("matched_skills") or 0) >= min_matched_skills
    ]

    gated_ids = {row["job_id"] for row in gated_baseline_results}

    gated_jobs = [
        job
        for job in jobs
        if job["job_id"] in gated_ids
    ]

    return (
        candidate_pool_results,
        gated_baseline_results,
        gated_jobs,
    )


def apply_filters(
    results: list[dict],
    min_score: float,
    location: Optional[str],
    job_type: Optional[str],
    seniority: Optional[str],
) -> list[dict]:
    """
    NEW: filter results. Original ranks are kept so that
    rank movement stays meaningful.
    """

    def contains(value: Any, needle: Optional[str]) -> bool:
        if not needle:
            return True
        return needle.lower() in str(value or "").lower()

    return [
        r for r in results
        if r["ai_enhanced_score"] >= min_score
        and contains(r.get("location"), location)
        and contains(r.get("job_type"), job_type)
        and contains(r.get("seniority"), seniority)
    ]


# ============================================================
# DISPLAY
# ============================================================

def trunc(value: Any, width: int) -> str:
    return str(value if value is not None else "N/A")[:width]


def fmt_change(change: int) -> str:
    if change > 0:
        return f"+{change}"
    if change < 0:
        return str(change)
    return "="


def fmt_salary(row: dict) -> str:
    lo, hi = row.get("salary_min"), row.get("salary_max")

    if lo is None and hi is None:
        return "Not listed"
    if lo is not None and hi is not None:
        return f"{lo} - {hi}"
    return str(lo if lo is not None else hi)


def display_header(
    candidate_id: int,
    resume_id: Any,
    years: float,
    skills: list[str],
    eligible: int,
    base_weight: float,
    candidate_pool_size: int,
    min_matched_skills: int,
) -> None:

    print("\n" + "=" * 80)
    print("AI JOB RANKING INTEGRATION TEST (v3 - TWO STAGE)")
    print("=" * 80)
    print(f"Candidate ID   : {candidate_id}")
    print(f"Resume ID      : {resume_id}")
    print(f"Experience     : {years} years")
    print(f"Matching skills: {len(skills)}")

    if skills:
        print(f"                 {', '.join(skills)}")

    print(f"Eligible jobs  : {eligible}")
    print(f"Candidate pool : Top {candidate_pool_size} by existing score")
    print(f"Skill gate     : >= {min_matched_skills} matched skills")
    print(
        f"Weights        : existing={base_weight:.0%}, "
        f"semantic={1 - base_weight:.0%}"
    )


def display_baseline_top(baseline_results: list[dict], top_k: int) -> None:

    print("\n" + "=" * 110)
    print("TOP JOBS - EXISTING RULE-BASED RANKING")
    print("=" * 110)

    ordered = sorted(
        baseline_results, key=lambda r: (-r["final_score"], r["job_id"])
    )

    for rank, row in enumerate(ordered[:top_k], start=1):
        print(
            f"{rank:2d}. {trunc(row['job_title'], 45):45} "
            f"Score={row['final_score']:6.2f}% "
            f"Skills={row['skill_match_percentage']:6.2f}%"
        )


def display_ai_top(results: list[dict], top_k: int) -> None:

    print("\n" + "=" * 110)
    print("TOP JOBS - AI-ENHANCED RANKING  (Move = change vs. existing rank)")
    print("=" * 110)

    if not results:
        print("No jobs matched the selected filters.")
        return

    for row in results[:top_k]:
        sem = row["semantic_score"]
        sem_txt = f"{sem:6.2f}%" if sem is not None else "   N/A "

        print(
            f"{row['ai_rank']:3d}. {trunc(row['job_title'], 38):38} "
            f"Existing={row['final_score']:6.2f}% "
            f"AI={sem_txt} "
            f"Final={row['ai_enhanced_score']:6.2f}% "
            f"Move={fmt_change(row['rank_change']):>4}"
        )


def display_top_detail(results: list[dict]) -> None:

    print("\n" + "=" * 110)
    print(f"AI-ENHANCED TOP {DETAIL_COUNT} DETAILS")
    print("=" * 110)

    for row in results[:DETAIL_COUNT]:
        print("\n" + "-" * 110)
        print(f"AI Rank              : {row['ai_rank']} "
              f"(existing rank {row['baseline_rank']}, "
              f"move {fmt_change(row['rank_change'])})")
        print(f"Job ID               : {row['job_id']}")
        print(f"Job Title            : {row['job_title']}")
        print(f"Company              : {row.get('company') or 'N/A'}")
        print(f"Location / Type      : {row.get('location') or 'N/A'} / "
              f"{row.get('job_type') or 'N/A'}")
        print(f"Seniority / Exp req. : {row.get('seniority') or 'N/A'} / "
              f"{row.get('experience_required') or 'N/A'}")
        print(f"Salary               : {fmt_salary(row)}")
        print(f"Existing Match Score : {row['final_score']:.2f}%")

        if row["semantic_score"] is not None:
            print(f"Semantic AI Score    : {row['semantic_score']:.2f}%")
            print(f"Semantic Tier        : {row['semantic_tier']}")
        else:
            print("Semantic AI Score    : Unavailable")

        print(f"AI Enhanced Score    : {row['ai_enhanced_score']:.2f}%")
        print(
            f"Matched Skills       : {row['matched_skills']}/"
            f"{row['total_required_skills']} "
            f"({row['skill_match_percentage']:.2f}%)"
        )

        if row.get("matched_skill_names"):
            print(f"  You have           : {row['matched_skill_names']}")

        missing = row["missing_skills"]

        if missing:
            shown = ", ".join(missing[:MISSING_SKILLS_SHOWN])
            extra = len(missing) - MISSING_SKILLS_SHOWN
            suffix = f" (+{extra} more)" if extra > 0 else ""
            print(f"  Skill gap          : {shown}{suffix}")
        else:
            print("  Skill gap          : none - all required skills covered")


def display_summary(results: list[dict], top_k: int) -> None:
    """NEW: tier distribution, biggest movers, skills to learn."""

    if not results:
        return

    print("\n" + "=" * 110)
    print("SUMMARY")
    print("=" * 110)

    scores = [r["ai_enhanced_score"] for r in results]
    print(
        f"Jobs shown: {len(results)} | "
        f"avg final score: {sum(scores) / len(scores):.2f}% | "
        f"best: {max(scores):.2f}%"
    )

    tiers = Counter(r["semantic_tier"] for r in results)
    print("\nSemantic tier distribution:")
    for tier, count in tiers.most_common():
        print(f"  {tier:15} {count}")

    movers_up = sorted(results, key=lambda r: -r["rank_change"])[:3]
    movers_down = sorted(results, key=lambda r: r["rank_change"])[:3]

    print("\nBiggest rank gains from AI:")
    for r in movers_up:
        if r["rank_change"] > 0:
            print(f"  {fmt_change(r['rank_change']):>4}  "
                  f"{trunc(r['job_title'], 50)} ({trunc(r.get('company'), 25)})")

    print("\nBiggest rank drops from AI:")
    for r in movers_down:
        if r["rank_change"] < 0:
            print(f"  {fmt_change(r['rank_change']):>4}  "
                  f"{trunc(r['job_title'], 50)} ({trunc(r.get('company'), 25)})")

    gap_counter: Counter = Counter()
    for r in results[:top_k]:
        gap_counter.update(r["missing_skills"])

    if gap_counter:
        print(f"\nSkills to learn (most common gaps in your top {top_k}):")
        for skill, count in gap_counter.most_common(LEARNING_PRIORITY_COUNT):
            print(f"  {skill:30} needed by {count} job(s)")


# ============================================================
# EXPORT
# ============================================================

EXPORT_FIELDS = [
    "ai_rank", "baseline_rank", "rank_change", "job_id", "job_title",
    "company", "location", "job_type", "seniority", "experience_required",
    "salary_min", "salary_max", "final_score", "semantic_score",
    "semantic_tier", "ai_enhanced_score", "matched_skills",
    "total_required_skills", "skill_match_percentage",
    "matched_skill_names", "missing_skills",
]


def export_csv(results: list[dict], path: str) -> None:

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        writer.writeheader()

        for row in results:
            out = {k: row.get(k) for k in EXPORT_FIELDS}
            out["missing_skills"] = ", ".join(row.get("missing_skills", []))
            writer.writerow(out)

    print(f"CSV exported  : {path}")


def export_json(results: list[dict], path: str) -> None:

    data = [{k: r.get(k) for k in EXPORT_FIELDS} for r in results]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)

    print(f"JSON exported : {path}")


# ============================================================
# MAIN
# ============================================================

def run_ai_ranking(args: argparse.Namespace) -> None:

    # When semantic AI is enabled, use the tested two-stage defaults:
    # Top 100 existing-score candidates -> 3+ matched-skill gate
    # -> semantic reranking with 70% semantic / 30% existing.
    base_weight = args.base_weight

    with db_cursor() as cursor:
        resume = get_resume_for_path(cursor, args.resume_path)
        candidate_id = int(resume["candidate_id"])
        resume_text = str(resume["extracted_text"])

        years = get_candidate_total_experience(cursor, candidate_id)
        skills = get_candidate_skill_names(cursor, candidate_id)
        jobs = get_matching_jobs(cursor, candidate_id)
        missing = get_missing_skills(cursor, candidate_id)

        # --------------------------------------------------------
        # Add the fields required by job_matching_engine
        # --------------------------------------------------------
        for job in jobs:
            job_id = job["job_id"]

            missing_for_job = missing.get(
                job_id,
                [],
            )

            job["missing_skills_count"] = len(
                missing_for_job
            )

            job["missing_skill_names"] = ", ".join(
                missing_for_job
            )

    if not jobs:
        display_header(
            candidate_id,
            resume["resume_id"],
            years,
            skills,
            0,
            1.0 if args.no_semantic else base_weight,
            args.candidate_pool_size,
            args.min_matched_skills,
        )
        print("\nNo eligible jobs found for this candidate.")
        return

    display_header(
        candidate_id,
        resume["resume_id"],
        years,
        skills,
        len(jobs),
        1.0 if args.no_semantic else base_weight,
        args.candidate_pool_size,
        args.min_matched_skills,
    )

    # ------------------------------------------------------------
    # STAGE 1: Existing rule-based ranking
    # ------------------------------------------------------------
    baseline_results = calculate_job_matches(jobs, years)
    print(f"Baseline results: {len(baseline_results)}")

    display_baseline_top(baseline_results, args.top_k)

    # ------------------------------------------------------------
    # STAGE 2A: Candidate pool
    # ------------------------------------------------------------
    candidate_pool_results, gated_baseline_results, gated_jobs = (
        select_candidate_pool(
            baseline_results,
            jobs,
            args.candidate_pool_size,
            args.min_matched_skills,
        )
    )

    print(
        "\nTwo-stage candidate generation:"
    )
    print(
        f"  Stage 1 pool      : {len(candidate_pool_results)} "
        f"(Top {args.candidate_pool_size} by existing score)"
    )
    print(
        f"  After skill gate  : {len(gated_baseline_results)} "
        f"(>= {args.min_matched_skills} matched skills)"
    )

    if not gated_baseline_results:
        print(
            "\nNo jobs passed the candidate skill gate. "
            "Lower --min-matched-skills or increase --candidate-pool-size."
        )
        return

    # ------------------------------------------------------------
    # STAGE 2B: Semantic AI reranking
    # ------------------------------------------------------------
    semantic_results: dict[Any, dict] = {}

    if args.no_semantic:
        print("\nSemantic AI skipped (--no-semantic).")
    else:
        try:
            # IMPORTANT:
            # Semantic AI sees only the gated candidate jobs, not all
            # 7,625 eligible jobs.
            semantic_results = calculate_semantic_scores(
                resume_text,
                gated_jobs,
            )
        except Exception as exc:  # model download/GPU/API failures etc.
            logger.warning(
                "Semantic AI failed (%s). Falling back to existing scores.",
                exc,
            )

    combined = combine_scores(
        gated_baseline_results,
        semantic_results,
        gated_jobs,
        missing,
        base_weight,
        global_baseline_results=baseline_results,
    )

    filtered = apply_filters(
        combined,
        args.min_score,
        args.location,
        args.job_type,
        args.seniority,
    )

    if len(filtered) != len(combined):
        print(
            f"\nFilters applied: {len(filtered)}/{len(combined)} "
            "gated jobs kept"
        )

    display_ai_top(filtered, args.top_k)
    display_top_detail(filtered)
    display_summary(filtered, args.top_k)

    if args.export_csv:
        export_csv(filtered, args.export_csv)

    if args.export_json:
        export_json(filtered, args.export_json)

    print("\n" + "=" * 80)
    print("TWO-STAGE AI RANKING TEST COMPLETED")
    print("=" * 80)


def weight_type(value: str) -> float:
    number = float(value)

    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")

    return number


def positive_int_type(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")

    return number


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Two-stage AI job ranking integration test (v3)"
    )

    parser.add_argument(
        "resume_path",
        help="Exact DOCX resume path already registered in MySQL",
    )

    parser.add_argument(
        "--base-weight",
        type=weight_type,
        default=DEFAULT_BASE_WEIGHT,
        help=(
            "Weight of the existing score inside the gated pool (0-1). "
            "Semantic weight = 1 - this. "
            f"Default {DEFAULT_BASE_WEIGHT}"
        ),
    )

    parser.add_argument(
        "--candidate-pool-size",
        type=positive_int_type,
        default=DEFAULT_CANDIDATE_POOL_SIZE,
        help=(
            "Stage-1 candidate pool size by existing score. "
            f"Default {DEFAULT_CANDIDATE_POOL_SIZE}"
        ),
    )

    parser.add_argument(
        "--min-matched-skills",
        type=positive_int_type,
        default=DEFAULT_MIN_MATCHED_SKILLS,
        help=(
            "Minimum explicitly matched skills required to enter "
            "semantic reranking. "
            f"Default {DEFAULT_MIN_MATCHED_SKILLS}"
        ),
    )

    parser.add_argument(
        "--top-k", type=positive_int_type, default=DEFAULT_TOP_K,
        help=f"Jobs to display (default {DEFAULT_TOP_K})",
    )

    parser.add_argument(
        "--min-score", type=float, default=0.0,
        help="Only show jobs with AI-enhanced score >= this",
    )

    parser.add_argument(
        "--location", help="Filter: location contains text"
    )

    parser.add_argument(
        "--job-type", help="Filter: job type contains text"
    )

    parser.add_argument(
        "--seniority", help="Filter: seniority contains text"
    )

    parser.add_argument(
        "--no-semantic", action="store_true",
        help=(
            "Skip semantic AI and rank the gated candidate pool "
            "using the existing score only"
        ),
    )

    parser.add_argument(
        "--export-csv",
        metavar="PATH",
        help="Save final gated/reranked results to CSV",
    )

    parser.add_argument(
        "--export-json",
        metavar="PATH",
        help="Save final gated/reranked results to JSON",
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Debug logging"
    )

    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:

    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    try:
        run_ai_ranking(args)
    except (ValueError, RuntimeError, OSError) as exc:
        logger.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())