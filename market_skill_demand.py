"""
Market Skill Demand Analyzer

Purpose:
Analyze skill demand across the full set of jobs that match a candidate
on at least one matching skill.

Important behavior:
    - The database query can return ALL qualifying market-demand skills.
    - The caller can use limit=None to scan the full market.
    - The display can still show only the top N skills.
    - The module does NOT ask the user for candidate_id.
    - candidate_id is supplied internally by the application.

Setup:
    Set credentials via environment variables before running:

        DB_HOST=localhost
        DB_USER=root
        DB_PASSWORD=...          # required, no hardcoded default
        DB_NAME=ai_career

    Optional:

        DB_PORT=3306
        DB_CONNECT_TIMEOUT=10
        DB_SSL_DISABLED=1
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
from typing import Any


logger = logging.getLogger(__name__)


# ============================================================
# CONFIG
# ============================================================

# Maximum number of rows that may be explicitly requested when
# a numeric limit is supplied.
MAX_LIMIT = 200

# Default number of market skills displayed on screen.
DEFAULT_DISPLAY_LIMIT = 20

# Maximum number of rows that may be displayed.
MAX_DISPLAY_LIMIT = 200

# Market-demand tier thresholds.
DEMAND_HIGH_THRESHOLD = 15.0
DEMAND_MEDIUM_THRESHOLD = 5.0


def _demand_tier(
    coverage_percentage: float,
) -> str:
    """
    Convert market coverage percentage into a demand tier.
    """

    if coverage_percentage >= DEMAND_HIGH_THRESHOLD:
        return "High"

    if coverage_percentage >= DEMAND_MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


# ============================================================
# DATABASE CONFIGURATION
# ============================================================

def _load_db_config() -> dict[str, Any]:
    """
    Load MySQL configuration from environment variables.

    DB_PASSWORD is intentionally required. There is no hardcoded
    password fallback.
    """

    password = os.getenv("DB_PASSWORD")

    if not password:
        raise RuntimeError(
            "DB_PASSWORD environment variable is not set."
        )

    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "user": os.getenv("DB_USER", "root"),
        "password": password,
        "database": os.getenv("DB_NAME", "ai_career"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "connect_timeout": int(
            os.getenv("DB_CONNECT_TIMEOUT", "10")
        ),
        "ssl_disabled": os.getenv(
            "DB_SSL_DISABLED",
            "0",
        ).strip().lower() in (
            "1",
            "true",
            "yes",
        ),
        "autocommit": True,
    }


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextlib.contextmanager
def db_cursor():
    """
    Yield a buffered dictionary cursor.

    The MySQL connector is imported lazily so that the pure
    self-test can run without requiring a live database.
    """

    try:
        import mysql.connector
        from mysql.connector import Error as MySQLError

    except ImportError as exc:

        raise RuntimeError(
            "mysql-connector-python is required to run against "
            "the database. Install it with: "
            "pip install mysql-connector-python"
        ) from exc

    config = _load_db_config()

    connection = None
    cursor = None

    try:

        connection = mysql.connector.connect(
            **config
        )

        cursor = connection.cursor(
            dictionary=True,
            buffered=True,
        )

        yield cursor

    except MySQLError as exc:

        raise RuntimeError(
            f"Database error: {exc}"
        ) from exc

    finally:

        if cursor is not None:

            try:
                cursor.close()

            except Exception:
                logger.exception(
                    "Failed to close database cursor."
                )

        if (
            connection is not None
            and connection.is_connected()
        ):

            try:
                connection.close()

            except Exception:
                logger.exception(
                    "Failed to close database connection."
                )


# ============================================================
# SQL
# ============================================================
#
# The definition of eligible matching jobs is shared between
# the market-demand query and the fallback total query.
#
# Eligible matching job:
#     A job that contains at least one matching skill belonging
#     to the candidate.
# ============================================================

_CANDIDATE_MATCHING_SKILLS_SQL = """
    SELECT DISTINCT cs.skill_id
    FROM candidate_skills cs
    INNER JOIN skills s
        ON s.skill_id = cs.skill_id
    WHERE cs.candidate_id = %s
      AND s.is_matching_skill = 1
"""


_ELIGIBLE_MATCHING_JOBS_SQL = f"""
    SELECT DISTINCT js.job_id
    FROM job_skills js
    INNER JOIN (
        {_CANDIDATE_MATCHING_SKILLS_SQL}
    ) cms
        ON cms.skill_id = js.skill_id
"""


# ============================================================
# FULL MARKET-DEMAND QUERY
# ============================================================
#
# IMPORTANT:
# There is intentionally NO LIMIT here.
#
# A LIMIT is appended dynamically only when the caller
# explicitly requests one.
#
# Therefore:
#
#     limit=None
#
# means:
#
#     scan all qualifying market-demand skills.
# ============================================================

_MARKET_SKILL_DEMAND_QUERY_BASE = f"""
    WITH candidate_skill_ids AS (

        SELECT DISTINCT cs.skill_id

        FROM candidate_skills cs

        WHERE cs.candidate_id = %s
    ),

    candidate_matching_skills AS (

        SELECT csi.skill_id

        FROM candidate_skill_ids csi

        INNER JOIN skills s
            ON s.skill_id = csi.skill_id

        WHERE s.is_matching_skill = 1
    ),

    eligible_matching_jobs AS (

        SELECT DISTINCT js.job_id

        FROM job_skills js

        INNER JOIN candidate_matching_skills cms
            ON cms.skill_id = js.skill_id
    ),

    market_skill_counts AS (

        SELECT
            js.skill_id,
            COUNT(DISTINCT js.job_id)
                AS jobs_requiring_skill

        FROM job_skills js

        INNER JOIN eligible_matching_jobs emj
            ON emj.job_id = js.job_id

        GROUP BY js.skill_id
    ),

    total_market AS (

        SELECT COUNT(*) AS total_matching_jobs

        FROM eligible_matching_jobs
    )

    SELECT
        s.skill_id,
        s.skill_name,
        msc.jobs_requiring_skill,
        tm.total_matching_jobs,

        ROUND(
            msc.jobs_requiring_skill
            / NULLIF(
                tm.total_matching_jobs,
                0
            )
            * 100,
            2
        ) AS coverage_percentage,

        CASE
            WHEN csi.skill_id IS NOT NULL
            THEN 1
            ELSE 0
        END AS candidate_has_skill

    FROM market_skill_counts msc

    INNER JOIN skills s
        ON s.skill_id = msc.skill_id

    CROSS JOIN total_market tm

    LEFT JOIN candidate_skill_ids csi
        ON csi.skill_id = s.skill_id

    WHERE s.is_matching_skill = 1

      AND msc.jobs_requiring_skill >= %s

      AND (
          %s = 0
          OR csi.skill_id IS NULL
      )

    ORDER BY
        msc.jobs_requiring_skill DESC,
        s.skill_name ASC
"""


# ============================================================
# FALLBACK TOTAL-ONLY QUERY
# ============================================================

_TOTAL_MATCHING_JOBS_QUERY = f"""
    SELECT COUNT(*) AS total_matching_jobs

    FROM (
        {_ELIGIBLE_MATCHING_JOBS_SQL}
    ) eligible_matching_jobs
"""


# ============================================================
# LIMIT VALIDATION
# ============================================================

def _validate_limit(
    limit: int | None,
) -> int | None:
    """
    Validate and normalize a result limit.

    None means:
        return all qualifying rows.

    Numeric values are capped at MAX_LIMIT.
    """

    if limit is None:
        return None

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
    ):
        raise TypeError(
            "limit must be an integer or None."
        )

    if limit <= 0:
        raise ValueError(
            "limit must be greater than 0."
        )

    if limit > MAX_LIMIT:

        logger.warning(
            "Requested limit %d exceeds maximum %d; "
            "capping to %d.",
            limit,
            MAX_LIMIT,
            MAX_LIMIT,
        )

        limit = MAX_LIMIT

    return limit


# ============================================================
# DISPLAY LIMIT VALIDATION
# ============================================================

def _validate_display_limit(
    display_limit: int,
) -> int:
    """
    Validate display_limit.
    """

    if (
        not isinstance(display_limit, int)
        or isinstance(display_limit, bool)
    ):
        raise TypeError(
            "display_limit must be an integer."
        )

    if display_limit <= 0:
        raise ValueError(
            "display_limit must be greater than 0."
        )

    if display_limit > MAX_DISPLAY_LIMIT:

        logger.warning(
            "Requested display_limit %d exceeds maximum %d; "
            "capping to %d.",
            display_limit,
            MAX_DISPLAY_LIMIT,
            MAX_DISPLAY_LIMIT,
        )

        display_limit = MAX_DISPLAY_LIMIT

    return display_limit


# ============================================================
# MARKET SKILL DEMAND
# ============================================================

def get_market_skill_demand(
    candidate_id: int,
    limit: int | None = None,
    min_frequency: int = 1,
    *,
    only_missing: bool = False,
) -> dict[str, Any]:
    """
    Analyze market-wide skill demand for the candidate's
    matching-job population.

    When limit=None, ALL qualifying market-demand skills
    are returned.

    Parameters
    ----------
    candidate_id : int
        Internal candidate ID supplied by the application.

    limit : int | None
        Maximum number of market-skill rows to return.

        None:
            Return all qualifying market skills.

        Integer:
            Return at most that many rows.

    min_frequency : int
        Minimum number of matching jobs requiring the skill.

    only_missing : bool
        If True, only skills the candidate does not already
        have are returned.

    Returns
    -------
    dict
        Contains:

            candidate_id
            total_matching_jobs
            total_skills_found
            skills
            missing_high_demand_skills
            candidate_demanded_skills
    """

    # --------------------------------------------------------
    # Validate candidate_id
    # --------------------------------------------------------

    if (
        not isinstance(candidate_id, int)
        or isinstance(candidate_id, bool)
    ):
        raise TypeError(
            "candidate_id must be an integer."
        )

    if candidate_id <= 0:

        raise ValueError(
            "candidate_id must be greater than 0."
        )

    # --------------------------------------------------------
    # Validate limit
    # --------------------------------------------------------

    limit = _validate_limit(limit)

    # --------------------------------------------------------
    # Validate frequency
    # --------------------------------------------------------

    if (
        not isinstance(min_frequency, int)
        or isinstance(min_frequency, bool)
    ):
        raise TypeError(
            "min_frequency must be an integer."
        )

    if min_frequency < 1:

        raise ValueError(
            "min_frequency must be at least 1."
        )

    # --------------------------------------------------------
    # Audit logging
    # --------------------------------------------------------

    logger.info(
        "Market skill demand requested: "
        "candidate_id=%s limit=%s "
        "min_frequency=%s only_missing=%s",
        candidate_id,
        limit,
        min_frequency,
        only_missing,
    )

    # --------------------------------------------------------
    # Database query
    # --------------------------------------------------------

    with db_cursor() as cursor:

        # Start with the unlimited query.
        query = _MARKET_SKILL_DEMAND_QUERY_BASE

        parameters: list[Any] = [
            candidate_id,
            min_frequency,
            int(only_missing),
        ]

        # Append SQL LIMIT only when a limit was explicitly
        # requested.
        if limit is not None:

            query += "\nLIMIT %s"

            parameters.append(limit)

        cursor.execute(
            query,
            tuple(parameters),
        )

        rows = cursor.fetchall()

        # ----------------------------------------------------
        # Determine total matching jobs
        # ----------------------------------------------------

        if rows:

            # Every row contains the same CROSS JOIN total.
            total_matching_jobs = int(
                rows[0]["total_matching_jobs"]
            )

        else:

            # No skill row met the filtering conditions.
            # We still determine the true matching-job count.
            cursor.execute(
                _TOTAL_MATCHING_JOBS_QUERY,
                (candidate_id,),
            )

            total_row = cursor.fetchone()

            total_matching_jobs = (
                int(
                    total_row["total_matching_jobs"]
                )
                if total_row
                else 0
            )

    # ========================================================
    # PREPARE CLEAN OUTPUT
    # ========================================================

    skills: list[dict[str, Any]] = []

    for row in rows:

        candidate_has_skill = bool(
            row["candidate_has_skill"]
        )

        coverage = float(
            row["coverage_percentage"] or 0
        )

        skills.append(
            {
                "skill_id": row["skill_id"],

                "skill_name": row["skill_name"],

                "jobs_requiring_skill": int(
                    row["jobs_requiring_skill"]
                ),

                "total_matching_jobs": int(
                    row["total_matching_jobs"]
                ),

                "coverage_percentage": coverage,

                "demand_tier": _demand_tier(
                    coverage
                ),

                "candidate_has_skill": (
                    candidate_has_skill
                ),

                "status": (
                    "Already Have"
                    if candidate_has_skill
                    else "Missing"
                ),
            }
        )

    # --------------------------------------------------------
    # Safety filtering
    # --------------------------------------------------------

    if only_missing:

        skills = [
            skill
            for skill in skills
            if not skill["candidate_has_skill"]
        ]

    # --------------------------------------------------------
    # Separate missing / existing skills
    # --------------------------------------------------------

    missing_skills = [
        skill
        for skill in skills
        if not skill["candidate_has_skill"]
    ]

    existing_skills = [
        skill
        for skill in skills
        if skill["candidate_has_skill"]
    ]

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    result = {
        "candidate_id": candidate_id,

        "total_matching_jobs": total_matching_jobs,

        # This now represents ALL rows returned for analysis.
        # When limit=None, it is the complete qualifying
        # market-demand skill set.
        "total_skills_found": len(skills),

        "skills": skills,

        "missing_high_demand_skills": (
            missing_skills
        ),

        "candidate_demanded_skills": (
            existing_skills
        ),
    }

    logger.info(
        "Market skill demand computed: "
        "candidate_id=%s "
        "total_matching_jobs=%s "
        "total_skills_found=%s",
        candidate_id,
        total_matching_jobs,
        len(skills),
    )

    return result


# ============================================================
# DISPLAY
# ============================================================

def display_market_skill_demand(
    report: dict[str, Any],
    *,
    display_limit: int = DEFAULT_DISPLAY_LIMIT,
) -> None:
    """
    Display the top market-demand skills.

    Important:
        report may contain ALL market skills.
        Only display_limit rows are printed.
    """

    display_limit = _validate_display_limit(
        display_limit
    )

    print()
    print("=" * 90)
    print("MARKET SKILL DEMAND ANALYSIS")
    print("=" * 90)

    print(
        f"Matching Jobs Analyzed : "
        f"{report['total_matching_jobs']}"
    )

    print(
        f"Market Skills Scanned  : "
        f"{report['total_skills_found']}"
    )

    print(
        f"Skills Displayed       : "
        f"{min(display_limit, report['total_skills_found'])}"
    )

    print()
    print(
        f"{'Skill':30}"
        f"{'Jobs':>8}"
        f"{'Coverage':>12}"
        f"{'Demand':>10}"
        f"{'Candidate':>18}"
    )

    print("-" * 90)

    # Only the visible rows are displayed.
    for skill in report["skills"][:display_limit]:

        print(
            f"{skill['skill_name'][:30]:30}"
            f"{skill['jobs_requiring_skill']:>8}"
            f"{skill['coverage_percentage']:>11.2f}%"
            f"{skill['demand_tier']:>10}"
            f"{skill['status']:>18}"
        )

    print()
    print("=" * 90)
    print("MISSING DEMANDED SKILLS")
    print("=" * 90)

    # Display only the missing skills among the visible
    # top-demand rows.
    displayed_missing_skills = [
        skill
        for skill in report["missing_high_demand_skills"]
        if skill in report["skills"][:display_limit]
    ]

    if not displayed_missing_skills:

        print(
            "No missing skills found in the displayed "
            "demand list."
        )

    else:

        for index, skill in enumerate(
            displayed_missing_skills,
            start=1,
        ):

            print(
                f"{index}. {skill['skill_name']} "
                f"[{skill['demand_tier']}] "
                f"-> "
                f"{skill['jobs_requiring_skill']} jobs "
                f"({skill['coverage_percentage']:.2f}%)"
            )


# ============================================================
# MAIN FUNCTION
# ============================================================

def run_market_skill_demand(
    candidate_id: int,
    limit: int | None = None,
    min_frequency: int = 1,
    *,
    only_missing: bool = False,
    display_limit: int = DEFAULT_DISPLAY_LIMIT,
) -> dict[str, Any]:
    """
    Run market skill-demand analysis.

    Recommended full-analysis mode:

        run_market_skill_demand(
            candidate_id=2,
            limit=None,
            display_limit=20,
        )

    This scans ALL qualifying market skills while displaying
    only the top 20.
    """

    report = get_market_skill_demand(
        candidate_id=candidate_id,
        limit=limit,
        min_frequency=min_frequency,
        only_missing=only_missing,
    )

    display_market_skill_demand(
        report,
        display_limit=display_limit,
    )

    return report


# ============================================================
# EXPORT HELPERS
# ============================================================

def save_market_skill_demand_json(
    report: dict[str, Any],
    file_path: str,
) -> None:
    """
    Save the complete market skill-demand report as JSON.

    When the report was generated with limit=None, this
    contains the entire qualifying market skill set.
    """

    with open(
        file_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Exported market skill demand report to %s",
        file_path,
    )


def save_market_skill_demand_csv(
    report: dict[str, Any],
    file_path: str,
) -> None:
    """
    Export the complete market skill-demand report to CSV.
    """

    skills = report.get("skills") or []

    if not skills:

        logger.warning(
            "No skills to export."
        )

        return

    fieldnames = [
        "skill_id",
        "skill_name",
        "jobs_requiring_skill",
        "total_matching_jobs",
        "coverage_percentage",
        "demand_tier",
        "candidate_has_skill",
        "status",
    ]

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(skills)

    logger.info(
        "Exported %d skills to %s",
        len(skills),
        file_path,
    )


# ============================================================
# SELF TEST
# ============================================================

def self_test() -> None:
    """
    Structural self-test.

    No database connection is required.
    """

    sample = {
        "candidate_id": 2,

        "total_matching_jobs": 100,

        "total_skills_found": 2,

        "skills": [
            {
                "skill_id": 1,
                "skill_name": "Python",
                "jobs_requiring_skill": 80,
                "total_matching_jobs": 100,
                "coverage_percentage": 80.0,
                "demand_tier": _demand_tier(80.0),
                "candidate_has_skill": True,
                "status": "Already Have",
            },
            {
                "skill_id": 2,
                "skill_name": "Docker",
                "jobs_requiring_skill": 30,
                "total_matching_jobs": 100,
                "coverage_percentage": 30.0,
                "demand_tier": _demand_tier(30.0),
                "candidate_has_skill": False,
                "status": "Missing",
            },
        ],

        "missing_high_demand_skills": [
            {
                "skill_id": 2,
                "skill_name": "Docker",
                "jobs_requiring_skill": 30,
                "total_matching_jobs": 100,
                "coverage_percentage": 30.0,
                "demand_tier": "High",
                "candidate_has_skill": False,
                "status": "Missing",
            }
        ],

        "candidate_demanded_skills": [
            {
                "skill_id": 1,
                "skill_name": "Python",
                "jobs_requiring_skill": 80,
                "total_matching_jobs": 100,
                "coverage_percentage": 80.0,
                "demand_tier": "High",
                "candidate_has_skill": True,
                "status": "Already Have",
            }
        ],
    }

    # --------------------------------------------------------
    # Basic assertions
    # --------------------------------------------------------

    assert sample["total_matching_jobs"] == 100

    assert len(sample["skills"]) == 2

    assert (
        sample["skills"][0]["candidate_has_skill"]
        is True
    )

    assert (
        sample["skills"][1]["status"]
        == "Missing"
    )

    assert (
        sample["skills"][0]["demand_tier"]
        == "High"
    )

    assert (
        sample["skills"][1]["demand_tier"]
        == "High"
    )

    # --------------------------------------------------------
    # Demand-tier tests
    # --------------------------------------------------------

    assert _demand_tier(20.0) == "High"

    assert _demand_tier(15.0) == "High"

    assert _demand_tier(10.0) == "Medium"

    assert _demand_tier(5.0) == "Medium"

    assert _demand_tier(4.99) == "Low"

    # --------------------------------------------------------
    # Limit validation tests
    # --------------------------------------------------------

    assert _validate_limit(None) is None

    assert _validate_limit(20) == 20

    assert _validate_limit(500) == MAX_LIMIT

    try:

        _validate_limit(0)

        raise AssertionError(
            "limit=0 should have been rejected."
        )

    except ValueError:
        pass

    # --------------------------------------------------------
    # Display test
    # --------------------------------------------------------

    display_market_skill_demand(
        sample,
        display_limit=20,
    )

    # --------------------------------------------------------
    # JSON export test
    # --------------------------------------------------------

    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".json",
        delete=False,
    ) as tmp_json:

        json_path = tmp_json.name

    save_market_skill_demand_json(
        sample,
        json_path,
    )

    with open(
        json_path,
        encoding="utf-8",
    ) as file:

        reloaded = json.load(file)

    assert (
        reloaded["candidate_id"]
        == 2
    )

    os.remove(json_path)

    # --------------------------------------------------------
    # CSV export test
    # --------------------------------------------------------

    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False,
    ) as tmp_csv:

        csv_path = tmp_csv.name

    save_market_skill_demand_csv(
        sample,
        csv_path,
    )

    with open(
        csv_path,
        encoding="utf-8",
    ) as file:

        csv_rows = list(
            csv.DictReader(file)
        )

    assert len(csv_rows) == 2

    assert (
        csv_rows[0]["skill_name"]
        == "Python"
    )

    os.remove(csv_path)

    print(
        "Self-test passed."
    )


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    self_test()