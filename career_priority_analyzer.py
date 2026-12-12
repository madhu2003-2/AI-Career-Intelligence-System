"""
Career Priority Analyzer

Purpose:
Combine market skill demand and top-job skill gaps into a
personalized learning/career-priority report.

This module does not ask the user for candidate_id.
Candidate information is supplied through existing analysis reports.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

# These match the demand thresholds used in
# market_skill_demand.py.
MARKET_HIGH_THRESHOLD = 15.0
MARKET_MEDIUM_THRESHOLD = 5.0

# Priority-score thresholds.
PRIORITY_HIGH_THRESHOLD = 70.0
PRIORITY_MEDIUM_THRESHOLD = 50.0

# Maximum number of skills returned by the final report
# (applies to both priorities and candidate_market_strengths).
MAX_LIMIT = 100

# Defense-in-depth cap on how long a skill name is allowed to be
# once normalized. Names this module receives come from other,
# already-hardened modules in this project, but this module doesn't
# itself enforce a trust boundary, so a cap here is cheap insurance.
MAX_SKILL_NAME_LENGTH = 120

# Named, validated scoring weights (Market Demand / Top-Job Gap /
# Job Relevance) instead of magic numbers baked into the formula --
# matches the pattern used for SKILL_WEIGHT/EXPERIENCE_WEIGHT in
# job_matching_engine.py and the priority weights in
# skill_gap_analyzer.py. Callers can override these per-call via the
# `weights` parameter on analyze_career_priorities().
DEFAULT_WEIGHTS: dict[str, float] = {
    "market_demand": 0.50,
    "top_job_gap": 0.30,
    "job_relevance": 0.20,
}

_REQUIRED_WEIGHT_KEYS = frozenset(DEFAULT_WEIGHTS.keys())


def _validate_weights(weights: dict[str, float]) -> dict[str, float]:
    if set(weights.keys()) != _REQUIRED_WEIGHT_KEYS:
        raise ValueError(
            "weights must have exactly these keys: "
            f"{sorted(_REQUIRED_WEIGHT_KEYS)}"
        )

    for name, value in weights.items():
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                f"weight {name!r} must be a finite, non-negative number"
            )

    total = sum(weights.values())

    if abs(total - 1.0) >= 1e-9:
        raise ValueError(
            f"weights must add up to 1.0 (got {total})"
        )

    return weights


# Not a bare `assert`: asserts are stripped when Python runs with
# -O, which would silently drop this invariant along with them.
if abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) >= 1e-9:
    raise ValueError("DEFAULT_WEIGHTS must add up to 1.0")


# ============================================================
# PURE HELPERS
# ============================================================

def _normalize_skill_name(skill_name: Any) -> str:
    """
    Normalize a skill name for comparison between reports.
    """

    if skill_name is None:
        return ""

    normalized = " ".join(
        str(skill_name).strip().lower().split()
    )

    return normalized[:MAX_SKILL_NAME_LENGTH]


def _market_demand_score(
    coverage_percentage: float,
) -> float:
    """
    Convert raw market coverage into a 0-100 demand score.

    15% coverage is treated as the high-demand reference point.
    Values above that are capped at 100.
    """

    if coverage_percentage <= 0:
        return 0.0

    score = (
        coverage_percentage
        / MARKET_HIGH_THRESHOLD
        * 100
    )

    return round(min(score, 100.0), 2)


def _priority_tier(
    priority_score: float,
) -> str:
    """
    Convert the final priority score into a tier.
    """

    if priority_score >= PRIORITY_HIGH_THRESHOLD:
        return "High"

    if priority_score >= PRIORITY_MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


def _market_demand_tier(
    coverage_percentage: float,
) -> str:
    """
    Determine the market-demand tier from raw coverage.
    """

    if coverage_percentage >= MARKET_HIGH_THRESHOLD:
        return "High"

    if coverage_percentage >= MARKET_MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


def _calculate_priority_score(
    market_score: float,
    gap_coverage: float,
    average_match_score: float,
    weights: dict[str, float],
    *,
    top_job_evidence_available: bool,
) -> tuple[float, float, str]:
    """Calculate score without treating absent gap evidence as a real zero."""

    observed: dict[str, float] = {
        "market_demand": market_score,
    }

    if top_job_evidence_available:
        observed["top_job_gap"] = gap_coverage
        observed["job_relevance"] = average_match_score

    active_weight = sum(
        weights[name]
        for name in observed
        if weights[name] > 0
    )

    if active_weight <= 0:
        return 0.0, 0.0, "No weighted evidence"

    weighted_total = sum(
        observed[name] * weights[name]
        for name in observed
    )

    score = round(
        min(max(weighted_total / active_weight, 0.0), 100.0),
        2,
    )

    evidence_coverage = round(active_weight * 100.0, 2)
    evidence_basis = (
        "Market demand + top-job evidence"
        if top_job_evidence_available
        else "Market demand only"
    )

    return score, evidence_coverage, evidence_basis


# ============================================================
# SKILL GAP EXTRACTION
# ============================================================

def _extract_skill_gap_rows(
    skill_gap_report: Any,
) -> list[dict[str, Any]]:
    """
    Extract skill-gap rows from common report formats.

    Supported forms:
        1. list of dictionaries
        2. {"skills": [...]}
        3. {"results": [...]}
        4. {"skill_gaps": [...]}
    """

    if skill_gap_report is None:
        return []

    if isinstance(skill_gap_report, list):
        return [
            row
            for row in skill_gap_report
            if isinstance(row, dict)
        ]

    if isinstance(skill_gap_report, dict):

        for key in (
            "skills",
            "results",
            "skill_gaps",
        ):

            value = skill_gap_report.get(key)

            if isinstance(value, list):

                return [
                    row
                    for row in value
                    if isinstance(row, dict)
                ]

    raise TypeError(
        "Unsupported skill_gap_report format."
    )


# ============================================================
# CAREER PRIORITY ANALYSIS
# ============================================================

def analyze_career_priorities(
    market_report: dict[str, Any],
    skill_gap_report: Any,
    *,
    limit: int = 10,
    strengths_limit: int = 25,
    min_priority_score: float = 0.0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Build a personalized skill-priority report.

    Scoring model (weights, default 50/30/20, overridable via
    `weights`):

        Market Demand Score : weights["market_demand"]
        Top-Job Gap Score    : weights["top_job_gap"]
        Job Relevance Score : weights["job_relevance"]

    Market Demand Score
        Based on market coverage percentage.
        15% market coverage is the high-demand reference.

    Top-Job Gap Score
        Percentage of analyzed top jobs where the skill is missing, only when
        that skill is present in the supplied skill-gap report.

    Job Relevance Score
        Average matching-job score from the skill-gap analyzer, only when the
        corresponding skill-gap row is available.

    Missing top-job evidence is treated as "not observed", not as zero.
    The final score is normalized over the weights for available signals.

    Only skills that are missing from the candidate profile are
    included in learning priorities.

    Parameters
    ----------
    limit : int
        Max number of learning priorities returned. Capped at MAX_LIMIT.

    strengths_limit : int
        Max number of candidate_market_strengths returned. Capped at
        MAX_LIMIT.

    min_priority_score : float
        Drop priorities scoring below this (0-100). Useful for
        cutting low-value noise out of a report.

    weights : dict, optional
        Override the default 50/30/20 split. Must have exactly the
        keys "market_demand", "top_job_gap", "job_relevance" and sum
        to 1.0.
    """

    if not isinstance(market_report, dict):
        raise TypeError(
            "market_report must be a dictionary."
        )

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError(
            "limit must be an integer."
        )

    if limit <= 0:
        raise ValueError(
            "limit must be greater than 0."
        )

    if limit > MAX_LIMIT:
        logger.warning(
            "Requested limit %d exceeds maximum %d; capping.",
            limit,
            MAX_LIMIT,
        )
        limit = MAX_LIMIT

    if (
        not isinstance(strengths_limit, int)
        or isinstance(strengths_limit, bool)
    ):
        raise TypeError(
            "strengths_limit must be an integer."
        )

    if strengths_limit <= 0:
        raise ValueError(
            "strengths_limit must be greater than 0."
        )

    if strengths_limit > MAX_LIMIT:
        logger.warning(
            "Requested strengths_limit %d exceeds maximum %d; "
            "capping.",
            strengths_limit,
            MAX_LIMIT,
        )
        strengths_limit = MAX_LIMIT

    if (
        not isinstance(min_priority_score, (int, float))
        or isinstance(min_priority_score, bool)
    ):
        raise TypeError(
            "min_priority_score must be a number."
        )

    if not (0.0 <= min_priority_score <= 100.0):
        raise ValueError(
            "min_priority_score must be between 0 and 100."
        )

    if weights is None:
        weights = DEFAULT_WEIGHTS
    else:
        weights = _validate_weights(dict(weights))

    # --------------------------------------------------------
    # MARKET DATA
    # --------------------------------------------------------

    market_rows = market_report.get("skills")

    if not isinstance(market_rows, list):
        raise ValueError(
            "market_report['skills'] must be a list."
        )

    report_total_matching_jobs = int(
        market_report.get("total_matching_jobs", 0) or 0
    )

    # Build a lookup by normalized skill name. Two different
    # skill_ids that happen to normalize to the same name would
    # otherwise silently overwrite each other with no trace -- log
    # a warning when that happens so it's at least visible.
    market_lookup: dict[str, dict[str, Any]] = {}
    _seen_skill_ids: dict[str, Any] = {}

    for row in market_rows:

        if not isinstance(row, dict):
            continue

        skill_name = _normalize_skill_name(
            row.get("skill_name")
        )

        if not skill_name:
            continue

        skill_id = row.get("skill_id")
        previous_skill_id = _seen_skill_ids.get(skill_name)

        if (
            previous_skill_id is not None
            and skill_id is not None
            and previous_skill_id != skill_id
        ):
            logger.warning(
                "Two different skills (skill_id=%s and "
                "skill_id=%s) normalize to the same name %r; "
                "only the most recently seen one is used for "
                "priority analysis.",
                previous_skill_id,
                skill_id,
                skill_name,
            )

        _seen_skill_ids[skill_name] = skill_id
        market_lookup[skill_name] = row

    # --------------------------------------------------------
    # TOP-JOB SKILL GAP DATA
    # --------------------------------------------------------

    gap_rows = _extract_skill_gap_rows(
        skill_gap_report
    )

    gap_lookup: dict[str, dict[str, Any]] = {}

    for row in gap_rows:

        # Skill gap analyzer normally uses "skill".
        skill_name = row.get("skill")

        # Defensive support if the key is called "skill_name".
        if skill_name is None:
            skill_name = row.get("skill_name")

        normalized = _normalize_skill_name(
            skill_name
        )

        if not normalized:
            continue

        gap_lookup[normalized] = row

    # --------------------------------------------------------
    # BUILD PRIORITY ROWS
    # --------------------------------------------------------

    priorities: list[dict[str, Any]] = []

    for normalized_skill, market_row in market_lookup.items():

        candidate_has_skill = bool(
            market_row.get(
                "candidate_has_skill",
                False,
            )
        )

        # Only missing skills become learning priorities.
        if candidate_has_skill:
            continue

        skill_name = str(
            market_row.get(
                "skill_name",
                normalized_skill,
            )
        )

        market_jobs = int(
            market_row.get(
                "jobs_requiring_skill",
                0,
            )
            or 0
        )

        # Sourced from the report-level total rather than the
        # per-row copy: both should always agree (the per-row value
        # is just a CROSS JOIN repeat of the same total upstream),
        # but using one authoritative source avoids a row-level
        # inconsistency ever silently propagating.
        total_matching_jobs = report_total_matching_jobs

        market_coverage = float(
            market_row.get(
                "coverage_percentage",
                0,
            )
            or 0
        )

        market_score = _market_demand_score(
            market_coverage
        )

        market_tier = _market_demand_tier(
            market_coverage
        )

        # ----------------------------------------------------
        # Top-job gap values
        # ----------------------------------------------------

        top_job_evidence_available = normalized_skill in gap_lookup

        gap_row = gap_lookup.get(
            normalized_skill,
            {},
        )

        gap_frequency = int(
            gap_row.get(
                "frequency",
                0,
            )
            or 0
        )

        top_jobs_analyzed = int(
            gap_row.get(
                "total_jobs_analyzed",
                0,
            )
            or 0
        )

        gap_coverage = float(
            gap_row.get(
                "coverage_percentage",
                0,
            )
            or 0
        )

        average_match_score = float(
            gap_row.get(
                "average_matching_job_score",
                0,
            )
            or 0
        )

        (
            priority_score,
            evidence_coverage_percentage,
            evidence_basis,
        ) = _calculate_priority_score(
            market_score=market_score,
            gap_coverage=gap_coverage,
            average_match_score=average_match_score,
            weights=weights,
            top_job_evidence_available=top_job_evidence_available,
        )

        if priority_score < min_priority_score:
            continue

        priority_tier = _priority_tier(
            priority_score
        )

        priorities.append(
            {
                "skill_name": skill_name,
                "market_jobs": market_jobs,
                "total_matching_jobs": total_matching_jobs,
                "market_coverage_percentage": round(
                    market_coverage,
                    2,
                ),
                "market_demand_score": market_score,
                "market_demand_tier": market_tier,
                "top_job_missing_frequency": gap_frequency,
                "top_jobs_analyzed": top_jobs_analyzed,
                "top_job_gap_percentage": round(
                    gap_coverage,
                    2,
                ),
                "average_matching_job_score": round(
                    average_match_score,
                    2,
                ),
                "top_job_evidence_available": top_job_evidence_available,
                "evidence_coverage_percentage": evidence_coverage_percentage,
                "evidence_basis": evidence_basis,
                "priority_score": priority_score,
                "priority_tier": priority_tier,
                "candidate_has_skill": False,
            }
        )

    # --------------------------------------------------------
    # Sort
    #
    # Numeric fields negated (rather than a blanket reverse=True on
    # the whole tuple) so the final skill_name tiebreak stays
    # alphabetically ascending instead of being reversed along with
    # the numeric fields -- matches the sort idiom used in
    # job_matching_engine.py and skill_gap_analyzer.py.
    # --------------------------------------------------------

    priorities.sort(
        key=lambda row: (
            -row["priority_score"],
            -row["market_jobs"],
            row["skill_name"].lower(),
        )
    )

    priorities = priorities[:limit]

    # --------------------------------------------------------
    # Existing high-demand skills
    # --------------------------------------------------------

    candidate_strengths: list[dict[str, Any]] = []

    for row in market_rows:

        if not isinstance(row, dict):
            continue

        if not bool(
            row.get("candidate_has_skill", False)
        ):
            continue

        candidate_strengths.append(
            {
                "skill_name": row.get(
                    "skill_name",
                    "",
                ),
                "jobs_requiring_skill": int(
                    row.get(
                        "jobs_requiring_skill",
                        0,
                    )
                    or 0
                ),
                "coverage_percentage": float(
                    row.get(
                        "coverage_percentage",
                        0,
                    )
                    or 0
                ),
                "demand_tier": row.get(
                    "demand_tier",
                    "Low",
                ),
            }
        )

    candidate_strengths.sort(
        key=lambda row: (
            -row["coverage_percentage"],
            row["skill_name"].lower(),
        )
    )

    candidate_strengths = candidate_strengths[:strengths_limit]

    result = {
        "candidate_id": market_report.get(
            "candidate_id"
        ),
        "total_matching_jobs": market_report.get(
            "total_matching_jobs",
            0,
        ),
        "priorities": priorities,
        "candidate_market_strengths": candidate_strengths,
        "priority_count": len(priorities),
    }

    logger.info(
        "Career priority analysis completed: "
        "candidate_id=%s priorities=%s",
        result["candidate_id"],
        len(priorities),
    )

    return result


# ============================================================
# DISPLAY
# ============================================================

def display_career_priorities(
    report: dict[str, Any],
) -> None:
    """
    Display the final career-priority report.
    """

    print()
    print("=" * 110)
    print("PERSONALIZED CAREER / LEARNING PRIORITIES")
    print("=" * 110)

    print(
        f"Matching Jobs Analyzed : "
        f"{report.get('total_matching_jobs', 0)}"
    )

    print(
        f"Priority Skills        : "
        f"{report.get('priority_count', 0)}"
    )

    print()
    print(
        f"{'Rank':<6}"
        f"{'Skill':<28}"
        f"{'Market':>9}"
        f"{'Market %':>11}"
        f"{'Top Gap %':>11}"
        f"{'Avg Match':>11}"
        f"{'Evidence':>12}"
        f"{'Score':>9}"
        f"{'Priority':>11}"
    )

    print("-" * 110)

    for rank, skill in enumerate(
        report.get("priorities", []),
        start=1,
    ):

        if skill["top_job_evidence_available"]:
            gap_text = f"{skill['top_job_gap_percentage']:.2f}%"
            match_text = f"{skill['average_matching_job_score']:.2f}%"
            evidence_text = "Full"
        else:
            gap_text = "N/A"
            match_text = "N/A"
            evidence_text = "Market"

        print(
            f"{rank:<6}"
            f"{skill['skill_name'][:27]:<28}"
            f"{skill['market_jobs']:>9}"
            f"{skill['market_coverage_percentage']:>10.2f}%"
            f"{gap_text:>11}"
            f"{match_text:>11}"
            f"{evidence_text:>12}"
            f"{skill['priority_score']:>9.2f}"
            f"{skill['priority_tier']:>11}"
        )

    print()
    print("=" * 110)
    print("EXISTING HIGH-DEMAND SKILLS")
    print("=" * 110)

    strengths = report.get(
        "candidate_market_strengths",
        [],
    )

    if not strengths:

        print("No existing market-demand strengths found.")

    else:

        for skill in strengths:

            print(
                f"{skill['skill_name']} -> "
                f"{skill['jobs_requiring_skill']} jobs "
                f"({skill['coverage_percentage']:.2f}%) "
                f"[{skill['demand_tier']}]"
            )


def generate_learning_plan_summary(
    report: dict[str, Any],
    *,
    top_n: int = 3,
) -> str:
    """
    Produce a short, human-readable summary of the highest-priority
    skills to learn next -- a plain-English complement to the
    structured `priorities` list, suitable for a dashboard card,
    email, or notification.
    """

    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n <= 0
    ):
        raise ValueError("top_n must be a positive integer.")

    priorities = report.get("priorities") or []

    if not priorities:
        return (
            "No clear skill gaps were identified from the "
            "analyzed jobs -- the candidate's current skill set "
            "already covers the market well."
        )

    top_skills = priorities[:top_n]

    skill_phrases = [
        f"{p['skill_name']} ({p['priority_tier']} priority, "
        f"required by {p['market_coverage_percentage']:.0f}% of "
        f"matching jobs)"
        for p in top_skills
    ]

    if len(skill_phrases) == 1:
        skills_text = skill_phrases[0]
    elif len(skill_phrases) == 2:
        skills_text = " and ".join(skill_phrases)
    else:
        skills_text = (
            ", ".join(skill_phrases[:-1])
            + ", and "
            + skill_phrases[-1]
        )

    total_priorities = report.get(
        "priority_count", len(priorities)
    )

    return (
        f"Based on {report.get('total_matching_jobs', 0)} matching "
        f"jobs, the top skill{'s' if len(top_skills) != 1 else ''} "
        f"to learn next {'are' if len(top_skills) != 1 else 'is'} "
        f"{skills_text}. "
        f"{total_priorities} skill gap"
        f"{'s were' if total_priorities != 1 else ' was'} "
        f"identified in total."
    )


# ============================================================
# MAIN API
# ============================================================

def run_career_priority_analysis(
    market_report: dict[str, Any],
    skill_gap_report: Any,
    *,
    limit: int = 10,
    strengths_limit: int = 25,
    min_priority_score: float = 0.0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Analyze and display personalized career priorities.
    """

    report = analyze_career_priorities(
        market_report=market_report,
        skill_gap_report=skill_gap_report,
        limit=limit,
        strengths_limit=strengths_limit,
        min_priority_score=min_priority_score,
        weights=weights,
    )

    display_career_priorities(report)

    return report


# ============================================================
# EXPORT
# ============================================================

def save_career_priority_json(
    report: dict[str, Any],
    file_path: str,
) -> None:
    """
    Save the complete career-priority report as JSON.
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
        "Career priority JSON exported to %s",
        file_path,
    )


def save_career_priority_csv(
    report: dict[str, Any],
    file_path: str,
) -> None:
    """
    Export priority skills to CSV.
    """

    priorities = report.get(
        "priorities",
        [],
    )

    if not priorities:
        logger.warning(
            "No career priorities to export."
        )
        return

    fieldnames = [
        "skill_name",
        "market_jobs",
        "total_matching_jobs",
        "market_coverage_percentage",
        "market_demand_score",
        "market_demand_tier",
        "top_job_missing_frequency",
        "top_jobs_analyzed",
        "top_job_gap_percentage",
        "average_matching_job_score",
        "top_job_evidence_available",
        "evidence_coverage_percentage",
        "evidence_basis",
        "priority_score",
        "priority_tier",
        "candidate_has_skill",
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
        writer.writerows(priorities)

    logger.info(
        "Career priority CSV exported to %s",
        file_path,
    )


def save_career_strengths_csv(
    report: dict[str, Any],
    file_path: str,
) -> None:
    """
    Export the candidate's existing high-demand skills
    (candidate_market_strengths) to CSV. Mirrors
    save_career_priority_csv, for the strengths side of the report.
    """

    strengths = report.get(
        "candidate_market_strengths",
        [],
    )

    if not strengths:
        logger.warning(
            "No candidate market strengths to export."
        )
        return

    fieldnames = [
        "skill_name",
        "jobs_requiring_skill",
        "coverage_percentage",
        "demand_tier",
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
        writer.writerows(strengths)

    logger.info(
        "Career strengths CSV exported to %s",
        file_path,
    )


# ============================================================
# SELF TEST
# ============================================================

def self_test() -> None:
    """
    Test the module without connecting to MySQL.
    """

    market_report = {
        "candidate_id": 2,
        "total_matching_jobs": 1000,
        "skills": [
            {
                "skill_id": 1,
                "skill_name": "Python",
                "jobs_requiring_skill": 300,
                "total_matching_jobs": 1000,
                "coverage_percentage": 30.0,
                "demand_tier": "High",
                "candidate_has_skill": False,
                "status": "Missing",
            },
            {
                "skill_id": 2,
                "skill_name": "SQL",
                "jobs_requiring_skill": 250,
                "total_matching_jobs": 1000,
                "coverage_percentage": 25.0,
                "demand_tier": "High",
                "candidate_has_skill": True,
                "status": "Already Have",
            },
            {
                "skill_id": 3,
                "skill_name": "Docker",
                "jobs_requiring_skill": 50,
                "total_matching_jobs": 1000,
                "coverage_percentage": 5.0,
                "demand_tier": "Medium",
                "candidate_has_skill": False,
                "status": "Missing",
            },
        ],
    }

    skill_gap_report = [
        {
            "skill": "python",
            "frequency": 6,
            "total_jobs_analyzed": 20,
            "coverage_percentage": 30.0,
            "average_matching_job_score": 65.79,
        },
        {
            "skill": "docker",
            "frequency": 2,
            "total_jobs_analyzed": 20,
            "coverage_percentage": 10.0,
            "average_matching_job_score": 66.38,
        },
    ]

    report = analyze_career_priorities(
        market_report,
        skill_gap_report,
        limit=10,
    )

    assert report["candidate_id"] == 2

    # Python should be present as a missing priority.
    python = next(
        row
        for row in report["priorities"]
        if row["skill_name"].lower() == "python"
    )

    assert python["candidate_has_skill"] is False
    assert python["market_jobs"] == 300
    assert python["market_coverage_percentage"] == 30.0
    assert python["top_job_gap_percentage"] == 30.0
    assert python["priority_score"] > 0
    assert python["priority_tier"] in {
        "High",
        "Medium",
        "Low",
    }

    # SQL is already known and therefore must not appear
    # in learning priorities.
    assert not any(
        row["skill_name"].lower() == "sql"
        for row in report["priorities"]
    )

    # Docker is missing and should appear.
    assert any(
        row["skill_name"].lower() == "docker"
        for row in report["priorities"]
    )

    # Missing top-job evidence must not be treated as actual zero scores.
    market_only = analyze_career_priorities(
        {
            "candidate_id": 3,
            "total_matching_jobs": 1000,
            "skills": [
                {
                    "skill_id": 30,
                    "skill_name": "Data Analysis",
                    "jobs_requiring_skill": 150,
                    "total_matching_jobs": 1000,
                    "coverage_percentage": 15.0,
                    "candidate_has_skill": False,
                }
            ],
        },
        [{
            "skill": "Python",
            "frequency": 1,
            "total_jobs_analyzed": 20,
            "coverage_percentage": 5.0,
            "average_matching_job_score": 60.0,
        }],
        limit=10,
    )
    data_analysis = market_only["priorities"][0]
    assert data_analysis["top_job_evidence_available"] is False
    assert data_analysis["evidence_coverage_percentage"] == 50.0
    assert data_analysis["evidence_basis"] == "Market demand only"
    assert data_analysis["priority_score"] == 100.0

    # Reject invalid weights such as negative or NaN values.
    for bad_weights in (
        {"market_demand": -0.1, "top_job_gap": 0.6, "job_relevance": 0.5},
        {"market_demand": float("nan"), "top_job_gap": 0.3, "job_relevance": 0.7},
    ):
        try:
            _validate_weights(bad_weights)
            raise AssertionError("invalid weights should have been rejected")
        except ValueError:
            pass

    # --- sort-order fix: alphabetical tiebreak is ascending -------

    tied_report = analyze_career_priorities(
        {
            "candidate_id": 9,
            "total_matching_jobs": 10,
            "skills": [
                {
                    "skill_id": 10,
                    "skill_name": "Zookeeping",
                    "jobs_requiring_skill": 1,
                    "total_matching_jobs": 10,
                    "coverage_percentage": 0.0,
                    "candidate_has_skill": False,
                },
                {
                    "skill_id": 11,
                    "skill_name": "Aardvark Handling",
                    "jobs_requiring_skill": 1,
                    "total_matching_jobs": 10,
                    "coverage_percentage": 0.0,
                    "candidate_has_skill": False,
                },
            ],
        },
        None,
        limit=10,
    )
    tied_names = [p["skill_name"] for p in tied_report["priorities"]]
    assert tied_names == ["Aardvark Handling", "Zookeeping"], tied_names

    # --- new features -----------------------------------------

    filtered = analyze_career_priorities(
        market_report,
        skill_gap_report,
        limit=10,
        min_priority_score=90.0,
    )
    assert all(
        p["priority_score"] >= 90.0 for p in filtered["priorities"]
    )

    custom_weight_report = analyze_career_priorities(
        market_report,
        skill_gap_report,
        limit=10,
        weights={
            "market_demand": 1.0,
            "top_job_gap": 0.0,
            "job_relevance": 0.0,
        },
    )
    assert custom_weight_report["priorities"], "expected some priorities"

    try:
        _validate_weights({"market_demand": 0.5, "top_job_gap": 0.6})
        raise AssertionError("bad weights should have been rejected")
    except ValueError:
        pass

    summary = generate_learning_plan_summary(report, top_n=2)
    assert "python" in summary.lower()

    display_career_priorities(report)

    # JSON export test.
    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".json",
        delete=False,
    ) as tmp_json:

        json_path = tmp_json.name

    save_career_priority_json(
        report,
        json_path,
    )

    with open(
        json_path,
        encoding="utf-8",
    ) as file:

        reloaded = json.load(file)

    assert reloaded["candidate_id"] == 2

    os.remove(json_path)

    # CSV export test (priorities).
    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False,
    ) as tmp_csv:

        csv_path = tmp_csv.name

    save_career_priority_csv(
        report,
        csv_path,
    )

    with open(
        csv_path,
        encoding="utf-8",
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    assert len(rows) == 2

    os.remove(csv_path)

    # CSV export test (strengths).
    with tempfile.NamedTemporaryFile(
        suffix=".csv",
        delete=False,
    ) as tmp_csv2:

        strengths_csv_path = tmp_csv2.name

    save_career_strengths_csv(
        report,
        strengths_csv_path,
    )

    with open(
        strengths_csv_path,
        encoding="utf-8",
    ) as file:

        strength_rows = list(
            csv.DictReader(file)
        )

    assert len(strength_rows) == 1
    assert strength_rows[0]["skill_name"] == "SQL"

    os.remove(strengths_csv_path)

    print("Self-test passed.")


if __name__ == "__main__":
    self_test()