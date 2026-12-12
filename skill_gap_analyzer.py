"""
skill_gap_analyzer.py
=====================

Aggregate missing skills across a candidate's top matched jobs.

This module does not ask the user for candidate_id. It is designed to be
called by the automatic candidate-profile pipeline after job_matching_engine
has already produced the ranked job results.

Expected input:
    results = run_match(...)

Each result should contain:
    - job_id
    - job_title
    - final_score
    - missing_skill_names

the analyzer counts how frequently each missing skill appears across the
selected top jobs and converts that frequency into the percentage of
analyzed matching jobs where the skill is missing.
 It also computes a priority_score / priority_tier per skill
(coverage combined with average matching-job quality), so a caller can
either rank by raw frequency (the default) or by that priority signal.

Because this module runs unattended as part of an automated pipeline, it
is written defensively: a single malformed job entry, or an implausibly
large "missing_skill_names" value, is contained rather than allowed to
crash or slow down the whole batch.
"""

from __future__ import annotations

import csv
import itertools
import json
import logging
from collections import defaultdict
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


# ============================================================
# CONFIG
# ============================================================

# Hardening: a single adversarial or corrupted missing_skill_names
# value (thousands of comma-separated junk tokens, or one very long
# token) shouldn't be able to consume excessive memory/CPU in what
# is designed to run unattended across many candidates. These caps
# are generous for real skill data.
MAX_SKILLS_PER_JOB = 200
MAX_SKILL_NAME_LENGTH = 120

# Weights for priority_score. Coverage is weighted higher than
# average job quality because a skill missing across most of the
# candidate's target jobs matters more than one missing from a
# couple of unusually well-matched ones.
PRIORITY_COVERAGE_WEIGHT = 0.6
PRIORITY_JOB_SCORE_WEIGHT = 0.4

# Not a bare `assert`: asserts are stripped when Python runs with
# -O, which would silently drop this invariant along with them.
if abs(PRIORITY_COVERAGE_WEIGHT + PRIORITY_JOB_SCORE_WEIGHT - 1.0) >= 1e-9:
    raise ValueError(
        "PRIORITY_COVERAGE_WEIGHT and PRIORITY_JOB_SCORE_WEIGHT "
        "must add up to 1.0"
    )

PRIORITY_HIGH_THRESHOLD = 70.0
PRIORITY_MEDIUM_THRESHOLD = 40.0


# ============================================================
# HELPERS
# ============================================================


def _split_skill_names(
    raw_value: Any,
    *,
    max_items: int = MAX_SKILLS_PER_JOB,
    max_length: int = MAX_SKILL_NAME_LENGTH,
) -> list[str]:
    """
    Convert the comma-separated missing_skill_names field into clean names.

    max_items / max_length guard against a single corrupted or
    adversarial field consuming excessive memory in an unattended
    pipeline. Real skill lists are nowhere near these limits, so
    this never affects normal data.
    """

    if raw_value is None:
        return []

    text = str(raw_value).strip()

    if not text:
        return []

    raw_parts = text.split(",")

    if len(raw_parts) > max_items:
        logger.warning(
            "missing_skill_names had %d entries; truncating to "
            "the first %d.",
            len(raw_parts),
            max_items,
        )
        raw_parts = raw_parts[:max_items]

    skills = []

    for value in raw_parts:
        skill = value.strip()

        if not skill:
            continue

        if len(skill) > max_length:
            skill = skill[:max_length]

        skills.append(skill)

    return skills


def _priority_tier(priority_score: float) -> str:
    if priority_score >= PRIORITY_HIGH_THRESHOLD:
        return "High"
    if priority_score >= PRIORITY_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


# ============================================================
# MAIN ANALYZER
# ============================================================


def analyze_skill_gaps(
    results: Iterable[dict[str, Any]],
    *,
    top_n: int = 20,
    min_frequency: int = 1,
    min_coverage_percentage: float = 0.0,
    sort_by: str = "frequency",
) -> list[dict[str, Any]]:
    """
    Aggregate missing skills across the top matching jobs.

    Parameters
    ----------
    results:
        Ranked results returned by job_matching_engine.run_match().
        The function expects results to already be sorted by final_score.

    top_n:
        Number of top jobs to analyze.

    min_frequency:
        Drop skills missing in fewer than this many jobs (default 1,
        i.e. no filtering). Useful for cutting one-off noise out of
        a report when top_n is large.

    min_coverage_percentage:
        Drop skills below this coverage percentage (0-100). An
        alternative, scale-independent way to filter noise.

    sort_by:
        "frequency" (default, unchanged from before) ranks by how
        often a skill is missing, with average match score breaking
        ties. "priority" ranks by priority_score instead -- a
        combination of coverage and average matching-job quality.

    Returns
    -------
    list[dict[str, Any]]
        One dictionary per missing skill, ranked by how frequently the
        skill is missing across the selected jobs (or by priority_score,
        if sort_by="priority").

    Notes
    -----
    A skill counts at most once per job even if duplicate text somehow
    appears in missing_skill_names.

    A job entry that isn't shaped like a dict (missing .get, etc.) is
    skipped with a logged warning rather than raising -- this module
    runs unattended, and one bad entry shouldn't take down analysis
    for the rest of the candidate's jobs.
    """

    if not isinstance(top_n, int) or isinstance(top_n, bool):
        raise TypeError("top_n must be an int")

    if top_n <= 0:
        raise ValueError("top_n must be greater than 0")

    if (
        not isinstance(min_frequency, int)
        or isinstance(min_frequency, bool)
        or min_frequency < 1
    ):
        raise ValueError("min_frequency must be an int >= 1")

    if not (0.0 <= min_coverage_percentage <= 100.0):
        raise ValueError(
            "min_coverage_percentage must be between 0 and 100"
        )

    if sort_by not in ("frequency", "priority"):
        raise ValueError('sort_by must be "frequency" or "priority"')

    # islice rather than list(results)[:top_n]: if results is a large
    # or lazy iterable, this avoids materializing more of it than we
    # actually need.
    selected_jobs = list(itertools.islice(results, top_n))

    if not selected_jobs:
        return []

    skill_data: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "frequency": 0,
            "job_ids": [],
            "job_titles": [],
            "job_scores": [],
        }
    )

    processed_jobs = 0

    for job in selected_jobs:

        try:
            job_id = job.get("job_id")
            job_title = str(job.get("job_title") or "Unknown Job")

            try:
                final_score = float(job.get("final_score", 0.0))
            except (TypeError, ValueError):
                final_score = 0.0

            # A set guarantees one count per skill per job.
            missing_skills = {
                skill.lower()
                for skill in _split_skill_names(
                    job.get("missing_skill_names")
                )
            }

        except AttributeError:
            logger.warning(
                "Skipping a malformed job entry in results "
                "(expected a dict with .get())."
            )
            continue

        processed_jobs += 1

        for skill in missing_skills:
            item = skill_data[skill]
            item["frequency"] += 1
            item["job_ids"].append(job_id)
            item["job_titles"].append(job_title)
            item["job_scores"].append(final_score)

    if processed_jobs == 0:
        return []

    total_jobs = processed_jobs
    gaps: list[dict[str, Any]] = []

    for skill, item in skill_data.items():

        frequency = int(item["frequency"])

        if frequency < min_frequency:
            continue

        coverage_pct = round((frequency / total_jobs) * 100.0, 2)

        if coverage_pct < min_coverage_percentage:
            continue

        scores = item["job_scores"]
        average_job_score = round(
            sum(scores) / len(scores),
            2,
        ) if scores else 0.0

        priority_score = round(
            (coverage_pct * PRIORITY_COVERAGE_WEIGHT)
            + (average_job_score * PRIORITY_JOB_SCORE_WEIGHT),
            2,
        )

        gaps.append(
            {
                "skill": skill,
                "frequency": frequency,
                "total_jobs_analyzed": total_jobs,
                "coverage_percentage": coverage_pct,
                "average_matching_job_score": average_job_score,
                "priority_score": priority_score,
                "priority_tier": _priority_tier(priority_score),
                "job_ids": item["job_ids"],
                "job_titles": item["job_titles"],
            }
        )

    if sort_by == "priority":
        gaps.sort(
            key=lambda row: (
                -row["priority_score"],
                -row["frequency"],
                row["skill"],
            )
        )
    else:
        # Default, unchanged: frequency is the main ranking signal
        # because this module is intended to identify skills that
        # repeatedly occur across the candidate's target job
        # market. Average match score breaks ties in an
        # explainable way.
        gaps.sort(
            key=lambda row: (
                -row["frequency"],
                -row["average_matching_job_score"],
                row["skill"],
            )
        )

    return gaps


# ============================================================
# DISPLAY
# ============================================================


def display_skill_gap_analysis(
    gaps: list[dict[str, Any]],
    *,
    top_n: int,
    limit: int = 15,
) -> None:
    """Print the aggregate skill-gap report."""

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive int")

    print("\n" + "=" * 100)
    print("AGGREGATE SKILL GAP ANALYSIS")
    print("=" * 100)
    print(f"Top Jobs Analyzed : {top_n}")

    if not gaps:
        print("No missing skills found in the selected jobs.")
        return

    high = sum(1 for g in gaps if g["priority_tier"] == "High")
    medium = sum(1 for g in gaps if g["priority_tier"] == "Medium")
    low = sum(1 for g in gaps if g["priority_tier"] == "Low")

    print(f"Unique Missing Skills Found : {len(gaps)}")
    print(
        f"Priority Breakdown          : "
        f"{high} High / {medium} Medium / {low} Low"
    )

    print("\nTop Skills to Learn:")
    print("-" * 100)

    for rank, gap in enumerate(gaps[:limit], start=1):
        print(
            f"{rank:>2}. {gap['skill']:<30} "
            f"[{gap['priority_tier']:<6}] "
            f"Missing in {gap['frequency']:>2}/{gap['total_jobs_analyzed']} jobs "
            f"({gap['coverage_percentage']:>6.2f}%) "
            f"| Avg match: {gap['average_matching_job_score']:.2f}% "
            f"| Priority: {gap['priority_score']:.2f}"
        )


# ============================================================
# EXPORT
# ============================================================


def export_skill_gaps_csv(gaps: list[dict[str, Any]], path: str) -> None:
    """
    Export the skill gap report to CSV.

    job_ids / job_titles are flattened into "; "-joined strings, since
    a CSV cell can't hold a Python list directly.
    """

    if not gaps:
        logger.warning("No skill gaps to export.")
        return

    fieldnames = [
        "skill",
        "frequency",
        "total_jobs_analyzed",
        "coverage_percentage",
        "average_matching_job_score",
        "priority_score",
        "priority_tier",
        "job_ids",
        "job_titles",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for gap in gaps:
            row = dict(gap)
            row["job_ids"] = "; ".join(str(j) for j in gap["job_ids"])
            row["job_titles"] = "; ".join(gap["job_titles"])
            writer.writerow(row)

    logger.info("Exported %d skill gaps to %s", len(gaps), path)


def export_skill_gaps_json(gaps: list[dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(gaps, f, indent=2, default=str)
    logger.info("Exported %d skill gaps to %s", len(gaps), path)


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================


def run_skill_gap_analysis(
    results: list[dict[str, Any]],
    *,
    top_n: int = 20,
    limit: int = 15,
    min_frequency: int = 1,
    min_coverage_percentage: float = 0.0,
    sort_by: str = "frequency",
    export: Optional[str] = None,
    output: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Analyze and display aggregate gaps from already-ranked job results."""
    if export not in (None, "csv", "json"):
        raise ValueError('export must be "csv", "json", or None')
    selected_count = min(top_n, len(results))

    gaps = analyze_skill_gaps(
        results,
        top_n=top_n,
        min_frequency=min_frequency,
        min_coverage_percentage=min_coverage_percentage,
        sort_by=sort_by,
    )

    display_skill_gap_analysis(
        gaps,
        top_n=selected_count,
        limit=limit,
    )

    if export == "csv":
        export_skill_gaps_csv(gaps, output or "skill_gaps.csv")
    elif export == "json":
        export_skill_gaps_json(gaps, output or "skill_gaps.json")

    return gaps


# ============================================================
# SELF-TEST
# ============================================================


if __name__ == "__main__":

    sample_results = [
        {
            "job_id": 1,
            "job_title": "Senior Business Analyst",
            "final_score": 82.5,
            "missing_skill_names": "devops, kanban",
        },
        {
            "job_id": 2,
            "job_title": "Software Developer",
            "final_score": 76.67,
            "missing_skill_names": "react",
        },
        {
            "job_id": 3,
            "job_title": "Senior Python Developer",
            "final_score": 67.75,
            "missing_skill_names": "container, docker, python",
        },
        {
            "job_id": 4,
            "job_title": "Data Analyst",
            "final_score": 66.0,
            "missing_skill_names": "data, python, virtualization",
        },
        {
            "job_id": 5,
            "job_title": "Data Engineer",
            "final_score": 65.0,
            "missing_skill_names": "data engineering, databricks, python, docker",
        },
    ]

    gaps = run_skill_gap_analysis(
        sample_results,
        top_n=5,
        limit=10,
    )

    print("\nSelf-test passed.")
    print(f"Unique missing skills found: {len(gaps)}")

    # --- new-feature / hardening checks -----------------------

    if not all("priority_score" in g and "priority_tier" in g for g in gaps):
        raise AssertionError("priority_score/priority_tier missing from output")

    python_gap = next(g for g in gaps if g["skill"] == "python")
    if python_gap["frequency"] != 3:
        raise AssertionError("expected 'python' to be missing from 3 jobs")

    filtered = analyze_skill_gaps(sample_results, top_n=5, min_frequency=2)
    if any(g["frequency"] < 2 for g in filtered):
        raise AssertionError("min_frequency filter did not apply")

    priority_ranked = analyze_skill_gaps(sample_results, top_n=5, sort_by="priority")
    scores = [g["priority_score"] for g in priority_ranked]
    if scores != sorted(scores, reverse=True):
        raise AssertionError("sort_by='priority' did not rank by priority_score")

    # A malformed entry (not a dict) should be skipped, not crash the batch.
    tolerant_results = sample_results + ["not-a-dict-entry"]
    tolerant_gaps = analyze_skill_gaps(tolerant_results, top_n=6)
    if len(tolerant_gaps) != len(gaps):
        raise AssertionError("malformed entry changed results unexpectedly")

    print("New-feature and hardening checks passed.")