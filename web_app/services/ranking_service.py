"""Web service wrapper for the validated two-stage AI job ranking pipeline.

This module reuses the existing, tested ranking functions from ai_job_ranking.py.
It does not modify the database and does not modify the ranking engine.

Public API (backward compatible):
    run_ai_ranking_for_web(candidate_id, resume_id, *, ...) -> dict

Upgrades over the previous version:
    * Typed exceptions (all still subclass ValueError, so existing callers work).
    * Centralised, stricter input validation and filter normalisation.
    * One response builder instead of three copy-pasted dicts.
    * Per-stage timing + structured logging for debugging slow requests.
    * Input jobs are copied, so the shared engine data is never mutated.
    * Stable response schema: every response carries `timings` and `filters`.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

# Make the project root importable when Streamlit runs from web_app/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_job_ranking import (  # noqa: E402
    DEFAULT_BASE_WEIGHT,
    DEFAULT_CANDIDATE_POOL_SIZE,
    DEFAULT_MIN_MATCHED_SKILLS,
    DEFAULT_TOP_K,
    apply_filters,
    calculate_job_matches,
    calculate_semantic_scores,
    combine_scores,
    db_cursor,
    get_candidate_skill_names,
    get_candidate_total_experience,
    get_matching_jobs,
    get_missing_skills,
    select_candidate_pool,
)

__all__ = [
    "RankingInputError",
    "ResumeNotFoundError",
    "ResumeEmptyError",
    "ResumeOwnershipError",
    "run_ai_ranking_for_web",
]

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Exceptions (subclass ValueError so existing `except ValueError` still works)
# --------------------------------------------------------------------------- #
class RankingInputError(ValueError):
    """Invalid argument passed to the ranking service."""


class ResumeNotFoundError(ValueError):
    """The resume_id does not exist."""


class ResumeEmptyError(ValueError):
    """The resume exists but has no extracted text."""


class ResumeOwnershipError(ValueError):
    """The resume belongs to a different candidate."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    """Record wall-clock milliseconds for a pipeline stage."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000, 1)


def _clean_filter(value: Optional[str]) -> Optional[str]:
    """Treat blank / whitespace-only filter values as 'no filter'."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def _validate_inputs(
    candidate_id: int,
    resume_id: int,
    base_weight: float,
    candidate_pool_size: int,
    min_matched_skills: int,
    top_k: int,
    min_score: float,
) -> None:
    for name, value in (("candidate_id", candidate_id), ("resume_id", resume_id)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RankingInputError(f"{name} must be a positive integer.")
    if not 0.0 <= base_weight <= 1.0:
        raise RankingInputError("base_weight must be between 0 and 1.")
    if candidate_pool_size <= 0:
        raise RankingInputError("candidate_pool_size must be positive.")
    if min_matched_skills < 0:
        raise RankingInputError("min_matched_skills cannot be negative.")
    if top_k <= 0:
        raise RankingInputError("top_k must be positive.")
    if min_score < 0:
        raise RankingInputError("min_score cannot be negative.")


def _get_resume_record(cursor, resume_id: int) -> dict[str, Any]:
    cursor.execute(
        """
        SELECT resume_id, candidate_id, extracted_text, file_name
        FROM resumes
        WHERE resume_id = %s
        LIMIT 1
        """,
        (resume_id,),
    )
    row = cursor.fetchone()
    if row is None:
        raise ResumeNotFoundError(f"Resume ID {resume_id} was not found in MySQL.")
    if not (row["extracted_text"] or "").strip():
        raise ResumeEmptyError(
            f"Resume ID {resume_id} exists, but extracted_text is empty."
        )
    return row


def _build_response(
    *,
    candidate_id: int,
    resume_id: int,
    years: Any,
    skills: Any,
    base_weight: float,
    timings: dict[str, float],
    filters: dict[str, Any],
    eligible_jobs: int = 0,
    candidate_pool_size: int = 0,
    gated_jobs: int = 0,
    semantic_jobs: int = 0,
    results: Optional[list[dict[str, Any]]] = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Single place that defines the response schema."""
    results = results or []
    return {
        "candidate_id": candidate_id,
        "resume_id": resume_id,
        "experience_years": years,
        "matching_skill_names": skills,
        "eligible_jobs": eligible_jobs,
        "candidate_pool_size": candidate_pool_size,
        "gated_jobs": gated_jobs,
        "semantic_jobs": semantic_jobs,
        "base_weight": base_weight,
        "semantic_weight": round(1.0 - base_weight, 10),
        "filters": filters,
        "timings_ms": timings,
        # Every filtered result is kept for future dashboard use,
        # plus a small display set.
        "results": results,
        "top_results": results[:top_k],
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_ai_ranking_for_web(
    candidate_id: int,
    resume_id: int,
    *,
    base_weight: float = DEFAULT_BASE_WEIGHT,
    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE,
    min_matched_skills: int = DEFAULT_MIN_MATCHED_SKILLS,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = 0.0,
    location: Optional[str] = None,
    job_type: Optional[str] = None,
    seniority: Optional[str] = None,
) -> dict[str, Any]:
    """Run the validated two-stage ranking pipeline for a web request.

    The pipeline is:
      1. Rule-based ranking across all eligible jobs.
      2. Top-N candidate pool.
      3. Minimum matched-skill gate.
      4. Semantic AI on gated jobs only.
      5. 30% existing + 70% semantic by default.
      6. Final ranking returned as structured Python data.

    Raises:
        RankingInputError: invalid arguments.
        ResumeNotFoundError / ResumeEmptyError / ResumeOwnershipError:
            resume problems (all are ValueError subclasses).
    """
    _validate_inputs(
        candidate_id,
        resume_id,
        base_weight,
        candidate_pool_size,
        min_matched_skills,
        top_k,
        min_score,
    )

    location = _clean_filter(location)
    job_type = _clean_filter(job_type)
    seniority = _clean_filter(seniority)
    filters = {
        "min_score": min_score,
        "location": location,
        "job_type": job_type,
        "seniority": seniority,
    }
    timings: dict[str, float] = {}
    started = time.perf_counter()

    # ---- Load data (single DB session) ---------------------------------- #
    with _timed(timings, "load_data"), db_cursor() as cursor:
        resume = _get_resume_record(cursor, resume_id)
        if int(resume["candidate_id"]) != candidate_id:
            raise ResumeOwnershipError(
                f"Resume {resume_id} does not belong to candidate {candidate_id}."
            )

        resume_text = str(resume["extracted_text"])
        years = get_candidate_total_experience(cursor, candidate_id)
        skills = get_candidate_skill_names(cursor, candidate_id)
        # Copy each job so we never mutate rows owned by the engine.
        jobs = [dict(job) for job in get_matching_jobs(cursor, candidate_id)]
        missing = get_missing_skills(cursor, candidate_id)

    base = dict(
        candidate_id=candidate_id,
        resume_id=resume_id,
        years=years,
        skills=skills,
        base_weight=base_weight,
        timings=timings,
        filters=filters,
        top_k=top_k,
    )

    if not jobs:
        logger.info("No eligible jobs for candidate %s", candidate_id)
        return _build_response(**base)

    for job in jobs:
        missing_for_job = missing.get(job["job_id"], [])
        job["missing_skills_count"] = len(missing_for_job)
        job["missing_skill_names"] = ", ".join(missing_for_job)

    # ---- Stage 1: rule-based ranking across all eligible jobs ----------- #
    with _timed(timings, "baseline_ranking"):
        baseline_results = calculate_job_matches(jobs, years)

    # ---- Stage 2A: Top-N candidate pool + explicit skill gate ----------- #
    with _timed(timings, "pool_and_gate"):
        candidate_pool_results, gated_baseline_results, gated_jobs = (
            select_candidate_pool(
                baseline_results,
                jobs,
                candidate_pool_size,
                min_matched_skills,
            )
        )

    if not gated_baseline_results:
        logger.info(
            "Candidate %s: 0 of %s pooled jobs passed the %s-skill gate",
            candidate_id,
            len(candidate_pool_results),
            min_matched_skills,
        )
        return _build_response(
            **base,
            eligible_jobs=len(baseline_results),
            candidate_pool_size=len(candidate_pool_results),
        )

    # ---- Stage 2B: semantic AI only on the gated pool ------------------- #
    with _timed(timings, "semantic_scoring"):
        semantic_results = calculate_semantic_scores(resume_text, gated_jobs)

    with _timed(timings, "combine_and_filter"):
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
            min_score,
            location,
            job_type,
            seniority,
        )

    timings["total"] = round((time.perf_counter() - started) * 1000, 1)
    logger.info(
        "Ranked candidate=%s resume=%s eligible=%s pool=%s gated=%s "
        "semantic=%s returned=%s timings_ms=%s",
        candidate_id,
        resume_id,
        len(baseline_results),
        len(candidate_pool_results),
        len(gated_baseline_results),
        len(semantic_results),
        len(filtered),
        timings,
    )

    return _build_response(
        **base,
        eligible_jobs=len(baseline_results),
        candidate_pool_size=len(candidate_pool_results),
        gated_jobs=len(gated_baseline_results),
        semantic_jobs=len(semantic_results),
        results=filtered,
    )

def rank_profile_jobs(profile, roles, **kwargs):
    """Rank listings using the current upload rather than candidate-wide history."""
    from .snapshot_ranking import rank_profile_jobs as rank
    return rank(profile, roles, **kwargs)
