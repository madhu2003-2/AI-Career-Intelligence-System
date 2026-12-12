"""
experience_matching.py
======================

Parses jobs.experience_required into structured data and matches candidates
against it.

Covers every distinct raw form found in the real dataset:

    "5-10 Yrs", "0-1 Yrs"           -> range
    "10 Yrs", "0 Yrs"               -> exact
    "3 months duration",
    "1 month duration"              -> months (converted to years)
    "No fixed duration"             -> no_restriction (any experience ok)
    "Not Disclosed"                 -> unknown (missing data)
    "13 Jun", "02 Jun - 31 Jul"     -> invalid_date
                                        (mis-scraped posting date landed
                                         in the experience column)
    anything else unparseable       -> invalid

Also handles forms not seen in this dataset but common in scraped job data:

    "5+ Yrs", "10+ years"           -> open_ended (minimum only)
    "2 years", "1 yr"               -> exact

Usage:

    from experience_matching import (
        parse_experience_requirement,
        meets_requirement,
        match_score,
    )

    req = parse_experience_requirement("5-10 Yrs")

    meets_requirement(
        candidate_years=7,
        requirement=req
    )

    score = match_score(
        candidate_years=8.6,
        requirement=req
    )

The parser is designed for jobs.experience_required.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import pandas as pd


# ============================================================
# Result type
# ============================================================

@dataclass(frozen=True)
class ExperienceRequirement:
    """
    Structured representation of a job's experience requirement.
    """

    min_years: Optional[float]
    max_years: Optional[float]
    status: str

    @property
    def is_known(self) -> bool:
        """
        Return True when the requirement contains usable
        numerical experience information.
        """

        return self.status in {
            "range",
            "exact",
            "months",
            "open_ended",
        }


# ============================================================
# Regex patterns
# ============================================================

_NUM = r"\d+(?:\.\d+)?"

_YEAR_UNIT = r"y(?:rs?|ears?)"

_MONTH_UNIT = r"months?"

_RANGE_RE = re.compile(
    rf"({_NUM})\s*-\s*({_NUM})\s*{_YEAR_UNIT}\.?$"
)

_OPEN_ENDED_RE = re.compile(
    rf"({_NUM})\s*\+\s*{_YEAR_UNIT}\.?$"
)

_EXACT_RE = re.compile(
    rf"({_NUM})\s*{_YEAR_UNIT}\.?$"
)

_MONTHS_RE = re.compile(
    rf"({_NUM})\s*{_MONTH_UNIT}\s+duration$"
)


# ------------------------------------------------------------
# Date-like values that are known data-quality problems
# ------------------------------------------------------------

_MONTH_NAME = (
    r"(?:"
    r"jan|feb|mar|apr|may|jun|jul|aug|"
    r"sep|oct|nov|dec"
    r")"
)

_DATE_RE = re.compile(
    rf"^\d{{1,2}}\s*{_MONTH_NAME}"
    rf"(?:\s*-\s*\d{{1,2}}\s*{_MONTH_NAME})?$"
)


# ------------------------------------------------------------
# Special values
# ------------------------------------------------------------

_NO_RESTRICTION_VALUES = {
    "no fixed duration",
    "not applicable",
    "n/a",
    "any",
}

_UNKNOWN_VALUES = {
    "not disclosed",
    "not specified",
    "undisclosed",
    "",
}


# ============================================================
# Core parser
# ============================================================

@lru_cache(maxsize=4096)
def parse_experience_requirement(
    requirement: Optional[str],
) -> ExperienceRequirement:
    """
    Parse one jobs.experience_required value.

    Returns an ExperienceRequirement object containing:

        min_years
        max_years
        status
    """

    # --------------------------------------------------------
    # NULL / non-string
    # --------------------------------------------------------

    if (
        requirement is None
        or not isinstance(requirement, str)
    ):
        return ExperienceRequirement(
            None,
            None,
            "unknown"
        )

    text = requirement.strip()

    if not text:
        return ExperienceRequirement(
            None,
            None,
            "unknown"
        )

    # Normalize whitespace and case
    normalized = re.sub(
        r"\s+",
        " ",
        text.casefold()
    ).strip()

    # --------------------------------------------------------
    # No restriction
    # --------------------------------------------------------

    if normalized in _NO_RESTRICTION_VALUES:

        return ExperienceRequirement(
            None,
            None,
            "no_restriction"
        )

    # --------------------------------------------------------
    # Unknown / missing information
    # --------------------------------------------------------

    if normalized in _UNKNOWN_VALUES:

        return ExperienceRequirement(
            None,
            None,
            "unknown"
        )

    # --------------------------------------------------------
    # Range
    #
    # Examples:
    # 5-10 Yrs
    # 2-5 Yrs
    # 8-13 Years
    # --------------------------------------------------------

    match = _RANGE_RE.match(
        normalized
    )

    if match:

        lo = float(
            match.group(1)
        )

        hi = float(
            match.group(2)
        )

        # Defensive handling in case a source contains:
        # 10-5 Yrs
        if lo > hi:
            lo, hi = hi, lo

        return ExperienceRequirement(
            lo,
            hi,
            "range"
        )

    # --------------------------------------------------------
    # Open-ended
    #
    # Examples:
    # 5+ Yrs
    # 10+ years
    # --------------------------------------------------------

    match = _OPEN_ENDED_RE.match(
        normalized
    )

    if match:

        lo = float(
            match.group(1)
        )

        return ExperienceRequirement(
            lo,
            None,
            "open_ended"
        )

    # --------------------------------------------------------
    # Exact / single value
    #
    # Examples:
    # 10 Yrs
    # 2 years
    # 1 yr
    # --------------------------------------------------------

    match = _EXACT_RE.match(
        normalized
    )

    if match:

        years = float(
            match.group(1)
        )

        return ExperienceRequirement(
            years,
            years,
            "exact"
        )

    # --------------------------------------------------------
    # Month duration
    #
    # Examples:
    # 3 months duration
    # 1 month duration
    # --------------------------------------------------------

    match = _MONTHS_RE.match(
        normalized
    )

    if match:

        months = float(
            match.group(1)
        )

        years = months / 12.0

        return ExperienceRequirement(
            years,
            years,
            "months"
        )

    # --------------------------------------------------------
    # Mis-scraped date
    #
    # Examples:
    # 13 Jun
    # 02 Jun - 31 Jul
    # --------------------------------------------------------

    if _DATE_RE.match(normalized):

        return ExperienceRequirement(
            None,
            None,
            "invalid_date"
        )

    # --------------------------------------------------------
    # Anything else
    # --------------------------------------------------------

    return ExperienceRequirement(
        None,
        None,
        "invalid"
    )


# ============================================================
# DataFrame helper
# ============================================================

def parse_experience_column(
    series: pd.Series
) -> pd.DataFrame:
    """
    Parse an entire experience_required column.

    Returns a DataFrame containing:

        experience_min_years
        experience_max_years
        experience_status

    aligned to the original Series index.
    """

    parsed = series.map(
        parse_experience_requirement
    )

    return pd.DataFrame(
        {
            "experience_min_years":
                parsed.map(
                    lambda r: r.min_years
                ),

            "experience_max_years":
                parsed.map(
                    lambda r: r.max_years
                ),

            "experience_status":
                parsed.map(
                    lambda r: r.status
                ),
        },
        index=series.index,
    )


# ============================================================
# Hard requirement check
# ============================================================

def meets_requirement(
    candidate_years: float,
    requirement: ExperienceRequirement,
    *,
    unknown_passes: bool = False,
) -> Optional[bool]:
    """
    Determine whether a candidate satisfies the requirement.

    Returns:

        True
            Candidate satisfies requirement.

        False
            Candidate does not satisfy requirement.

        None
            Requirement cannot be evaluated.

    Important:
        This function is a hard pass/fail helper.

        Our final job-ranking engine should use match_score()
        instead of filtering jobs with this function.
    """

    # --------------------------------------------------------
    # No restriction
    # --------------------------------------------------------

    if requirement.status == "no_restriction":

        return True

    # --------------------------------------------------------
    # Unknown / invalid
    # --------------------------------------------------------

    if requirement.status in {
        "unknown",
        "invalid",
        "invalid_date",
    }:

        if unknown_passes:
            return True

        return None

    # --------------------------------------------------------
    # Open-ended requirement
    #
    # Example:
    # 5+ Yrs
    # --------------------------------------------------------

    if requirement.status == "open_ended":

        return (
            candidate_years
            >= requirement.min_years
        )

    # --------------------------------------------------------
    # Range / exact / months
    # --------------------------------------------------------

    return (
        requirement.min_years
        <= candidate_years
        <= requirement.max_years
    )


# ============================================================
# Soft experience score
# ============================================================

def _linear_falloff(
    difference: float,
    tolerance_years: float,
) -> float:
    """
    Shared linear-penalty helper for every experience-requirement
    branch in match_score().

    difference: how many years outside the requirement the
                candidate is (always >= 0 by the time this is
                called -- callers pass an already-non-negative
                gap, e.g. `minimum - candidate_years`).
    tolerance_years: years over which the score fades from 100%
                      (difference == 0) down to 0%
                      (difference >= tolerance_years).

    A non-positive tolerance_years means "no gradient allowed":
    an exact match still scores 100%, any gap at all scores 0%.
    This also avoids the ZeroDivisionError the original inline
    formula would raise for tolerance_years == 0.
    """

    if tolerance_years <= 0:
        return 100.0 if difference <= 0 else 0.0

    if difference <= 0:
        return 100.0

    if difference >= tolerance_years:
        return 0.0

    score = (1.0 - difference / tolerance_years) * 100.0

    return max(0.0, min(100.0, score))


def match_score(
    candidate_years: float,
    requirement: "ExperienceRequirement",
    tolerance_years: float = 3.0,
) -> float:
    """
    Calculate a soft experience-fit score from 0 to 100.

    Rules:
    - Candidate inside the required range -> 100%
    - Candidate exactly meets a requirement -> 100%
    - Candidate below minimum -> gradual penalty
    - Candidate above maximum -> gradual penalty
    - Penalty reaches 0% after tolerance_years
    - No fixed duration -> 100%
    - Unknown/invalid requirement -> 50%

    Experience is a soft scoring factor.
    It never prevents skill-based job matching.
    """

    if candidate_years is None:
        return 50.0

    try:
        candidate_years = float(candidate_years)
    except (TypeError, ValueError):
        return 50.0

    if not math.isfinite(candidate_years) or candidate_years < 0:
        return 50.0

    # ExperienceRequirement uses: min_years, max_years, status.
    status = getattr(requirement, "status", None)

    if status is None:
        return 50.0

    # ---------------------------------------------------------
    # No experience restriction
    # ---------------------------------------------------------

    if status == "no_restriction":
        return 100.0

    # ---------------------------------------------------------
    # Unknown / invalid requirement
    # ---------------------------------------------------------

    if status in {"unknown", "invalid", "invalid_date"}:
        return 50.0

    # ---------------------------------------------------------
    # Range requirement
    # Example: 5-10 Yrs
    # ---------------------------------------------------------

    if status == "range":
        minimum = requirement.min_years
        maximum = requirement.max_years

        if minimum is None or maximum is None:
            return 50.0

        if minimum > maximum:
            return 50.0

        # Candidate is inside the required range
        if minimum <= candidate_years <= maximum:
            return 100.0

        # Candidate is below the required minimum
        if candidate_years < minimum:
            return _linear_falloff(
                minimum - candidate_years,
                tolerance_years,
            )

        # Candidate is above the required maximum
        return _linear_falloff(
            candidate_years - maximum,
            tolerance_years,
        )

    # ---------------------------------------------------------
    # Exact requirement
    # Example: 10 Yrs
    # ---------------------------------------------------------

    if status == "exact":
        required = requirement.min_years

        if required is None:
            return 50.0

        return _linear_falloff(
            abs(candidate_years - required),
            tolerance_years,
        )

    # ---------------------------------------------------------
    # Open-ended requirement
    # Example: 10+ Yrs
    # ---------------------------------------------------------

    if status == "open_ended":
        minimum = requirement.min_years

        if minimum is None:
            return 50.0

        # Meets or exceeds the minimum
        if candidate_years >= minimum:
            return 100.0

        return _linear_falloff(
            minimum - candidate_years,
            tolerance_years,
        )

    # ---------------------------------------------------------
    # Month-duration requirement
    # Example: 3 months duration
    # ---------------------------------------------------------

    if status == "months":
        required = requirement.min_years

        if required is None:
            return 50.0

        if candidate_years >= required:
            return 100.0

        return _linear_falloff(
            required - candidate_years,
            tolerance_years,
        )

    return 50.0


# ============================================================
# Self-test
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Parser tests
    # --------------------------------------------------------

    test_values = [

        "5-10 Yrs",
        "10-15 Yrs",
        "0-1 Yrs",

        "10 Yrs",
        "0 Yrs",

        "3 months duration",
        "1 month duration",

        "No fixed duration",
        "Not Disclosed",

        "13 Jun",
        "02 Jun - 31 Jul",

        "5+ Yrs",
        "10+ years",

        "2 years",
        "1 yr",

        None,
        "",
        "   ",
    ]

    print(
        f"{'input':22} "
        f"{'min':>10} "
        f"{'max':>10}  "
        f"status"
    )

    print("-" * 65)

    for value in test_values:

        req = parse_experience_requirement(
            value
        )

        print(
            f"{str(value):22} "
            f"{str(req.min_years):>10} "
            f"{str(req.max_years):>10}  "
            f"{req.status}"
        )

    # --------------------------------------------------------
    # Hard matching tests
    # --------------------------------------------------------

    print(
        "\nmeets_requirement examples:"
    )

    r = parse_experience_requirement(
        "5-10 Yrs"
    )

    for yrs in [3, 5, 7, 10, 12]:

        print(
            f"  candidate={yrs:>2} "
            f"vs '5-10 Yrs' -> "
            f"{meets_requirement(yrs, r)}"
        )

    r_open = parse_experience_requirement(
        "5+ Yrs"
    )

    print(
        f"  candidate=3 "
        f"vs '5+ Yrs' -> "
        f"{meets_requirement(3, r_open)}"
    )

    print(
        f"  candidate=8 "
        f"vs '5+ Yrs' -> "
        f"{meets_requirement(8, r_open)}"
    )

    r_unknown = parse_experience_requirement(
        "Not Disclosed"
    )

    print(
        f"  candidate=5 "
        f"vs 'Not Disclosed' "
        f"(strict) -> "
        f"{meets_requirement(5, r_unknown)}"
    )

    print(
        f"  candidate=5 "
        f"vs 'Not Disclosed' "
        f"(permissive) -> "
        f"{meets_requirement(5, r_unknown, unknown_passes=True)}"
    )

    # --------------------------------------------------------
    # Soft scoring tests
    # --------------------------------------------------------

    print(
        "\nmatch_score examples:"
    )

    test_cases = [

        (8.6, "5-10 Yrs"),
        (8.6, "10 Yrs"),
        (8.6, "5-7 Yrs"),
        (8.6, "10-15 Yrs"),

        (8.6, "No fixed duration"),
        (8.6, "Not Disclosed"),
        (8.6, "13 Jun"),
    ]

    for (
        candidate_years,
        requirement_text
    ) in test_cases:

        requirement = (
            parse_experience_requirement(
                requirement_text
            )
        )

        score = match_score(
            candidate_years,
            requirement
        )

        print(
            f"candidate={candidate_years} | "
            f"job='{requirement_text}' | "
            f"status={requirement.status} | "
            f"score={score:.2f}%"
        )