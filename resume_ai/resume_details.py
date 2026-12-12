"""Small, side-effect-free helpers for resume identity and date parsing."""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional, Tuple

from experience_skill_detector import ResumeLine, classify_heading



def extract_candidate_details(
    resume_text: str
) -> Tuple[
    str,
    Optional[str],
    Optional[str]
]:
    """
    Extract:

    - candidate name
    - email
    - phone

    from the current resume.
    """

    lines = [
        line.strip()
        for line in resume_text.splitlines()
        if line.strip()
    ]

    # --------------------------------------------------------
    # Email
    # --------------------------------------------------------

    email = None

    email_match = re.search(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        resume_text
    )

    if email_match:

        email = (
            email_match.group(0)
            .strip()
        )

    # --------------------------------------------------------
    # Phone
    # --------------------------------------------------------

    phone = None

    phone_patterns = [

        r"(?:Phone|Mobile|Contact|Tel|Telephone)"
        r"\s*[:\-]?\s*"
        r"(\+?[\d\s().-]{8,20})",

        r"(?<!\d)"
        r"(?:\+91[\s-]?)?"
        r"[6-9]\d{9}"
        r"(?!\d)",
    ]

    for pattern in phone_patterns:

        phone_match = re.search(
            pattern,
            resume_text,
            flags=re.IGNORECASE
        )

        if phone_match:

            if phone_match.lastindex:

                phone = (
                    phone_match.group(1)
                )

            else:

                phone = (
                    phone_match.group(0)
                )

            phone = re.sub(
                r"[^\d+]",
                "",
                phone
            )

            break

    # --------------------------------------------------------
    # Candidate name
    # --------------------------------------------------------

    name = None

    # First preference:
    # Name: Rahul Kumar

    for line in lines[:20]:

        match = re.match(
            r"^(?:name|candidate name)"
            r"\s*[:\-]\s*(.+)$",
            line,
            flags=re.IGNORECASE
        )

        if match:

            possible_name = (
                match.group(1).strip()
            )

            if possible_name:

                name = possible_name
                break

    # --------------------------------------------------------
    # If no Name: label exists,
    # use first meaningful line.
    # --------------------------------------------------------

    if not name:

        ignored_first_lines = {
            "resume",
            "curriculum vitae",
            "cv",
            "profile",
            "resume profile",
            "curriculum vitae resume",
        }

        for line in lines[:15]:

            lower_line = (
                line.casefold().strip()
            )

            if lower_line in (
                ignored_first_lines
            ):

                continue

            if "@" in line:
                continue

            if re.fullmatch(
                r"[\d\s+().\-]+",
                line
            ):

                continue

            if (
                classify_heading(
                    ResumeLine(
                        text=line
                    )
                )
                is not None
            ):

                continue

            if len(line) <= 100:

                name = line
                break

    if not name:

        name = "Unknown Candidate"

    return (
        name,
        email,
        phone
    )
def parse_experience_date(value):
    """
    Convert experience detector date values into Python date objects.

    Examples:
        May 2022 -> 2022-05-01
        Sep 2019 -> 2019-09-01
        09/2019  -> 2019-09-01
        2019     -> 2019-01-01
        Present  -> None
    """

    if not value:
        return None

    value = str(value).strip()

    if value.casefold() in {
        "present",
        "current",
        "ongoing",
        "till date",
        "till now",
        "to date",
    }:
        return None

    formats = [
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%B %Y",
        "%b %Y",
        "%m/%Y",
        "%m/%y",
        "%Y",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(
                value,
                fmt
            ).date()
        except ValueError:
            continue

    return None
