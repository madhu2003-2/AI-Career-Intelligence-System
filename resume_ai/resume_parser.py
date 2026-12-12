"""Shared section parsing and overlap-aware experience helpers extracted from the role CLI."""
from __future__ import annotations
import re
from datetime import date
from pathlib import Path
from typing import Any
from .resume_details import parse_experience_date
from resume_ai.role_recommender_ai import clean_title
MAX_EVIDENCE_LINES_PER_ROLE = 3
MAX_LINE_CHARS = 180
MAX_SUMMARY_CHARS = 1500
MAX_SECTION_CHARS = 3000
MAX_SECTION_LINES = 8
def _clip(text: Any, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _unique_strings(values: list[Any] | None) -> list[str]:
    """Order-preserving, case-insensitive de-duplication."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            output.append(text)
    return output


def _lines_to_text(lines: list[Any]) -> str:
    """Parser ResumeLine objects -> text, dropping repeated header/footer lines."""
    output: list[str] = []
    seen: set[str] = set()
    for line in lines:
        text = getattr(line, "text", None)
        if not text or not str(text).strip():
            continue
        clean = re.sub(r"\s+", " ", str(text)).strip()
        key = clean.casefold()
        if key not in seen:
            seen.add(key)
            output.append(clean)
    return "\n".join(output)


# ---------------------------------------------------------------------
# Experience helpers
# ---------------------------------------------------------------------
def _calculate_total_experience(entries: list[Any]) -> float:
    """Total professional experience; overlapping jobs are merged, not double-counted."""
    today = date.today()
    intervals: list[tuple[date, date]] = []

    for entry in entries or []:
        start = parse_experience_date(getattr(entry, "start_date", None))
        if start is None or start > today:
            continue
        end = parse_experience_date(getattr(entry, "end_date", None)) or today
        end = min(end, today)
        if end >= start:
            intervals.append((start, end))

    if not intervals:
        return 0.0

    intervals.sort()
    merged_start, merged_end = intervals[0]
    total_days = 0
    for start, end in intervals[1:]:
        if start <= merged_end:
            merged_end = max(merged_end, end)
        else:
            total_days += (merged_end - merged_start).days
            merged_start, merged_end = start, end
    total_days += (merged_end - merged_start).days

    return round(total_days / 365.25, 1)


def _unique_roles(entries: list[Any]) -> list[str]:
    roles: list[str] = []
    seen: set[str] = set()
    for entry in entries or []:
        role = clean_title(getattr(entry, "role", "") or "").strip()
        key = role.casefold()
        if role and key not in seen:
            seen.add(key)
            roles.append(role)
    return roles


def _experience_summary(entries: list[Any]) -> str:
    """Compact, evidence-only summary: one line per role, fair share each."""
    entries = list(entries or [])
    if not entries:
        return ""

    per_block = max(250, MAX_SUMMARY_CHARS // len(entries))
    blocks: list[str] = []

    for entry in entries:
        role = getattr(entry, "role", None) or "Role not identified"
        company = getattr(entry, "company", None) or "Company not identified"

        evidence_lines = [
            _clip(line, MAX_LINE_CHARS)
            for line in (getattr(entry, "raw_text", None) or [])
            if str(line).strip()
        ]
        evidence = " | ".join(evidence_lines[:MAX_EVIDENCE_LINES_PER_ROLE])

        block = f"Role: {role}; Company: {company}"
        if evidence:
            block += f"; Evidence: {evidence}"
        blocks.append(_clip(block, per_block))

    return "\n".join(blocks)[:MAX_SUMMARY_CHARS]


# ---------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------
SECTION_ALIASES: dict[str, set[str]] = {
    "education": {
        "education",
        "academic background",
        "educational background",
        "educational qualification",
        "educational qualifications",
        "qualifications",
        "academic qualifications",
        "education & qualifications",
        "education qualifications",
        "education qualification",
        "education and qualifications",
        "education details",
        "educational details",
        "academic details",
        "academic credentials",
        "education & training",
    },
    "projects": {
        "projects",
        "academic projects",
        "personal projects",
        "projects experience",
        "project experience",
        "key projects",
        "selected projects",
    },
    "internships": {
        "internship",
        "internships",
        "internship experience",
        "internship experiences",
    },
    "certifications": {
        "certification",
        "certifications",
        "certificates",
        "professional certifications",
        "licenses & certifications",
        "courses & certifications",
        "certifications & trainings",
        "certifications & training",
        "certifications and trainings",
        "trainings & certifications",
        "training & certifications",
        "certifications trainings",
    },
}

# A heading that mixes tools/skills with certifications, e.g.
# "Technology · Tools | Certifications · Trainings". Only the lines that look
# like certifications are kept from such a section (the rest are tool lists).
_TOOL_WORDS = {"technology", "technologies", "tools", "skills", "platforms", "technical"}
_CERT_LINE = re.compile(r"certif|licen[sc]e|\btrained\b|\bpmp\b|\bpmi\b|\bsafe\b|\bcsm\b", re.I)
_MIXED_CERT = "certifications+tools"

# Headings that are NOT one of the four sections above but END a section,
# so e.g. Education does not swallow Skills/Declaration.
OTHER_HEADINGS: set[str] = {
    "experience", "work experience", "professional experience",
    "employment history", "work history", "career history",
    "skills", "technical skills", "key skills", "core skills",
    "core competencies", "technical proficiency", "technologies", "tools",
    "summary", "professional summary", "career summary", "profile",
    "objective", "career objective", "about me",
    "achievements", "awards", "accomplishments", "awards & achievements",
    "languages", "hobbies", "interests", "references", "declaration",
    "personal details", "personal information", "personal profile",
    "publications", "training", "extracurricular activities",
    "responsibilities", "contact", "contact details",
}


def _normalise_heading(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9&/+#.\- ]+", " ", text)
    return re.sub(r"\s+", " ", clean).strip().casefold()


def _heading_kind(text: str) -> str | None:
    """Return a section name, "other" for any other known heading, else None."""
    normalized = _normalise_heading(text)
    if not normalized or len(normalized.split()) > 6:
        return None
    for section_name, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return section_name
    words = set(normalized.split())
    if words & _TOOL_WORDS and any(w.startswith("certif") for w in words):
        return _MIXED_CERT
    if normalized in OTHER_HEADINGS:
        return "other"
    # Unknown wording ("Academic Profile", "Projects Undertaken", "Licences"): a heading
    # of a kind when EVERY word is a keyword or harmless filler and one is a keyword.
    # "Certified Scrum Master" or "Academic Excellence Award" therefore never match.
    if len(words) <= 5:
        for section_name, (keywords, filler) in _KIND_WORDS.items():
            if words & keywords and words <= keywords | filler | _GLUE_WORDS:
                return section_name
    return None


_GLUE_WORDS = {"and", "&", "of", "key", "additional", "relevant", "professional", "other"}
_KIND_WORDS: dict[str, tuple[set[str], set[str]]] = {
    "projects": (
        {"project", "projects"},
        {"academic", "personal", "selected", "major", "notable", "undertaken", "experience",
         "handled", "portfolio", "minor", "final", "year", "mini", "side", "open", "source",
         "technical", "college", "work", "highlights"},
    ),
    "internships": (
        {"internship", "internships", "apprenticeship", "apprenticeships", "industrial"},
        {"experience", "experiences", "training", "summer", "work"},
    ),
    "certifications": (
        {"certification", "certifications", "certificate", "certificates", "license", "licenses",
         "licence", "licences", "licensure", "accreditation", "accreditations", "courses"},
        {"training", "trainings", "online", "technical"},
    ),
    "education": (
        {"education", "educational", "academic", "academics", "qualification", "qualifications",
         "scholastic"},
        {"details", "background", "profile", "record", "summary", "history", "credentials",
         "training", "highest"},
    ),
}
_INLINE_KINDS = {"education", "certifications", "internships"}


def _split_inline_heading(text: str) -> tuple[str | None, str]:
    """'Education: B.Sc Physics, 2023' -> ('education', 'B.Sc Physics, 2023').

    Only for kinds where a label with content is unambiguous. 'Projects: Jira, Tableau'
    is usually a tools label, so projects are never taken from an inline label.
    """
    head, sep, rest = text.partition(":")
    if not sep or not rest.strip() or len(head.split()) > 4:
        return None, ""
    kind = _heading_kind(head)
    if kind in _INLINE_KINDS or kind == "other":
        return kind, rest.strip()
    return None, ""


def _extract_resume_sections(lines: list[Any]) -> dict[str, list[str]]:
    """One pass over the document; bounded by line AND character limits.

    Conservative on purpose: unrecognised headings produce no section rather
    than invented content. A section that appears twice is merged.
    """
    sections: dict[str, list[str]] = {name: [] for name in SECTION_ALIASES}
    chars_used: dict[str, int] = {name: 0 for name in SECTION_ALIASES}
    current: str | None = None
    mixed = False  # inside a "Tools | Certifications" section: keep certification lines only

    def add(section: str, text: str) -> None:
        bucket = sections[section]
        if len(bucket) >= MAX_SECTION_LINES:
            return
        clipped = _clip(text, MAX_LINE_CHARS)
        if chars_used[section] + len(clipped) > MAX_SECTION_CHARS:
            return
        if clipped.casefold() in {item.casefold() for item in bucket}:
            return
        bucket.append(clipped)
        chars_used[section] += len(clipped)

    for line in lines:
        value = getattr(line, "text", None)
        text = str(value).strip() if value else ""
        if not text:
            continue

        kind = _heading_kind(text)
        if kind is not None:
            mixed = kind == _MIXED_CERT
            current = "certifications" if mixed else (kind if kind in SECTION_ALIASES else None)
            continue

        # Compact style: "Education: B.Sc Physics, 2023" / "Skills: Python, SQL" on one line.
        inline_kind, rest = _split_inline_heading(text)
        if inline_kind is not None:
            current, mixed = None, False
            if inline_kind in SECTION_ALIASES:
                add(inline_kind, rest)
            continue

        if current is None:
            continue
        if mixed and not _CERT_LINE.search(text):
            continue
        add(current, text)

    return sections


# ---------------------------------------------------------------------
# Reading the DOCX (tables included)
# ---------------------------------------------------------------------
class _TextLine:
    """Minimal stand-in for the parser's ResumeLine (only .text is used here)."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


def _read_docx_with_tables(path: Path) -> list[_TextLine]:
    """Body paragraphs AND table cells in document order.

    Many resume templates put whole sections (or the entire resume) inside tables;
    a paragraph-only reader returns nothing for those. Merged cells repeat the same
    text, so each cell is read once.
    """
    from docx import Document  # python-docx (already needed by the project's parser)
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    output: list[_TextLine] = []

    def walk(container: Any) -> None:
        # Document -> its <w:body>; table cell -> its <w:tc>
        root = container.element.body if hasattr(container, "element") else container._tc
        for child in root.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = Paragraph(child, container).text.strip()
                if text:
                    output.append(_TextLine(text))
            elif tag == "tbl":
                seen_cells: set[int] = set()
                for row in Table(child, container).rows:
                    for cell in row.cells:
                        if id(cell._tc) in seen_cells:
                            continue
                        seen_cells.add(id(cell._tc))
                        walk(cell)

    walk(document)
    return output


# ---------------------------------------------------------------------
# AI profile
# ---------------------------------------------------------------------
def _build_ai_profile(
    profile: dict[str, Any],
    sections: dict[str, list[str]],
) -> dict[str, Any]:
    """Compact profile sent to the engine.

    The Resume Profile Builder already analysed the DOCX; the extracted
    sections give the model explicit education/project/internship/
    certification fields. The full resume text is NOT part of this profile:
    it is passed separately to the fast engine (see main()).
    """
    entries = profile.get("experience_entries", []) or []

    ai_profile: dict[str, Any] = {
        "candidate_name": profile.get("candidate_name") or "Unknown Candidate",
        "experience_years": _calculate_total_experience(entries),
        "experience_roles": _unique_roles(entries)[:5],
        "skills": _unique_strings(profile.get("unique_skills", []))[:30],
        "experience_summary": _experience_summary(entries),
    }

    for key in ("education", "projects", "internships", "certifications"):
        values = _unique_strings(sections.get(key, []))
        if values:
            ai_profile[key] = values

    return ai_profile
