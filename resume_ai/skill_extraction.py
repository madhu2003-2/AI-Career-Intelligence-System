"""Pure helpers for extracting structured skills from resume text."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from experience_skill_detector import ResumeLine, classify_heading

SKILL_CATEGORY_LABELS = {
    # Technical skills (core, since this drives resume parsing)
    "technical skills",
    "technical skill",
    "tech skills",
    "tech skill",
    "hard skills",
    "hard skill",
    "core technical skills",
    "key technical skills",
    "relevant technical skills",
    "technical competencies",
    "technical competency",
    "technical proficiencies",
    "technical proficiency",
    "technical expertise",
    "areas of technical expertise",
    "technical qualifications",
    "it skills",
    "computer skills",
    "digital skills",
    "software skills",
    "professional skills",
    "core skills",
    "key skills",
    "relevant skills",
    "skills summary",
    "skill set",
    "skillset",
    "areas of expertise",
    "areas of proficiency",
    "core competencies",
    "competencies",
    "competency",
    "qualifications",

    # Languages
    "computer languages",
    "computer language",
    "programming languages",
    "programming language",
    "scripting languages",
    "scripting language",
    "query languages",
    "query language",
    "markup languages",
    "markup language",
    "languages",

    # Databases
    "database concepts",
    "database concept",
    "database architectures",
    "database architecture",
    "databases",
    "database",

    # Systems & Platforms
    "operating systems",
    "operating system",
    "cloud platforms",
    "cloud platform",
    "platforms",
    "platform",

    # Tools & Software
    "tools",
    "tool",
    "software",
    "applications",
    "application",
    "development tools",
    "developer tools",
    "testing tools",
    "testing frameworks",
    "version control systems",
    "version control system",
    "ci/cd tools",
    "collaboration tools",
    "project management tools",
    "reporting tools",
    "data visualization tools",
    "business modelling tools",
    "business modeling tools",
    "management tools",
    "design tools",
    "automation tools",
    "productivity tools",

    # Frameworks & Libraries
    "frameworks",
    "framework",
    "libraries",
    "library",
    "machine learning frameworks",

    # Methodologies & Concepts
    "methodologies",
    "methodology",
    "concepts",
    "concept",
    "techniques",
    "technique",
    "algorithms",
    "algorithm",
    "design patterns",
    "design pattern",
    "software architectures",
    "software architecture",

    # Domain/Industry
    "technologies",
    "technology",
    "subject knowledge",
    "domain knowledge",
    "industry knowledge",
    "functional skills",
    "functional expertise",

    # Specific technical areas
    "web technologies",
    "web technology",
    "networking concepts",
    "networking concept",
    "security concepts",
    "security concept",
    "apis",
    "api",
    "data engineering tools",
    "devops tools",
    "ai/ml tools",
    "cloud technologies",

    # Standards & Credentials
    "protocols",
    "protocol",
    "standards",
    "standard",
    "certifications",
    "certification",
    "licenses",
    "license",

    # Human/soft skills
    "soft skills",
    "soft skill",
    "interpersonal skills",
    "leadership skills",
    "communication skills",
    "analytical skills",
    "problem-solving skills",
    "organizational skills",
    "management skills",
    "people skills",
    "personal skills",
    "transferable skills",
    "general skills",
    "other skills",
    "additional skills",
    "miscellaneous skills",
}
CELL_DELIMITER = re.compile(r"\||\t")
def clean_skill_value(value: str) -> str:
    """
    Normalize whitespace and strip bullets/punctuation around a skill.

    A LEADING '.' is kept on purpose so '.NET' does not become 'NET'.
    """

    value = re.sub(
        r"\s+",
        " ",
        value
    ).strip()

    value = value.lstrip(
        " :;-|/,\u2022\u00b7\u25aa\u25cf*"
    )

    value = value.rstrip(
        " :;-|/,."
    )

    return value
def is_skill_category(value: str) -> bool:
    if not value:
        return False

    normalized = value.strip().lower()

    # Remove trailing punctuation like ":" or "-" (e.g. "Technical Skills:" -> "technical skills")
    normalized = re.sub(r"[:\-–—]+$", "", normalized).strip()

    # Collapse multiple spaces
    normalized = re.sub(r"\s+", " ", normalized)

    # Direct exact match against known labels
    if normalized in SKILL_CATEGORY_LABELS:
        return True

    # Handle common connector patterns, e.g. "Technical Skills & Tools",
    # "Skills / Technologies", "Tools and Technologies"
    parts = re.split(r"\s*(?:&|/|,|\band\b)\s*", normalized)
    for part in parts:
        part = part.strip()
        if part in SKILL_CATEGORY_LABELS:
            return True

    return False
def split_cells(line: str) -> List[str]:
    """
    Split a table row on ``|`` or tab while preserving empty cells.

    Empty cells matter because they preserve the original DOCX column
    positions.
    """

    parts = CELL_DELIMITER.split(line.strip())

    return [
        clean_skill_value(part) if part.strip() else ""
        for part in parts
    ]
def split_skill_items(cell: str) -> List[str]:
    """
    Split one cell into technical-skill items.

    Separators:
      - comma
      - semicolon
      - slash surrounded by whitespace

    Bare slashes are preserved for values such as TCP/IP, CI/CD and PL/SQL.
    Commas inside brackets are also preserved.
    """

    chunks: List[str] = []
    buf: List[str] = []
    depth = 0

    for ch in cell:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)

        if depth == 0 and ch in ",;":
            chunks.append("".join(buf))
            buf = []
        else:
            buf.append(ch)

    chunks.append("".join(buf))

    raw_items: List[str] = []

    for chunk in chunks:
        for part in re.split(r"\s+/\s+", chunk):

            skill = clean_skill_value(part)

            if not skill:
                continue

            # Ignore this phrase because it is a resume-text fragment,
            # not a standalone technical skill.
            if skill.casefold() == "operation and maintenance":
                continue

            # Normalize different forms of MySQL wording.
            if skill.casefold() in {
                "mysql’s server",
                "mysql's server",
                "mysql server",
            }:
                skill = "MySQL"

            raw_items.append(skill)

    # Repair the common phrase:
    #   configuration, operation, and maintenance
    # into:
    #   configuration
    #   operation and maintenance
    skills: List[str] = []
    i = 0

    while i < len(raw_items):
        current = raw_items[i]

        if (
            i + 1 < len(raw_items)
            and raw_items[i + 1].casefold() == "and maintenance"
        ):
            skills.append(
                f"{current} and maintenance"
            )
            i += 2
            continue

        if (
            i + 2 < len(raw_items)
            and raw_items[i + 1].casefold() == "and"
            and raw_items[i + 2].casefold() == "maintenance"
        ):
            skills.append(
                f"{current} and maintenance"
            )
            i += 3
            continue

        skills.append(current)
        i += 1

    return skills
def is_embedded_skill_header(value: str) -> bool:
    """
    Return True when a table cell looks like a category label that also
    contains an inline list of skills, e.g.

    Front/Backend web development such HTML, Sass, CSS, JavaScript
    """

    if not value:
        return False

    normalized = value.casefold().strip()

    markers = (
        " such ",
        " such as ",
        " including ",
        " includes ",
    )

    return (
        any(marker in normalized for marker in markers)
        and "," in value
    )
def split_embedded_skill_header(value: str) -> Tuple[str, List[str]]:
    """
    Split a hybrid category/header cell into a category label and the
    skills embedded in the same cell.

    Example:
        Front/Backend web development such HTML, Sass, CSS

    returns:
        ("Front/Backend web development", ["HTML", "Sass", "CSS"])
    """

    if not value:
        return "", []

    match = re.search(
        r"\b(?:such(?:\s+as)?|including|includes)\b",
        value,
        flags=re.IGNORECASE
    )

    if not match:
        return value.strip(), []

    category = value[:match.start()].strip(" :,-")
    skill_text = value[match.end():].strip(" :,-")

    return category, split_skill_items(skill_text)
def is_category_row(
    cells: List[str]
) -> bool:
    """
    Detect the first/header row of a technical-skills table.

    A normal header contains only category labels. A DOCX resume can also
    contain a hybrid header where one category cell includes an inline list
    of skills; that form is supported as well.
    """

    meaningful = [
        c.strip()
        for c in cells
        if c.strip()
    ]

    if len(meaningful) < 2:
        return False

    category_count = sum(
        1
        for cell in meaningful
        if is_skill_category(cell)
        or is_embedded_skill_header(cell)
    )

    # A conventional header row has at least two category/header cells.
    return category_count >= 2
def is_separator_row(
    cells: List[str]
) -> bool:
    """
    Markdown-style separator rows.
    """

    return all(
        re.fullmatch(
            r"[-: ]*",
            c
        )
        for c in cells
    )
def add_skill(
    structured: Dict[str, List[str]],
    category: str,
    skill: str
) -> None:
    """
    Append a skill to a category,
    ignoring duplicates case-insensitively.
    """

    bucket = structured.setdefault(
        category,
        []
    )

    if skill.casefold() not in {
        s.casefold()
        for s in bucket
    }:

        bucket.append(skill)
def _classify_heading_safe(
    resume_line: ResumeLine,
) -> Optional[str]:
    """
    Safe wrapper around classify_heading().
    """

    try:

        return classify_heading(
            resume_line
        )

    except (
        TypeError,
        AttributeError
    ):

        return None
def extract_technical_skills_section(
    resume_text: str
) -> str:
    """
    Extract the Technical Skills section from resume text.

    1. Take the text under a 'skills' heading.
    2. If that text has no category-header table,
       search elsewhere in the resume for such a table.
    """

    lines = resume_text.splitlines()

    resume_lines = [
        ResumeLine(
            text=line.strip()
        )
        for line in lines
    ]

    section_start: Optional[int] = None

    for i, line in enumerate(
        resume_lines
    ):

        if (
            _classify_heading_safe(line)
            == "skills"
        ):

            section_start = i
            break

    section_lines: List[str] = []

    if section_start is not None:

        for i in range(
            section_start + 1,
            len(resume_lines)
        ):

            category = (
                _classify_heading_safe(
                    resume_lines[i]
                )
            )

            if (
                category is not None
                and category != "skills"
            ):

                break

            if resume_lines[i].text:

                section_lines.append(
                    resume_lines[i].text
                )

    section_text = "\n".join(
        section_lines
    ).strip()

    has_table = any(
        is_category_row(
            split_cells(line)
        )
        for line in section_lines
    )

    if not has_table:

        for i, line in enumerate(lines):

            if not is_category_row(
                split_cells(line)
            ):

                continue

            table_lines = [
                line.strip()
            ]

            for j in range(
                i + 1,
                len(lines)
            ):

                text = lines[j].strip()

                if not text:
                    continue

                heading = (
                    _classify_heading_safe(
                        ResumeLine(
                            text=text
                        )
                    )
                )

                if heading not in (
                    None,
                    "skills"
                ):

                    break

                table_lines.append(
                    text
                )

            return "\n".join(
                table_lines
            )

    return section_text
def extract_structured_technical_skills(
    skills_section: str,
) -> Dict[str, List[str]]:
    """
    Extract technical skills while preserving categories.

    Supports:
      1. normal DOCX table headers
      2. hybrid header cells containing inline skills
      3. plain category lists
      4. ``Category: skill1, skill2`` lines
    """

    structured: Dict[str, List[str]] = {}

    lines = [
        line.strip()
        for line in skills_section.splitlines()
        if line.strip()
    ]

    if not lines:
        return structured

    # --------------------------------------------------------
    # (a) Table with a header row
    # --------------------------------------------------------
    header_index: Optional[int] = None

    for i, line in enumerate(lines):
        if is_category_row(split_cells(line)):
            header_index = i
            break

    if header_index is not None:
        raw_headers = split_cells(lines[header_index])
        headers: List[str] = []

        # Build stable headers from the first detected header row.
        for raw_header in raw_headers:
            header = raw_header.strip()

            if not header:
                headers.append("")
                continue

            if is_embedded_skill_header(header):
                category, embedded_skills = split_embedded_skill_header(header)
                category = category or "Technical Skills"
                headers.append(category)

                for skill in embedded_skills:
                    if (
                        skill
                        and not is_skill_category(skill)
                    ):
                        add_skill(
                            structured,
                            category,
                            skill
                        )
                continue

            headers.append(header)

            if header:
                structured.setdefault(header, [])

        # ----------------------------------------------------
        # Every row after the first header row is DATA.
        # We deliberately do not re-detect headers here.
        # ----------------------------------------------------
        for line in lines[header_index + 1:]:
            cells = split_cells(line)

            if not cells or is_separator_row(cells):
                continue

            for idx, cell in enumerate(cells):
                if idx >= len(headers) or not headers[idx]:
                    continue

                for skill in split_skill_items(cell):
                    skill = skill.strip()

                    if not skill:
                        continue

                    if is_skill_category(skill):
                        continue

                    add_skill(
                        structured,
                        headers[idx],
                        skill
                    )

        return {
            key: value
            for key, value in structured.items()
            if value
        }

    # --------------------------------------------------------
    # (b) Plain list / Category: skills
    # --------------------------------------------------------
    current = "Technical Skills"

    for line in lines:
        label = line.rstrip(": ").strip()

        if is_skill_category(label):
            current = label
            continue

        category = current
        rest = line

        # Example:
        #   Programming Languages: Python, Java, SQL
        m = re.match(
            r"^([A-Za-z][A-Za-z0-9 &/+#().\-]{1,60}):\s*(.+)$",
            line
        )

        if (
            m
            and "," not in m.group(1)
            and not re.match(r"^(https?:)?//", m.group(2))
        ):
            category = m.group(1).strip()
            rest = m.group(2)

            if is_skill_category(category):
                current = category

        # A plain line can itself contain a hybrid category/list.
        if is_embedded_skill_header(rest):
            embedded_category, embedded_skills = split_embedded_skill_header(rest)
            category = embedded_category or category

            for skill in embedded_skills:
                if skill and not is_skill_category(skill):
                    add_skill(
                        structured,
                        category,
                        skill
                    )
            continue

        for cell in CELL_DELIMITER.split(rest):
            for skill in split_skill_items(cell):
                skill = skill.strip()

                if not skill:
                    continue

                if is_skill_category(skill):
                    continue

                add_skill(
                    structured,
                    category,
                    skill
                )

    return {
        key: value
        for key, value in structured.items()
        if value
    }
def flatten_structured_skills(
    structured_skills: Dict[
        str,
        List[str]
    ]
) -> List[str]:

    return [
        s
        for skills in structured_skills.values()
        for s in skills
        if s
    ]
def combine_and_deduplicate(
    experience_skills: List[str],
    technical_skills: List[str]
) -> List[str]:
    """
    Case-insensitive de-duplication.
    """

    unique: List[str] = []

    seen = set()

    for skill in (
        experience_skills
        + technical_skills
    ):

        clean = clean_skill_value(
            skill
        )

        if (
            clean
            and clean.casefold()
            not in seen
        ):

            seen.add(
                clean.casefold()
            )

            unique.append(
                clean
            )

    return unique
