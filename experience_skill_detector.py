import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table


HEADING_SYNONYMS: Dict[str, List[str]] = {

    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "professional work experience",
        "employment history",
        "career history",
        "career experience",
        "relevant experience",
        "work history",
        "professional background",
        "employment record",
        "career record",
    ],

    "education": [
        "education",
        "educational qualifications",
        "education qualifications",
        "academic background",
        "academic qualifications",
        "academic history",
    ],

    "skills": [
        "skills",
        "technical skills",
        "core skills",
        "key skills",
        "skills summary",
        "areas of expertise",
        "technical expertise",
        "technology skills",
        "technology and tools",
        "tools and technologies",
        "technology tools certifications trainings",
    ],

    "projects": [
        "projects",
        "key projects",
        "academic projects",
        "professional projects",
        "project experience",
    ],

    "certifications": [
        "certifications",
        "certification",
        "licenses and certifications",
        "certifications and trainings",
        "certifications trainings",
    ],

    "achievements": [
        "achievements",
        "career highlights",
        "awards",
        "honors",
        "accomplishments",
    ],

    "extra_curricular": [
        "extra curricular activities",
        "extra curricular activities achievements",
        "co curricular activities",
        "extra curricular",
    ],

    "strengths": [
        "strengths",
        "core competencies",
        "key competencies",
    ],

    "hobbies": [
        "hobbies",
        "interests",
        "hobbies and interests",
    ],

    "personal_details": [
        "personal details",
        "personal information",
        "contact details",
    ],

    "languages": [
        "languages known",
        "languages",
        "language skills",
    ],

    "declaration": [
        "declaration",
    ],

    "summary": [
        "profile summary",
        "professional summary",
        "summary",
        "career objective",
        "objective",
        "professional objective",
    ],
}


def normalize(text: str) -> str:

    text = text.casefold()

    text = text.replace("&", " and ")

    text = re.sub(r"[^a-z0-9+#./\-\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def word_set(text: str) -> set:
    return set(normalize(text).split())


_SYNONYM_WORDSETS: Dict[str, List[set]] = {
    category: [word_set(phrase) for phrase in phrases]
    for category, phrases in HEADING_SYNONYMS.items()
}


@dataclass
class ResumeLine:
    text: str
    is_bold: bool = False
    style_name: str = ""
    source_type: str = "paragraph"
    source_index: int = 0


@dataclass
class SkillEvidence:
    skill: str
    evidence: str
    confidence: str


@dataclass
class ExperienceEntry:
    raw_text: List[str] = field(default_factory=list)

    company: Optional[str] = None
    role: Optional[str] = None

    start_date: Optional[str] = None
    end_date: Optional[str] = None

    skills: List[SkillEvidence] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.raw_text)


def jaccard(a: set, b: set) -> float:

    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)


def looks_like_heading(line: ResumeLine) -> bool:

    text = line.text.strip()

    if not text:
        return False

    normalized = normalize(text)

    words = word_set(text)

    if len(words) > 8:
        return False

    if len(text) > 100:
        return False

    style = line.style_name.casefold()

    if (
        "heading" in style
        or "title" in style
        or "subtitle" in style
    ):
        return True

    best_score = 0.0

    for synonym_sets in _SYNONYM_WORDSETS.values():

        for synonym_words in synonym_sets:

            score = jaccard(words, synonym_words)

            if score > best_score:
                best_score = score

    for phrases in HEADING_SYNONYMS.values():

        for phrase in phrases:

            if normalized == normalize(phrase):
                return True

    if line.is_bold and best_score >= 0.40:
        return True

    if best_score >= 0.80:
        return True

    return False


def classify_heading(line: ResumeLine) -> Optional[str]:

    if not looks_like_heading(line):
        return None

    text = normalize(line.text)

    for category, phrases in HEADING_SYNONYMS.items():

        for phrase in phrases:

            if text == normalize(phrase):
                return category

    words = word_set(line.text)

    best_category = None
    best_score = 0.0

    for category, synonym_sets in _SYNONYM_WORDSETS.items():

        score = max(
            jaccard(words, synonym)
            for synonym in synonym_sets
        )

        if score > best_score:

            best_score = score
            best_category = category

    if best_score >= 0.80:

        return best_category

    if line.is_bold and best_score >= 0.40:

        return best_category

    return None


def _is_bold(paragraph: Paragraph) -> bool:

    runs = [
        run
        for run in paragraph.runs
        if run.text.strip()
    ]

    if not runs:
        return False

    return any(run.bold is True for run in runs)


def _paragraph_style(paragraph: Paragraph) -> str:

    try:
        return paragraph.style.name or ""
    except Exception:
        return ""


def _read_table(
    table: Table,
    start_index: int
) -> List[ResumeLine]:

    result = []

    index = start_index

    for row in table.rows:

        # IMPORTANT:
        # Keep empty cells so the original column positions
        # are preserved.
        cells = [
            cell.text.strip()
            for cell in row.cells
        ]

        # Ignore completely empty rows.
        if not any(cells):
            continue

        combined = " | ".join(cells)

        result.append(
            ResumeLine(
                text=combined,
                is_bold=False,
                style_name="",
                source_type="table",
                source_index=index,
            )
        )

        index += 1

    return result

def read_document(file_path: Path) -> List[ResumeLine]:

    document = Document(file_path)

    result: List[ResumeLine] = []

    index = 0

    for element in document.element.body:

        tag = element.tag.lower()

        if tag.endswith("}p"):

            for paragraph in document.paragraphs:

                if paragraph._p is element:

                    text = paragraph.text.strip()

                    if text:

                        result.append(
                            ResumeLine(
                                text=text,
                                is_bold=_is_bold(paragraph),
                                style_name=_paragraph_style(paragraph),
                                source_type="paragraph",
                                source_index=index,
                            )
                        )

                        index += 1

                    break

        elif tag.endswith("}tbl"):

            for table in document.tables:

                if table._tbl is element:

                    table_lines = _read_table(
                        table,
                        index
                    )

                    result.extend(table_lines)

                    index += len(table_lines)

                    break

    return result


def extract_experience_section(
    lines: List[ResumeLine],
) -> List[ResumeLine]:

    start_index: Optional[int] = None

    for i, line in enumerate(lines):

        category = classify_heading(line)

        if category == "experience":

            start_index = i + 1

            break

    if start_index is None:

        return []

    end_index = len(lines)

    for i in range(start_index, len(lines)):

        category = classify_heading(lines[i])

        if category is None:

            continue

        if category != "experience":

            end_index = i

            break

    return lines[start_index:end_index]


MONTH_PATTERN = r"""
(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|
May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|
Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)
"""

DATE_PATTERN = re.compile(
    r"""
    (?:
        \b\d{1,2}/\d{2,4}\b

        |

       \b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|
        May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|
        Sep(?:t(?:ember)?)?|
        Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b|

        \b(?:19|20)\d{2}\b
    )
    """,
    re.IGNORECASE | re.VERBOSE
)

def extract_dates(text: str):

    normalized = (
        text
        .replace("–", "-")
        .replace("—", "-")
        .replace("−", "-")
    )

    matches = [
        match.group(0).strip()
        for match in DATE_PATTERN.finditer(normalized)
    ]

    unique_matches = []

    for value in matches:
        if value not in unique_matches:
            unique_matches.append(value)

    if len(unique_matches) >= 2:
        return unique_matches[0], unique_matches[1]

    if len(unique_matches) == 1:

        if re.search(
            r"\b(?:present|current|till\s+date|to\s+date|ongoing)\b",
            normalized,
            re.IGNORECASE
        ):
            return unique_matches[0], "Present"

        return unique_matches[0], None

    return None, None

ROLE_KEYWORDS = (
    "engineer",
    "developer",
    "manager",
    "lead",
    "architect",
    "analyst",
    "consultant",
    "recruiter",
    "specialist",
    "administrator",
    "director",
    "intern",
    "trainee",
    "scientist",
    "program manager",
    "project manager",
    "product manager",
    "designer",
    "executive",
    "officer",
    "associate",
)

def is_environment_line(text: str) -> bool:

    if not text:
        return False

    lower_text = text.casefold().strip()

    return bool(
        re.match(
            r"^(environment|technical\s+environment|tools|technologies)\s*:",
            lower_text,
            re.IGNORECASE
        )
    )
def looks_like_role(text: str) -> bool:

    if not text:
        return False
    if is_environment_line(text):
        return False

    text = text.strip()

    if len(text) > 170:
        return False

    if text.endswith((".", ":", ";")):
        return False

    lower_text = text.casefold()

    description_starters = [
        "the ",
        "this ",
        "these ",
        "those ",
        "responsible for ",
        "worked ",
        "working ",
        "developed ",
        "performed ",
        "conducted ",
        "involved ",
        "provided ",
        "assisted ",
        "managed ",
        "created ",
        "designed ",
        "handled ",
        "participated ",
        "coordinated ",
        "implemented ",
        "supported ",
        "gathered ",
        "analyzed ",
        "proficient ",
        "adept ",
        "extensively ",
    ]

    if any(
        lower_text.startswith(prefix)
        for prefix in description_starters
    ):
        return False

    role_keywords = [
        "analyst",
        "engineer",
        "developer",
        "manager",
        "director",
        "consultant",
        "architect",
        "administrator",
        "specialist",
        "recruiter",
        "scientist",
        "designer",
        "lead",
        "coordinator",
        "executive",
        "intern",
        "associate",
        "officer",
        "supervisor",
        "programmer",
        "tester",
        "qa",
        "scrum master",
        "product owner",
    ]

    if any(
        keyword in lower_text
        for keyword in role_keywords
    ):
        return True

    joined_role_patterns = [
        r"\bbusinessanalyst\b",
        r"\bsoftwareengineer\b",
        r"\bdataanalyst\b",
        r"\bdatascientist\b",
        r"\bsoftwaredeveloper\b",
        r"\bprojectmanager\b",
        r"\bproductmanager\b",
        r"\btechnicallead\b",
    ]

    for pattern in joined_role_patterns:
        if re.search(pattern, lower_text):
            return True

    return False
def clean_candidate_text(text: str) -> str:

    text = text.strip()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text

def extract_role_company(
    lines: List[str],
) -> Tuple[Optional[str], Optional[str]]:

    company = None
    role = None

    cleaned_lines = []

    for line in lines:
        clean = clean_candidate_text(line)

        if clean:
            cleaned_lines.append(clean)

    if not cleaned_lines:
        return role, company

    date_index = None

    for i, line in enumerate(cleaned_lines[:8]):

        if is_environment_line(line):
            continue

        start_date, end_date = extract_dates(line)

        if start_date:
            date_index = i
            break

    def extract_role_before_location(
        text: str
    ) -> Optional[str]:

        text = clean_candidate_text(text)

        if not text:
            return None

        parts = [
            part.strip()
            for part in text.split(",")
            if part.strip()
        ]

        if len(parts) >= 3:

            last_part = parts[-1].casefold()
            second_last = parts[-2].casefold()

            countries = {
                "usa",
                "india",
                "canada",
                "uk",
                "uae",
            }

            states = {
                "al", "ak", "az", "ar", "ca", "co",
                "ct", "de", "fl", "ga", "hi", "id",
                "il", "in", "ia", "ks", "ky", "la",
                "me", "md", "ma", "mi", "mn", "ms",
                "mo", "mt", "ne", "nv", "nh", "nj",
                "nm", "ny", "nc", "nd", "oh", "ok",
                "or", "pa", "ri", "sc", "sd", "tn",
                "tx", "ut", "vt", "va", "wa", "wv",
                "wi", "wy",

                "ka",
                "ts",
                "tn",
                "mh",
                "dl",
                "gj",
                "kl",
                "ap",
                "up",
                "mp",
                "wb",
            }

            if (
                last_part in countries
                and second_last in states
            ):

                role_and_city = parts[0]

                role_keywords = [
                    "program manager",
                    "project manager",
                    "product manager",
                    "scrum master",
                    "product owner",
                    "administrator",
                    "consultant",
                    "architect",
                    "specialist",
                    "scientist",
                    "developer",
                    "engineer",
                    "manager",
                    "director",
                    "designer",
                    "recruiter",
                    "coordinator",
                    "supervisor",
                    "programmer",
                    "tester",
                    "analyst",
                    "associate",
                    "officer",
                    "executive",
                    "lead",
                    "intern",
                    "trainee",
                ]

                lower_text = role_and_city.casefold()

                role_end_positions = []

                for keyword in role_keywords:

                    position = lower_text.rfind(
                        keyword
                    )

                    if position != -1:

                        role_end_positions.append(
                            position + len(keyword)
                        )

                if role_end_positions:

                    role_end = max(
                        role_end_positions
                    )

                    role_candidate = (
                        role_and_city[:role_end]
                        .strip()
                    )

                    if looks_like_role(
                        role_candidate
                    ):
                        return role_candidate

        if len(parts) >= 2:

            last_part = parts[-1].casefold()

            countries = {
                "usa",
                "india",
                "canada",
                "uk",
                "uae",
            }

            if last_part in countries:

                role_and_city = parts[0]

                role_keywords = [
                    "program manager",
                    "project manager",
                    "product manager",
                    "scrum master",
                    "product owner",
                    "administrator",
                    "consultant",
                    "architect",
                    "specialist",
                    "scientist",
                    "developer",
                    "engineer",
                    "manager",
                    "director",
                    "designer",
                    "recruiter",
                    "coordinator",
                    "supervisor",
                    "programmer",
                    "tester",
                    "analyst",
                    "associate",
                    "officer",
                    "executive",
                    "lead",
                    "intern",
                    "trainee",
                ]

                lower_text = role_and_city.casefold()

                role_end_positions = []

                for keyword in role_keywords:

                    position = lower_text.rfind(
                        keyword
                    )

                    if position != -1:

                        role_end_positions.append(
                            position + len(keyword)
                        )

                if role_end_positions:

                    role_end = max(
                        role_end_positions
                    )

                    role_candidate = (
                        role_and_city[:role_end]
                        .strip()
                    )

                    if looks_like_role(
                        role_candidate
                    ):
                        return role_candidate

        if looks_like_role(text):
            return text

        return None

    if date_index is not None:

        date_line = cleaned_lines[date_index]

        company_part = DATE_PATTERN.sub(
            "",
            date_line
        )

        company_part = re.sub(
            r"\b(?:Present|Current|Till\s+date|Till\s+now|"
            r"To\s+date|Ongoing)\b",
            "",
            company_part,
            flags=re.IGNORECASE
        )

        company_part = re.sub(
            r"\bto\b",
            "",
            company_part,
            flags=re.IGNORECASE
        )

        company_part = re.sub(
            r"\s{2,}",
            " ",
            company_part
        ).strip(" ,-–—|")

        if company_part:
            company = company_part

        # If the date line was essentially bare (nothing left after
        # stripping the date), the company name is most likely on the
        # line directly above it instead (a common two-line layout:
        # "Company Name, US" / "09/2016 - 01/2021").
        if not company and date_index > 0:
            candidate = cleaned_lines[date_index - 1]
            if (
                not is_environment_line(candidate)
                and not looks_like_role(candidate)
            ):
                company = candidate

        for previous_line in reversed(
            cleaned_lines[:date_index]
        ):

            if is_environment_line(previous_line):
                continue

            role_candidate = extract_role_before_location(
                previous_line
            )

            if role_candidate:

                role = role_candidate
                break

    if date_index is not None:

        date_line = cleaned_lines[date_index]

        start_date, end_date = extract_dates(
            date_line
        )

        if start_date:

            company_part = DATE_PATTERN.sub(
                "",
                date_line
            )

            company_part = re.sub(
                r"\b(?:Present|Current|Till\s+date|Till\s+now|"
                r"To\s+date|Ongoing)\b",
                "",
                company_part,
                flags=re.IGNORECASE
            )

            company_part = re.sub(
                r"\bto\b",
                "",
                company_part,
                flags=re.IGNORECASE
            )

            company_part = re.sub(
                r"\s{2,}",
                " ",
                company_part
            ).strip(" ,-–—|")

            if company_part:
                company = company_part

    if role is None and date_index is not None:

        for previous_line in reversed(
            cleaned_lines[
                max(0, date_index - 4):date_index
            ]
        ):

            if is_environment_line(previous_line):
                continue

            role_candidate = (
                extract_role_before_location(
                    previous_line
                )
            )

            if role_candidate:

                role = role_candidate
                break

    # ---------------------------------------------------------
    # CASE 4
    #
    # Many resumes put the role AFTER the company+date line
    # instead of before it, e.g.:
    #
    #   Pay Pal (...), US   05/2021-Present
    #   Program Manager (CX Programs E2E Lead)
    #
    # If backward search found nothing, look forward a few lines.
    # ---------------------------------------------------------

    if role is None and date_index is not None:

        for next_line in cleaned_lines[
            date_index + 1: date_index + 4
        ]:

            if is_environment_line(next_line):
                continue

            role_candidate = extract_role_before_location(
                next_line
            )

            if role_candidate:

                role = role_candidate
                break

    if company:

        company = re.sub(
            r"\s+to\s*$",
            "",
            company,
            flags=re.IGNORECASE
        ).strip(" ,-–—|")

    if role:

        role = re.sub(
            r"\s{2,}",
            " ",
            role
        ).strip()

    return role, company

def looks_like_experience_header(
    line: ResumeLine
) -> bool:

    text = line.text.strip()

    if not text:
        return False

    if classify_heading(line) is not None:
        return False

    if is_environment_line(text):
        return False

    start_date, end_date = extract_dates(text)

    # A full date RANGE (two dates, or a date plus "Present"/"Current")
    # is a strong signal of a job-header line. A single bare date
    # mentioned in a descriptive bullet (e.g. "...grew revenue in 2019")
    # is NOT treated as a header trigger on its own, to avoid splitting
    # a job's bullet points into false "new jobs".
    if end_date is not None:
        return True

    lower_text = text.casefold()

    location_indicators = [
        ", usa",
        ", india",
        ", canada",
        ", uk",
        ", uae",
        ", texas",
        ", california",
        ", florida",
        ", new york",
        ", boston",
        ", chennai",
        ", bengaluru",
        ", bangalore",
        ", hyderabad",
        ", mumbai",
        ", delhi",
        ", pune",
    ]

    has_location = any(
        indicator in lower_text
        for indicator in location_indicators
    )

    role_indicators = [
        "analyst",
        "engineer",
        "developer",
        "manager",
        "consultant",
        "architect",
        "administrator",
        "specialist",
        "scientist",
        "designer",
        "lead",
        "director",
        "scrum master",
        "product owner",
    ]

    has_role = any(
        keyword in lower_text
        for keyword in role_indicators
    )

    if has_role and has_location:
        return True

    return False
def split_experience_entries(
    experience_lines: List[ResumeLine]
) -> List[ExperienceEntry]:

    entries = []
    current_lines = []

    i = 0

    while i < len(experience_lines):

        text = experience_lines[i].text.strip()

        if not text:
            i += 1
            continue

        if is_environment_line(text):
            current_lines.append(experience_lines[i])
            i += 1
            continue

        if looks_like_experience_header(
            experience_lines[i]
        ):

            # Some resumes put the date on its own line, with the
            # company name on the line immediately before it (e.g.
            # "MetLife ..., US" then "09/2016 - 01/2021" on the next
            # line). If that's what happened, the company-name line
            # was just appended to the PREVIOUS entry by mistake --
            # pull it back out and carry it into the new entry.
            pulled_back_line = None
            residual = DATE_PATTERN.sub("", text)
            residual = re.sub(
                r"[\s\-–—|]|(?:to)|(?:present)|(?:current)",
                "",
                residual,
                flags=re.IGNORECASE,
            )
            is_bare_date_line = len(residual) <= 2

            if (
                is_bare_date_line
                and current_lines
                and current_lines[-1] is experience_lines[i - 1]
            ):
                pulled_back_line = current_lines.pop()

            if current_lines:

                entries.append(
                    ExperienceEntry(
                        raw_text=[
                            line.text
                            for line in current_lines
                        ]
                    )
                )

                current_lines = []

            if pulled_back_line is not None:
                current_lines.append(pulled_back_line)

            current_lines.append(experience_lines[i])

            j = i + 1

            while j < len(experience_lines) and j <= i + 2:

                next_text = (
                    experience_lines[j].text.strip()
                )

                if not next_text:
                    j += 1
                    continue

                next_start, next_end = extract_dates(
                    next_text
                )

                if (
                    next_start
                    or looks_like_role(next_text)
                ):
                    current_lines.append(
                        experience_lines[j]
                    )
                    j += 1
                    continue

                break

            i = j
            continue

        current_lines.append(
            experience_lines[i]
        )

        i += 1

    if current_lines:

        entries.append(
            ExperienceEntry(
                raw_text=[
                    line.text
                    for line in current_lines
                ]
            )
        )

    return entries

SKILL_ALIASES: Dict[str, str] = {

    "ml": "machine learning",
    "machine-learning": "machine learning",

    "ai": "artificial intelligence",
    "artificial-intelligence": "artificial intelligence",

    "gen ai": "generative ai",
    "genai": "generative ai",

    "nlp": "natural language processing",

    "powerbi": "power bi",
    "power-bi": "power bi",

    "nodejs": "node.js",
    "node js": "node.js",

    "reactjs": "react",
    "react.js": "react",

    "google cloud platform": "gcp",

    "amazon web services": "aws",

    "microsoft azure": "azure",

    "sql server": "sql",

    "postgres": "postgresql",

    "c plus plus": "c++",

    "c sharp": "c#",
}


DEFAULT_SKILLS = [

    "python",
    "java",
    "javascript",
    "c++",
    "c#",
    ".net",

    "react",
    "node.js",

    "sql",
    "mysql",
    "oracle",
    "postgresql",
    "etl",
    "power bi",
    "tableau",
    "pandas",
    "numpy",

    "aws",
    "azure",
    "gcp",
    "google cloud",
    "docker",
    "kubernetes",
    "cloud migration",

    "machine learning",
    "deep learning",
    "artificial intelligence",
    "generative ai",
    "conversational ai",
    "llm",
    "large language model",
    "nlp",
    "natural language processing",
    "tensorflow",
    "pytorch",
    "chatgpt",
    "gemini",
    "dialogflow",
    "prompt engineering",

    "rpa",
    "robotics process automation",

    "rest api",
    "api",

    "git",
    "ci/cd",
    "devops",

    "jira",
    "confluence",
    "sharepoint",
    "salesforce",
    "sfdc",
    "clarity",
    "clarizen",
    "monday.com",
    "ms project",
    "microsoft project",

    "agile",
    "scrum",
    "safe",
    "pmi",
    "pmp",
    "csm",
    "kanban",
    "waterfall",

    "uat",
    "user acceptance testing",

    "solution architecture",
    "enterprise architecture",

]


def skill_pattern(skill: str) -> str:

    escaped = re.escape(
        skill.casefold()
    )

    return (
        rf"(?<![a-zA-Z0-9])"
        rf"{escaped}"
        rf"(?![a-zA-Z0-9])"
    )


def canonical_skill(skill: str) -> str:

    normalized = normalize(skill)

    return SKILL_ALIASES.get(
        normalized,
        normalized
    )


def detect_explicit_skills(
    text_lines: List[str],
    keywords: List[str] = DEFAULT_SKILLS,
) -> List[SkillEvidence]:

    detected: Dict[str, SkillEvidence] = {}

    for line in text_lines:

        lower_line = line.casefold()

        for skill in keywords:

            pattern = skill_pattern(skill)

            if re.search(
                pattern,
                lower_line
            ):

                canonical = canonical_skill(skill)

                evidence = SkillEvidence(
                    skill=canonical,
                    evidence=line,
                    confidence="high",
                )

                detected[canonical] = evidence

    return sorted(
        detected.values(),
        key=lambda x: x.skill
    )


def enrich_experience_entry(entry: ExperienceEntry) -> ExperienceEntry:
    header_lines = entry.raw_text[:8]

    date_text = ""

    for line in header_lines:
        if is_environment_line(line):
            continue

        start_date, end_date = extract_dates(line)

        if start_date:
            date_text = line
            break

    if date_text:
        entry.start_date, entry.end_date = extract_dates(
            date_text
        )

    role, company = extract_role_company(
        entry.raw_text
    )

    entry.role = role
    entry.company = company

    entry.skills = detect_explicit_skills(
        entry.raw_text
    )

    return entry

def print_experience_entry(
    number: int,
    entry: ExperienceEntry
) -> None:

    print("\n" + "=" * 60)

    print(
        f"EXPERIENCE ENTRY {number}"
    )

    print("=" * 60)

    if entry.role:

        print(
            f"Role: {entry.role}"
        )

    if entry.company:

        print(
            f"Company: {entry.company}"
        )

    if entry.start_date:

        if entry.end_date:

            print(
                f"Period: {entry.start_date} - "
                f"{entry.end_date}"
            )

        else:

            print(
                f"Start: {entry.start_date}"
            )

    print("\nOriginal experience evidence:")

    for line in entry.raw_text:

        print(
            f"  {line}"
        )

    print("\nExplicit skills found:")

    if entry.skills:

        for skill in entry.skills:

            print(
                f"  \u2713 {skill.skill}"
            )

            print(
                f"    Evidence: {skill.evidence}"
            )

    else:

        print(
            "  No explicit technical skills found."
        )


def run(file_path: Path) -> None:

    print("\nReading resume...")

    lines = read_document(
        file_path
    )

    print(
        f"Document lines extracted: {len(lines)}"
    )

    experience_lines = extract_experience_section(
        lines
    )

    if not experience_lines:

        print(
            "\nExperience section not found."
        )

        print(
            "\nDetected section headings:"
        )

        for line in lines:

            category = classify_heading(line)

            if category:

                print(
                    f"  [{category}] {line.text}"
                )

        return

    print("\n" + "=" * 60)

    print(
        "EXPERIENCE SECTION FOUND"
    )

    print("=" * 60)

    for line in experience_lines:

        print(
            line.text
        )

    entries = split_experience_entries(
        experience_lines
    )

    for entry in entries:

        enrich_experience_entry(
            entry
        )

    print(
        f"\nExperience entries detected: {len(entries)}"
    )

    for number, entry in enumerate(
        entries,
        start=1
    ):

        print_experience_entry(
            number,
            entry
        )

    print("\n" + "=" * 60)

    print(
        "EXTRACTION COMPLETED"
    )

    print("=" * 60)


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Generic DOCX resume experience "
            "and skill extractor."
        )
    )

    parser.add_argument(
        "file_path",
        nargs="?",
        help=(
            "Path to the resume DOCX file."
        ),
    )

    args = parser.parse_args()

    raw_path = (
        args.file_path
        or input(
            "Enter the resume file path: "
        )
    )

    file_path = Path(
        raw_path.strip().strip('"')
    )

    if not file_path.exists():

        print(
            f"\nError: File not found -> "
            f"{file_path}"
        )

        return

    if file_path.suffix.lower() != ".docx":

        print(
            f"\nError: Expected a .docx file, "
            f"got '{file_path.suffix}'"
        )

        return

    try:

        run(
            file_path
        )

    except Exception as error:

        print(
            "\nError:",
            error
        )


if __name__ == "__main__":

    main()