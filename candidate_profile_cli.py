"""
Candidate Profile Registration CLI
------------------------------------

Legacy workflow: parses a resume, registers it in MySQL, and persists mapped skills.

Combines:

1. Skills detected from the Experience section of the DOCX resume.
2. Technical skills extracted directly from the CURRENT DOCX resume.
3. Automatically checks whether the resume is already registered in MySQL.
4. Automatically creates a new candidate and resume record when needed.
5. Maps candidate skills to the existing canonical skills table.
6. Saves mapped skills into candidate_skills.

The technical-skills parser understands structured tables such as:

Computer Languages | Subject knowledge | Database concepts | Operating System
Java,python        | Math, Science     | Basic SQL, MS word, MS excel | Windows 10

IMPORTANT:
- experience_skill_detector.py is NOT modified.
- The CURRENT DOCX is always the source for technical skills.
- No manual resume_id is required.
- Existing resumes are detected automatically.
- New resumes are automatically registered.
- Existing candidate_skills data is NOT deleted.
- Existing proficiency and years_experience values are NOT overwritten.
"""

import argparse
import getpass
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path

from numpy import rint
from job_matching_engine import run_match
from skill_gap_analyzer import run_skill_gap_analysis
from market_skill_demand import run_market_skill_demand
from career_priority_analyzer import run_career_priority_analysis
from typing import Dict, List, Optional, Tuple

import mysql.connector
from mysql.connector import Error as MySQLError

from experience_skill_detector import (
    ResumeLine,
    classify_heading,
    read_document,
    extract_experience_section,
    split_experience_entries,
    enrich_experience_entry,
)

from resume_ai.resume_details import extract_candidate_details, parse_experience_date
from resume_ai.skill_extraction import (
    CELL_DELIMITER,
    SKILL_CATEGORY_LABELS,
    _classify_heading_safe,
    add_skill,
    clean_skill_value,
    combine_and_deduplicate,
    extract_structured_technical_skills,
    extract_technical_skills_section,
    flatten_structured_skills,
    is_category_row,
    is_embedded_skill_header,
    is_separator_row,
    is_skill_category,
    split_cells,
    split_embedded_skill_header,
    split_skill_items
)


# ============================================================
# Technical skill categories
# ============================================================





# ============================================================
# Small helpers
# ============================================================

def ask(prompt: str) -> str:
    """
    input() that does not crash when stdin is closed.
    """

    try:
        return input(prompt).strip()

    except EOFError:
        return ""




import re



















# ============================================================
# Technical-skills section extraction
# ============================================================





# ============================================================
# Structured technical-skill extraction
# ============================================================





# ============================================================
# Database connection
# ============================================================

def get_db_connection():

    host = os.environ.get(
        "DB_HOST",
        "localhost"
    )

    port = int(
        os.environ.get(
            "DB_PORT",
            "3306"
        )
    )

    user = os.environ.get(
        "DB_USER",
        "root"
    )

    database = os.environ.get(
        "DB_NAME",
        "ai_career"
    )

    password = os.environ.get("DB_PASSWORD")

    if not password:

        password = getpass.getpass(
            f"MySQL password for "
            f"{user}@{host}: "
        )

    # SECURITY: prefer an encrypted connection by default.
    # DB_SSL_DISABLED=1 opts out explicitly (e.g. a trusted
    # local-only dev database) -- it is never the default.
    ssl_disabled = (
        os.environ.get(
            "DB_SSL_DISABLED",
            "0"
        ).strip().lower()
        in ("1", "true", "yes")
    )

    return mysql.connector.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        ssl_disabled=ssl_disabled,
        autocommit=False
    )


# ============================================================
# Candidate information extraction
# ============================================================



# ============================================================
# Resume registration
# ============================================================

def _resolve_ambiguous_match(
    rows: List[tuple],
    reason: str
) -> Tuple[Optional[int], Optional[int]]:
    """
    More than one existing resume row matched by `reason`.

    Rather than silently picking one, or silently falling through
    to registering a duplicate, show the matches and ask which
    resume_id to use.

    Returns (resume_id, candidate_id), or (None, None) if the
    caller should proceed to register a new resume instead.
    """

    print(
        f"\n{len(rows)} existing resumes matched by {reason}:"
    )

    for row in rows:

        print(
            f"  resume_id={row[0]} candidate_id={row[1]}"
        )

    # No manual resume_id is requested. If duplicate rows exist for the
    # same deterministic match condition, reuse the first stable match
    # instead of asking the user for an internal ID.
    if rows:
        chosen = rows[0]

        print(
            "\nMultiple existing resumes matched; "
            "reusing the first deterministic match "
            f"(resume_id={chosen[0]})."
        )

        return int(chosen[0]), int(chosen[1])

    return None, None


def register_or_get_resume(
    cursor,
    connection,
    file_path: Path,
    resume_text: str,
    auto_confirm: bool = False
) -> Tuple[
    int,
    int,
    str
]:
    """
    Find an existing resume or automatically
    register a new resume.

    Returns:

        candidate_id
        resume_id
        status

    status:

        "existing"
        "new"
    """

    # Resolve to an absolute path so the same physical file is
    # recognised consistently regardless of the working directory
    # or relative-path spelling used to invoke the script.
    resolved_path = str(file_path.resolve())

    file_name = file_path.name

    # ========================================================
    # STEP 1
    # Check exact (resolved) file path
    # ========================================================

    cursor.execute(
        """
        SELECT
            resume_id,
            candidate_id,
            file_name,
            file_path,
            extracted_text
        FROM resumes
        WHERE file_path = %s
        """,
        (resolved_path,)
    )

    path_rows = [row for row in cursor.fetchall()
                 if row[4] and row[4].strip() == resume_text.strip()]

    if len(path_rows) == 1:

        resume_id = path_rows[0][0]
        candidate_id = path_rows[0][1]

        print(
            "\nExisting resume found "
            "by exact file path."
        )

        print(
            f"Resume ID     : {resume_id}"
        )

        print(
            f"Candidate ID  : {candidate_id}"
        )

        return (
            int(candidate_id),
            int(resume_id),
            "existing"
        )

    if len(path_rows) > 1:

        resume_id, candidate_id = _resolve_ambiguous_match(
            path_rows,
            reason=f"file path '{resolved_path}'"
        )

        if resume_id is not None:

            return (
                int(candidate_id),
                int(resume_id),
                "existing"
            )

    # ========================================================
    # STEP 2
    # Check same filename + same resume content
    # ========================================================

    cursor.execute(
        """
        SELECT
            resume_id,
            candidate_id,
            file_name,
            file_path,
            extracted_text
        FROM resumes
        WHERE file_name = %s
        """,
        (file_name,)
    )

    filename_rows = cursor.fetchall()

    current_text = resume_text.strip()

    content_matches = [
        row
        for row in filename_rows
        if row[4] and current_text == row[4].strip()
    ]

    if len(content_matches) == 1:

        resume_id = content_matches[0][0]
        candidate_id = content_matches[0][1]

        print(
            "\nExisting resume found "
            "by matching filename "
            "and resume content."
        )

        print(
            f"Resume ID     : {resume_id}"
        )

        print(
            f"Candidate ID  : {candidate_id}"
        )

        return (
            int(candidate_id),
            int(resume_id),
            "existing"
        )

    if len(content_matches) > 1:

        resume_id, candidate_id = _resolve_ambiguous_match(
            content_matches,
            reason=f"filename '{file_name}' with matching content"
        )

        if resume_id is not None:

            return (
                int(candidate_id),
                int(resume_id),
                "existing"
            )

    # ========================================================
    # STEP 3
    # New resume
    # ========================================================

    print(
        "\nThis resume is not registered "
        "in the database."
    )

    print(
        "Registering new resume automatically..."
    )

    # ========================================================
    # Extract candidate details
    # ========================================================

    (
        candidate_name,
        email,
        phone
    ) = extract_candidate_details(
        resume_text
    )

    # Defensive length caps -- avoids a late, opaque "data too
    # long" MySQL error after we've already told the user this
    # resume is being registered.
    candidate_name = (
        candidate_name or "Unknown Candidate"
    )[:255]

    if email:
        email = email[:255]

    if phone:
        phone = phone[:50]

    print(
        f"\nDetected candidate name : "
        f"{candidate_name}"
    )

    if email:

        print(
            f"Detected email          : "
            f"{email}"
        )

    else:

        print(
            "Detected email          : "
            "Not found"
        )

    if phone:

        print(
            f"Detected phone          : "
            f"{phone}"
        )

    else:

        print(
            "Detected phone          : "
            "Not found"
        )

    # ========================================================
    # STEP 4
    # Reuse existing candidate by email
    # ========================================================
    #
    # SECURITY / DATA INTEGRITY: matching purely on a
    # regex-extracted email is not proof of identity. Attaching a
    # new resume (and its skills) to an existing candidate record
    # merges data across what might be two different people, so
    # this requires explicit confirmation unless the caller has
    # opted into unattended automation (auto_confirm=True, e.g.
    # a batch pipeline that accepts that risk).
    # ========================================================

    candidate_id = None

    if email:

        cursor.execute(
            """
            SELECT
                candidate_id
            FROM candidates
            WHERE LOWER(email) = LOWER(%s)
            LIMIT 1
            """,
            (email,)
        )

        candidate_row = (
            cursor.fetchone()
        )

        if candidate_row:

            found_candidate_id = int(
                candidate_row[0]
            )

            print(
                "\nExisting candidate found "
                "using email."
            )

            print(
                f"Candidate ID  : "
                f"{found_candidate_id}"
            )

            if auto_confirm:

                candidate_id = found_candidate_id

            else:

                answer = ask(
                    f"Attach this resume and its skills to "
                    f"existing candidate_id "
                    f"{found_candidate_id}? (y/n): "
                ).casefold()

                if answer == "y":

                    candidate_id = found_candidate_id

                else:

                    print(
                        "Not attaching to that candidate -- "
                        "registering a new candidate instead."
                    )

    # ========================================================
    # STEP 5
    # Create candidate if necessary (race-safe)
    # ========================================================

    if candidate_id is None:

        try:

            cursor.execute(
                """
                INSERT INTO candidates
                (
                    candidate_name,
                    email,
                    phone
                )
                VALUES
                (
                    %s,
                    %s,
                    %s
                )
                """,
                (
                    candidate_name,
                    email,
                    phone
                )
            )

            candidate_id = int(
                cursor.lastrowid
            )

            print(
                "\nNew candidate registered."
            )

            print(
                f"New Candidate ID : "
                f"{candidate_id}"
            )

        except MySQLError as e:

            # Race: another process registered a candidate with
            # this same email between our SELECT and this INSERT.
            # Only fires if candidates.email is actually a UNIQUE
            # column -- harmless no-op otherwise.
            if (
                getattr(e, "errno", None) == 1062
                and email
            ):

                cursor.execute(
                    """
                    SELECT
                        candidate_id
                    FROM candidates
                    WHERE LOWER(email) = LOWER(%s)
                    LIMIT 1
                    """,
                    (email,)
                )

                row = cursor.fetchone()

                if row:

                    candidate_id = int(row[0])

                    print(
                        "\nAnother process just registered a "
                        "candidate with this email -- "
                        "reusing it."
                    )

                else:

                    raise

            else:

                raise

    # ========================================================
    # STEP 6
    # Register resume (race-safe on resolved path, if unique)
    # ========================================================

    try:

        cursor.execute(
            """
            INSERT INTO resumes
            (
                candidate_id,
                file_name,
                file_path,
                extracted_text
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s
            )
            """,
            (
                candidate_id,
                file_name,
                resolved_path,
                resume_text
            )
        )

        resume_id = int(
            cursor.lastrowid
        )

    except MySQLError as e:

        # Race: another process registered this exact resume path
        # between our STEP 1 check and this INSERT. Only fires if
        # resumes.file_path is a UNIQUE column.
        if getattr(e, "errno", None) == 1062:

            cursor.execute(
                """
                SELECT
                    resume_id,
                    candidate_id
                FROM resumes
                WHERE file_path = %s
                """,
                (resolved_path,)
            )

            row = cursor.fetchone()

            if row:

                resume_id = int(row[0])
                candidate_id = int(row[1])

                print(
                    "\nAnother process just registered this "
                    "exact resume -- reusing it."
                )

                connection.commit()

                return (
                    candidate_id,
                    resume_id,
                    "existing"
                )

            else:

                raise

        else:

            raise

    connection.commit()

    print(
        "\nNew resume registered successfully."
    )

    print(
        f"Resume ID     : {resume_id}"
    )

    print(
        f"Candidate ID  : {candidate_id}"
    )

    return (
        candidate_id,
        resume_id,
        "new"
    )


# ============================================================
# Candidate-side skill normalization
# ============================================================

CANDIDATE_SKILL_ALIASES = {

    # SQL
    "basic sql": "sql",
    "sql basics": "sql",
    "sql basic": "sql",
    "ms sql": "sql",
    "microsoft sql": "sql",

    # Python
    "python": "python",

    # Java
    "java": "java",

    # Microsoft Word
    "ms word": "word",
    "microsoft word": "word",

    # Microsoft Excel
    "ms excel": "excel",
    "microsoft excel": "excel",
}


def normalize_candidate_skill(
    skill: str
) -> str:
    """
    Normalize one resume-side skill.
    """

    skill = clean_skill_value(
        skill
    )

    skill = re.sub(
        r"\s+",
        " ",
        skill
    ).strip().casefold()

    return skill


def get_canonical_skill_id(
    cursor,
    resume_skill: str
) -> Optional[
    Tuple[int, str]
]:
    """
    Find an existing canonical skill.

    Does NOT create new skills.
    """

    normalized = (
        normalize_candidate_skill(
            resume_skill
        )
    )

    if not normalized:
        return None

    canonical_name = (
        CANDIDATE_SKILL_ALIASES.get(
            normalized,
            normalized
        )
    )

    cursor.execute(
        """
        SELECT
            skill_id,
            skill_name
        FROM skills
        WHERE LOWER(skill_name) = %s
        LIMIT 1
        """,
        (canonical_name,)
    )

    row = cursor.fetchone()

    if row is None:
        return None

    return (
        int(row[0]),
        row[1]
    )


def map_candidate_skills(
    cursor,
    candidate_skills: List[str]
) -> Tuple[
    List[Tuple[int, str, str]],
    List[str]
]:
    """
    Map resume skills to canonical skills.

    Returns:

        mapped_skills:
        [
            (
                skill_id,
                canonical_name,
                original_skill
            )
        ]

        unmapped_skills:
        [
            original_skill
        ]
    """

    mapped_skills: List[
        Tuple[int, str, str]
    ] = []

    unmapped_skills: List[
        str
    ] = []

    seen_skill_ids = set()

    for resume_skill in candidate_skills:

        result = (
            get_canonical_skill_id(
                cursor,
                resume_skill
            )
        )

        if result is None:

            unmapped_skills.append(
                resume_skill
            )

            continue

        (
            skill_id,
            canonical_name
        ) = result

        if skill_id in seen_skill_ids:
            continue

        seen_skill_ids.add(
            skill_id
        )

        mapped_skills.append(
            (
                skill_id,
                canonical_name,
                resume_skill
            )
        )

    return (
        mapped_skills,
        unmapped_skills
    )


# ============================================================
# Save candidate skills
# ============================================================

def save_candidate_skills(
    cursor,
    connection,
    candidate_id: int,
    mapped_skills: List[
        Tuple[int, str, str]
    ]
) -> None:
    """
    Save mapped candidate skills.

    Does NOT:
    - delete existing skills
    - overwrite proficiency
    - overwrite years_experience
    - create duplicate relationships
    """

    if not mapped_skills:

        print(
            "\nNo mapped skills to save."
        )

        return

    cursor.execute(
        """
        SELECT
            skill_id
        FROM candidate_skills
        WHERE candidate_id = %s
        """,
        (candidate_id,)
    )

    existing_skill_ids = {
        row[0]
        for row in cursor.fetchall()
    }

    insert_query = """
        INSERT INTO candidate_skills
        (
            candidate_id,
            skill_id,
            proficiency,
            years_experience
        )
        VALUES
        (
            %s,
            %s,
            %s,
            %s
        )
    """

    inserted_count = 0
    skipped_count = 0

    for (
        skill_id,
        canonical_name,
        original_skill
    ) in mapped_skills:

        if skill_id in existing_skill_ids:

            skipped_count += 1
            continue

        cursor.execute(
            insert_query,
            (
                candidate_id,
                skill_id,
                None,
                None
            )
        )

        existing_skill_ids.add(
            skill_id
        )

        inserted_count += 1

    connection.commit()

    print(
        f"\nCandidate skills inserted : "
        f"{inserted_count}"
    )

    print(
        f"Candidate skills skipped  : "
        f"{skipped_count} "
        f"(already present)"
    )
# ============================================================
# Save candidate experience
# ============================================================



def calculate_years_experience(
    start_date_value,
    end_date_value
):
    """
    Calculate experience duration in years.

    If the job is ongoing, today's date is used.
    """

    start_date = parse_experience_date(
        start_date_value
    )

    if start_date is None:
        return None

    end_date = parse_experience_date(
        end_date_value
    )

    if end_date is None:
        end_date = date.today()

    if end_date < start_date:
        return None

    days = (
        end_date - start_date
    ).days

    years = days / 365.25

    return round(
        years,
        1
    )


def save_candidate_experience(
    cursor,
    connection,
    candidate_id: int,
    resume_id: int,
    experience_entries
) -> None:
    """
    Save experience entries extracted from the CURRENT resume.

    Existing identical records are not inserted again.
    """

    inserted_count = 0
    skipped_count = 0

    for entry in experience_entries:

        company_name = (
            entry.company
            if entry.company
            else None
        )

        job_title = (
            entry.role
            if entry.role
            else None
        )

        start_date = parse_experience_date(
            entry.start_date
        )

        end_date = parse_experience_date(
            entry.end_date
        )

        years_experience = (
            calculate_years_experience(
                entry.start_date,
                entry.end_date
            )
        )

        cursor.execute(
            """
            SELECT experience_id
            FROM candidate_experience
            WHERE candidate_id = %s
              AND resume_id = %s
              AND company_name <=> %s
              AND job_title <=> %s
              AND start_date <=> %s
              AND end_date <=> %s
            LIMIT 1
            """,
            (
                candidate_id,
                resume_id,
                company_name,
                job_title,
                start_date,
                end_date
            )
        )

        existing = cursor.fetchone()

        if existing:
            skipped_count += 1
            continue

        cursor.execute(
            """
            INSERT INTO candidate_experience
            (
                candidate_id,
                resume_id,
                company_name,
                job_title,
                start_date,
                end_date,
                years_experience
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s,
                %s,
                %s,
                %s
            )
            """,
            (
                candidate_id,
                resume_id,
                company_name,
                job_title,
                start_date,
                end_date,
                years_experience
            )
        )

        inserted_count += 1

    connection.commit()

    print(
        f"\nCandidate experience inserted : "
        f"{inserted_count}"
    )

    print(
        f"Candidate experience skipped  : "
        f"{skipped_count} "
        f"(already present)"
    )



# ============================================================
# Combine / display
# ============================================================



def print_section(
    title: str,
    items: List[str],
    empty_message: str
) -> None:

    print(
        "\n" + "=" * 60
    )

    print(title)

    print(
        "=" * 60
    )

    if items:

        for item in items:
            print(item)

    else:

        print(empty_message)


def display_structured_technical_skills(
    structured: Dict[str, List[str]]
) -> None:

    print(
        "\n" + "=" * 60
    )

    print(
        "STRUCTURED TECHNICAL SKILLS"
    )

    print(
        "=" * 60
    )

    if not structured:

        print(
            "No technical skills found."
        )

        return

    for category, skills in (
        structured.items()
    ):

        print(
            f"\n[{category}]"
        )

        for skill in skills:

            print(
                f"  - {skill}"
            )


def display_mapped_candidate_skills(
    mapped_skills: List[
        Tuple[int, str, str]
    ],
    unmapped_skills: List[str]
) -> None:

    print(
        "\n" + "=" * 60
    )

    print(
        "CANONICAL CANDIDATE SKILL MAPPING"
    )

    print(
        "=" * 60
    )

    if mapped_skills:

        print(
            "\nMapped skills:"
        )

        for (
            skill_id,
            canonical_name,
            original_skill
        ) in mapped_skills:

            print(
                f"  {original_skill}"
                f" -> {canonical_name}"
                f" -> skill_id {skill_id}"
            )

    else:

        print(
            "\nNo candidate skills were mapped."
        )

    print(
        "\nUnmapped skills:"
    )

    if unmapped_skills:

        for skill in unmapped_skills:

            print(
                f"  - {skill}"
            )

    else:

        print(
            "  None"
        )


# ============================================================
# Main pipeline
# ============================================================

def run(file_path: Path, auto_confirm: bool = False) -> None:

    # --------------------------------------------------------
    # 1. Read CURRENT DOCX
    # --------------------------------------------------------

    print(
        "\nReading resume..."
    )

    lines = read_document(
        file_path
    )

    # --------------------------------------------------------
    # Build complete text from CURRENT DOCX
    # --------------------------------------------------------

    resume_text = "\n".join(
        line.text
        for line in lines
        if line.text
        and line.text.strip()
    )

    # --------------------------------------------------------
    # 2. Experience skills from CURRENT DOCX
    # --------------------------------------------------------

    experience_lines = (
        extract_experience_section(
            lines
        )
    )

    entries = (
        split_experience_entries(
            experience_lines
        )
    )

    for entry in entries:

        enrich_experience_entry(
            entry
        )

    experience_skills = [
        evidence.skill
        for entry in entries
        for evidence in entry.skills
    ]

    # --------------------------------------------------------
    # 3. Database variables
    # --------------------------------------------------------

    connection = None

    cursor = None

    candidate_id: Optional[int] = None

    resume_id: Optional[int] = None

    resume_status = None

    structured_technical_skills: Dict[
        str,
        List[str]
    ] = {}

    technical_skills: List[str] = []

    mapped_candidate_skills: List[
        Tuple[int, str, str]
    ] = []

    unmapped_candidate_skills: List[
        str
    ] = []

    # --------------------------------------------------------
    # 4. Connect to MySQL
    # --------------------------------------------------------

    try:

        print(
            "\nConnecting to MySQL..."
        )

        connection = (
            get_db_connection()
        )

        cursor = connection.cursor(
            buffered=True
        )

        print(
            "Connected to MySQL successfully!"
        )

        # ----------------------------------------------------
        # 5. Existing resume OR new registration
        # ----------------------------------------------------

        (
            candidate_id,
            resume_id,
            resume_status
        ) = register_or_get_resume(
            cursor,
            connection,
            file_path,
            resume_text,
            auto_confirm
        )

        # ----------------------------------------------------
        # Resume database status
        # ----------------------------------------------------

        print(
            "\n" + "=" * 60
        )

        print(
            "RESUME DATABASE STATUS"
        )

        print(
            "=" * 60
        )

        if resume_status == "existing":

            print(
                "Resume status : Already registered"
            )

        else:

            print(
                "Resume status : Newly registered"
            )

        print(
            f"Candidate ID  : {candidate_id}"
        )

        print(
            f"Resume ID     : {resume_id}"
        )

        # ----------------------------------------------------
        # 6. Technical skills FROM CURRENT DOCX
        # ----------------------------------------------------

        technical_section = (
            extract_technical_skills_section(
                resume_text
            )
        )

        structured_technical_skills = (
            extract_structured_technical_skills(
                technical_section
            )
        )

        technical_skills = (
            flatten_structured_skills(
                structured_technical_skills
            )
        )

        # ----------------------------------------------------
        # 7. Combine skills
        # ----------------------------------------------------

        unique_skills_for_mapping = (
            combine_and_deduplicate(
                experience_skills,
                technical_skills
            )
        )

        # ----------------------------------------------------
        # 8. Map to canonical skills
        # ----------------------------------------------------

        (
            mapped_candidate_skills,
            unmapped_candidate_skills
        ) = map_candidate_skills(
            cursor,
            unique_skills_for_mapping
        )

        # ----------------------------------------------------
        # 9. Save candidate skills
        # ----------------------------------------------------

        save_candidate_skills(
            cursor,
            connection,
            candidate_id,
            mapped_candidate_skills
        )
        save_candidate_experience(
            cursor,
            connection,
            candidate_id,
            resume_id,
            entries
        )
        # ----------------------------------------------------
        # 10. Automatically run job matching
            # ----------------------------------------------------

        print("\n" + "=" * 60)
        print("AUTOMATIC JOB MATCHING")
        print("=" * 60)

        results = run_match(
            candidate_id=int(candidate_id),
            limit=20,
            min_score=0
        )

        print("\n" + "=" * 60)
        print("AUTOMATIC SKILL GAP ANALYSIS")
        print("=" * 60)

        skill_gap_report = run_skill_gap_analysis(
            results,
            top_n=20,
            limit=10,
        )
        print("=" * 60)
        print("AUTOMATIC MARKET SKILL DEMAND ANALYSIS")
        print("=" * 60)

        market_skill_report = run_market_skill_demand(
            candidate_id=int(candidate_id),
            limit=None,
            min_frequency=1,
            display_limit=20,
        )
        print("=" * 60)
        print("AUTOMATIC CAREER / LEARNING PRIORITY ANALYSIS")
        print("=" * 60)

        career_priority_report = run_career_priority_analysis(
            market_report=market_skill_report,
            skill_gap_report=skill_gap_report,
            limit=10,
            strengths_limit=10,
        )

    except MySQLError as e:

        print(
            f"\nDatabase error: {e}"
        )

        if connection is not None:

            try:
                connection.rollback()

            except Exception:
                pass

    except Exception as e:

        print(
            f"\nUnexpected error: {e}"
        )

        if connection is not None:

            try:
                connection.rollback()

            except Exception:
                pass

    finally:

        if cursor is not None:

            cursor.close()

        if (
            connection is not None
            and connection.is_connected()
        ):

            connection.close()

            print(
                "\nMySQL connection closed."
            )

    # --------------------------------------------------------
    # 10. Final combined profile
    # --------------------------------------------------------

    unique_skills = (
        combine_and_deduplicate(
            experience_skills,
            technical_skills
        )
    )

    # --------------------------------------------------------
    # 11. Experience skills
    # --------------------------------------------------------

    print_section(
        "SKILLS FOUND FROM EXPERIENCE",
        experience_skills,
        "No experience skills found.",
    )

    # --------------------------------------------------------
    # 12. Structured technical skills
    # --------------------------------------------------------

    display_structured_technical_skills(
        structured_technical_skills
    )

    # --------------------------------------------------------
    # 13. Technical skills
    # --------------------------------------------------------

    print_section(
        "TECHNICAL SKILLS FROM RESUME",
        technical_skills,
        "No technical skills found.",
    )

    # --------------------------------------------------------
    # 14. Final candidate profile
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "FINAL CANDIDATE SKILL PROFILE"
    )

    print(
        "=" * 60
    )

    if unique_skills:

        for number, skill in enumerate(
            unique_skills,
            start=1
        ):

            print(
                f"{number}. {skill}"
            )

    else:

        print(
            "No skills found."
        )

    # --------------------------------------------------------
    # 15. Canonical mapping
    # --------------------------------------------------------

    display_mapped_candidate_skills(
        mapped_candidate_skills,
        unmapped_candidate_skills
    )

    # --------------------------------------------------------
    # 16. Summary
    # --------------------------------------------------------

    distinct_experience = len(
        {
            s.casefold()
            for s in experience_skills
        }
    )

    print(
        "\n" + "=" * 60
    )

    print(
        "SKILL SUMMARY"
    )

    print(
        "=" * 60
    )

    print(
        f"Experience skill mentions : "
        f"{len(experience_skills)}"
    )

    print(
        f"Experience distinct skills: "
        f"{distinct_experience}"
    )

    print(
        f"Technical skills          : "
        f"{len(technical_skills)}"
    )

    print(
        f"Unique skills (combined)  : "
        f"{len(unique_skills)}"
    )

    print(
        f"Mapped canonical skills   : "
        f"{len(mapped_candidate_skills)}"
    )

    print(
        f"Unmapped skills           : "
        f"{len(unmapped_candidate_skills)}"
    )


# ============================================================
# Command-line entry point
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Build a combined candidate "
            "skill profile from a resume."
        )
    )

    parser.add_argument(
        "file_path",
        nargs="?",
        help="Path to the resume .docx file."
    )

    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help=(
            "Skip the confirmation prompt when a resume's "
            "detected email matches an existing candidate, and "
            "attach it automatically. Intended for unattended / "
            "batch runs; interactive use should leave this off "
            "so identity merges are confirmed by a person."
        )
    )

    args = parser.parse_args()

    raw_path = (
        args.file_path
        or ask(
            "Enter the resume DOCX file path: "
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

        sys.exit(1)

    if (
        file_path.suffix.casefold()
        != ".docx"
    ):

        print(
            "\nError: Please provide "
            "a .docx resume file."
        )

        sys.exit(1)

    run(file_path, auto_confirm=args.yes)


if __name__ == "__main__":
    main()