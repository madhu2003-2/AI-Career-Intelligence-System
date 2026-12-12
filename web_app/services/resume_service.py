"""Web wrapper around the existing resume skill-profile pipeline.

This module deliberately reuses the tested functions in
`resume_ai.skill_extraction` and `resume_ai.resume_details` instead of reimplementing them.
The existing CLI pipeline remains unchanged.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from typing import Any


# Make the project root importable when Streamlit runs from web_app/.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from experience_skill_detector import (  # noqa: E402
    enrich_experience_entry,
    extract_experience_section,
    read_document,
    split_experience_entries,
)
from resume_ai.resume_details import extract_candidate_details  # noqa: E402
from resume_ai.skill_extraction import (  # noqa: E402
    combine_and_deduplicate,
    extract_structured_technical_skills,
    extract_technical_skills_section,
    flatten_structured_skills,
)


def build_candidate_profile(file_path: str | Path) -> dict[str, Any]:
    """Process one uploaded DOCX and return structured profile information.

    The function:
      1. Reads the current DOCX.
      2. Reuses experience-skill detection.
      3. Reuses technical-skill extraction.
      4. Automatically finds/registers candidate + resume.
      5. Reuses canonical skill mapping.
      6. Reuses candidate skill/experience persistence.

    No candidate_id or resume_id is requested from the user.
    """

    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")
    if path.suffix.casefold() != ".docx":
        raise ValueError("Only .docx resumes are supported.")

    lines = read_document(path)
    resume_text = "\n".join(
        line.text
        for line in lines
        if line.text and line.text.strip()
    )

    experience_lines = extract_experience_section(lines)
    entries = split_experience_entries(experience_lines)
    for entry in entries:
        enrich_experience_entry(entry)

    experience_skills = [
        evidence.skill
        for entry in entries
        for evidence in entry.skills
    ]

    technical_section = extract_technical_skills_section(resume_text)
    structured_technical = extract_structured_technical_skills(
        technical_section
    )
    technical_skills = flatten_structured_skills(structured_technical)

    unique_skills = combine_and_deduplicate(
        experience_skills,
        technical_skills,
    )

    # This is the old MySQL registration workflow. Load its database/CLI stack only when used.
    from candidate_profile_cli import (
        get_db_connection,
        map_candidate_skills,
        register_or_get_resume,
        save_candidate_experience,
        save_candidate_skills,
    )

    connection = None
    cursor = None
    logs = StringIO()

    try:
        connection = get_db_connection()
        cursor = connection.cursor(buffered=True)

        with redirect_stdout(logs):
            candidate_id, resume_id, resume_status = register_or_get_resume(
                cursor,
                connection,
                path,
                resume_text,
                auto_confirm=True,
            )

            mapped_skills, unmapped_skills = map_candidate_skills(
                cursor,
                unique_skills,
            )

            save_candidate_skills(
                cursor,
                connection,
                int(candidate_id),
                mapped_skills,
            )

            save_candidate_experience(
                cursor,
                connection,
                int(candidate_id),
                int(resume_id),
                entries,
            )

            candidate_name, email, phone = extract_candidate_details(
                resume_text
            )

        return {
            "candidate_id": int(candidate_id),
            "resume_id": int(resume_id),
            "resume_status": resume_status,
            "candidate_name": candidate_name,
            "email": email,
            "phone": phone,
            "experience_entries": entries,
            "experience_skills": experience_skills,
            "technical_skills": technical_skills,
            "structured_technical_skills": structured_technical,
            "unique_skills": unique_skills,
            "mapped_skills": mapped_skills,
            "unmapped_skills": unmapped_skills,
            "resume_path": str(path),
            "logs": logs.getvalue(),
        }

    except Exception:
        if connection is not None:
            try:
                connection.rollback()
            except Exception:
                pass
        raise

    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


def build_profile_from_text(text):
    """Analyze only the current input; no candidate history or database writes."""
    from resume_ai.profile_builder import build_profile_from_text as build
    return build(text)
