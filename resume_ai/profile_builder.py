"""Build a complete, upload-scoped profile with existing parsing helpers."""
import csv
import hashlib
import re
from functools import lru_cache
from pathlib import Path

from experience_skill_detector import (
    ResumeLine,
    canonical_skill,
    detect_explicit_skills,
    enrich_experience_entry,
    extract_experience_section,
    split_experience_entries,
)
from .resume_details import extract_candidate_details
from .skill_extraction import (
    combine_and_deduplicate,
    extract_structured_technical_skills,
    extract_technical_skills_section,
    flatten_structured_skills,
)
from .resume_parser import _extract_resume_sections, _build_ai_profile, _calculate_total_experience, _unique_roles


@lru_cache(maxsize=1)
def _catalog():
    path = Path(__file__).resolve().parents[1] / 'skill_final_master.csv'
    if not path.exists():
        return ()
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return tuple(row['skill_name'] for row in csv.DictReader(handle) if 2 <= len(row.get('skill_name', '')) <= 80 and row.get('skill_category') not in {'Other', 'Domain'})


def build_profile_from_text(text):
    lines = [ResumeLine(text=line.strip(), source_type='extracted_text', source_index=i)
             for i, line in enumerate(text.splitlines()) if line.strip()]
    entries = split_experience_entries(extract_experience_section(lines))
    for entry in entries:
        enrich_experience_entry(entry)
    experience_skills = [e.skill for entry in entries for e in entry.skills]
    structured = extract_structured_technical_skills(extract_technical_skills_section(text))
    technical = flatten_structured_skills(structured)
    evidence = detect_explicit_skills([line.text for line in lines], keywords=list(_catalog()))
    # A negated mention is not positive evidence of a skill.
    evidence = [e for e in evidence if not re.search(r'\b(no experience (?:with|in)|never used|not familiar with)\s+' + re.escape(e.skill), e.evidence, re.I)]
    unique = combine_and_deduplicate(experience_skills, technical)
    unique = combine_and_deduplicate(unique, [e.skill for e in evidence])
    name, email, phone = extract_candidate_details(text)
    catalog = {canonical_skill(s).casefold() for s in _catalog()}
    mapped = [s for s in unique if canonical_skill(s).casefold() in catalog]
    profile = {'candidate_name': name or 'Name not identified', 'email': email, 'phone': phone,
               'experience_entries': entries, 'experience_skills': experience_skills,
               'technical_skills': technical, 'structured_technical_skills': structured,
               'unique_skills': unique, 'mapped_skills': mapped,
               'unmapped_skills': [s for s in unique if s not in mapped],
               'resume_text': text, 'content_hash': hashlib.sha256(text.encode()).hexdigest(),
               'experience_years': _calculate_total_experience(entries), 'experience_roles': _unique_roles(entries),
               'skill_evidence': [{'skill': e.skill, 'text': e.evidence, 'confidence': e.confidence} for e in evidence]}
    sections = _extract_resume_sections(lines)
    profile['sections'] = sections
    profile['ai_profile'] = _build_ai_profile(profile, sections)
    # Keep all explicit skills and full evidence for Python assessment. Only the
    # model's own prompt compaction may shorten what is sent to Ollama.
    profile['ai_profile']['skills'] = unique
    profile['warnings'] = []
    if len(text) > 40_000:
        profile['warnings'].append('This is a long resume. All extracted text is retained, but role evidence assessment uses the engine’s configured text window.')
    return profile
