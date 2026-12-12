"""Adapt Ollama role evidence to the web report without inferring roles from job titles."""
from resume_ai.roadmap_generator import build_roadmap
from skill_gap_analyzer import analyze_skill_gaps


def skill_names(values):
    output = []
    for value in values or []:
        name = value if isinstance(value, str) else value.get('skill', value.get('skill_name', '')) if isinstance(value, dict) else value[1] if len(value) > 1 else ''
        if name and name.casefold() not in {s.casefold() for s in output}:
            output.append(name)
    return output


def build_insights(profile, ranking, role_result=None):
    roles = []
    for role in (role_result or {}).get('recommended_roles', []):
        gaps, roadmap = build_roadmap(role)
        jobs = ranking.get('role_jobs', {}).get(role['role_title'], [])
        market_gaps = {row['skill'].casefold(): row for row in analyze_skill_gaps(jobs)} if jobs else {}
        for gap in gaps:
            market = market_gaps.get(gap['skill'].casefold(), {})
            gap['market_frequency'] = market.get('frequency', 0)
            gap['market_sample_size'] = len(jobs)
        roles.append({'title': role['role_title'], 'best_score': role['fit_score'],
                      'job_count': len(jobs), 'avg_match_pct': None,
                      'gaps': [(g['skill'], g['stars']) for g in gaps], 'gap_details': gaps,
                      'roadmap': roadmap, 'why_it_fits': role.get('why_it_fits', []),
                      'existing_skills': [s['skill'] for s in role.get('essential_skills', []) if s.get('candidate_level', 0) > 0],
                      'status': role.get('recommendation_status', 'exploratory'),
                      'note': role.get('recommendation_note', ''), 'jobs': jobs,
                      'evidence_limitations': role.get('evidence_limitations', [])})
    return {'roles': roles, 'has_gap_data': bool(roles),
            'candidate_summary': (role_result or {}).get('candidate_summary', ''),
            'role_count_note': 'Fewer than three supported roles were returned; no additional roles were invented.' if len(roles) < 3 else ''}

