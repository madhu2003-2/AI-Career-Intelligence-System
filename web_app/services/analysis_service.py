"""Run the current resume through independent profile, role and job stages."""
import hashlib
import logging
import tempfile
from pathlib import Path

from .input_service import read_input
from .resume_service import build_profile_from_text
from .insights_service import build_insights

logger = logging.getLogger(__name__)
ANALYSIS_VERSION = '3.2-ollama-snapshot'


def analyze_resume(active_input, *, progress=None, profile_ready=None, roles_ready=None,
                   role_engine=None, job_engine=None):
    emit = progress or (lambda percent, message: None)
    emit(5, 'Reading your resume')
    with tempfile.TemporaryDirectory(prefix='career_analysis_') as folder:
        text = read_input(active_input['kind'], active_input['name'], active_input['data'], Path(folder))
    emit(25, 'Identifying skills and experience')
    profile = build_profile_from_text(text)
    if profile_ready is not None:
        profile_ready(profile)
    result = {'profile': profile, 'warnings': [], 'stages': {}, 'version': ANALYSIS_VERSION,
              'input_hash': hashlib.sha256(active_input['data']).hexdigest()}
    emit(40, 'Ollama is assessing suitable career roles')
    if role_engine is None:
        from resume_ai.role_recommender_ai import recommend_roles
        role_engine = recommend_roles
    try:
        roles = role_engine(profile['ai_profile'], max_roles=3, evidence_text=text)
        result['stages']['roles'] = 'complete'
    except Exception:
        logger.exception('Career role analysis unavailable')
        roles = {'recommended_roles': []}
        result['stages']['roles'] = 'unavailable'
        result['warnings'].append('Career role analysis is unavailable. Check that Ollama is running and the configured model is installed, then retry.')
    suggested_roles = roles.get('recommended_roles') or []
    if roles_ready is not None and suggested_roles:
        roles_ready(suggested_roles)
    emit(70, 'Finding matching jobs for this resume')
    if job_engine is None:
        from .ranking_service import rank_profile_jobs
        job_engine = rank_profile_jobs
    try:
        ranking = job_engine(profile, suggested_roles)
        result['stages']['jobs'] = 'complete'
        result['warnings'].extend(ranking.get('warnings', []))
    except Exception:
        logger.exception('Job analysis unavailable')
        ranking = {'top_results': [], 'role_jobs': {}, 'warnings': []}
        result['stages']['jobs'] = 'unavailable'
        result['warnings'].append('Matching jobs are unavailable. Your extracted profile and any completed role analysis are still shown.')
    emit(90, 'Building skill priorities and learning roadmaps')
    result.update(ranking=ranking, insights=build_insights(profile, ranking, roles))
    result['status'] = 'partial' if 'unavailable' in result['stages'].values() else 'done'
    emit(100, 'Analysis finished')
    return result
