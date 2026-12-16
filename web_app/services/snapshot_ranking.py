"""Read job data and rank it against this upload, never accumulated candidate history."""
import csv
import logging
import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


def _key(text):
    from experience_skill_detector import canonical_skill
    return re.sub(r'\s+', ' ', canonical_skill(str(text))).strip().casefold()


@lru_cache(maxsize=2)
def _csv_jobs(path, modified):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def load_jobs():
    warnings = []
    if os.getenv('DB_PASSWORD') is not None:
        try:
            import mysql.connector
            connection = mysql.connector.connect(host=os.getenv('DB_HOST', 'localhost'),
                port=int(os.getenv('DB_PORT', '3306')), user=os.getenv('DB_USER', 'root'),
                password=os.environ['DB_PASSWORD'], database=os.getenv('DB_NAME', 'ai_career'),
                connection_timeout=10)
            try:
                cursor = connection.cursor(dictionary=True)
                try:
                    cursor.execute('SELECT job_id, job_title, company, location, job_type, seniority, experience_required, salary_min, salary_max, job_description, skills_required, job_url, posting_date FROM jobs')
                    return cursor.fetchall(), 'MySQL jobs', warnings
                finally:
                    cursor.close()
            finally:
                connection.close()
        except Exception:
            logger.exception('Configured job database unavailable')
            warnings.append('The job database is unavailable.')
    path = ROOT / 'cleaned_jobs.csv'
    try:
        jobs = _csv_jobs(str(path), path.stat().st_mtime_ns)
    except FileNotFoundError:
        return [], None, warnings
    return jobs, 'Local cleaned_jobs.csv (availability not verified)', warnings


def _matches_role(title, role):
    """Match all role terms after expanding aliases and dropping seniority markers."""
    aliases = {'bi': 'business intelligence', 'ml': 'machine learning', 'ai': 'artificial intelligence'}
    def tokens(text):
        for abbreviation, expanded in aliases.items():
            text = re.sub(r'\b' + abbreviation + r'\b', expanded, text.lower())
        return set(re.findall(r'[a-z]+', text)) - {'senior','junior','lead','sr','jr','principal','entry','level'}
    wanted, actual = tokens(role), tokens(title)
    return bool(wanted) and wanted <= actual


def _posting_date(value):
    """Return a sortable date; unknown or future dates are placed last."""
    try:
        parsed = date.fromisoformat(str(value)[:10])
        return parsed if parsed <= date.today() else date.min
    except (TypeError, ValueError):
        return date.min


def _is_naukri_url(value):
    try:
        parsed = urlparse(str(value or ''))
        host = (parsed.hostname or '').casefold()
        return parsed.scheme in ('http', 'https') and (host == 'naukri.com' or host.endswith('.naukri.com'))
    except ValueError:
        return False


def rank_profile_jobs(profile, roles, *, job_rows=None, semantic_engine=None):
    from job_matching_engine import calculate_job_matches
    if job_rows is None:
        job_rows, source, warnings = load_jobs()
    else:
        source, warnings = 'Provided job data', []
    candidate = {_key(s) for s in profile['unique_skills']}
    eligible = []
    for index, original in enumerate(job_rows):
        required = {_key(s) for s in re.split(r'[,;|\n]', str(original.get('skills_required') or '')) if s.strip()}
        matched = required & candidate
        if not matched or not required:
            continue
        row = dict(original)
        row.update(job_id=row.get('job_id') or index, company=row.get('company') or row.get('company_name', ''),
                   job_type=row.get('job_type') or row.get('work_mode', ''),
                   seniority=row.get('seniority') or row.get('experience_tier', ''),
                   experience_required=row.get('experience_required') or row.get('experience_raw', ''),
                   salary_min=row.get('salary_min') or row.get('salary_min_lpa'),
                   salary_max=row.get('salary_max') or row.get('salary_max_lpa'),
                   matched_skills=len(matched), total_required_skills=len(required),
                   missing_skills_count=len(required - candidate),
                   skill_match_percentage=100 * len(matched) / len(required),
                   matched_skill_names=', '.join(sorted(matched)), missing_skill_names=', '.join(sorted(required-candidate)))
        eligible.append(row)
    baseline = calculate_job_matches(eligible, profile['experience_years'])
    by_id = {r['job_id']: r for r in eligible}
    # Choose the three best skill matches before the semantic pool can exclude a
    # listing. Without role suggestions, consider every eligible Naukri post.
    naukri_candidates = []
    for row in baseline:
        original = by_id[row['job_id']]
        if not _is_naukri_url(original.get('job_url')):
            continue
        matching_role = next((r['role_title'] for r in roles
                              if _matches_role(row['job_title'], r['role_title'])), None)
        if roles and not matching_role:
            continue
        job = dict(row)
        job.update(job_url=original['job_url'],
                   posting_date=str(original.get('posting_date') or ''),
                   recommended_role=matching_role)
        naukri_candidates.append(job)
    naukri_candidates.sort(key=lambda j: (j['skill_match_percentage'],
                                         _posting_date(j['posting_date']),
                                         j['matched_skills']), reverse=True)
    seen_urls, naukri_top_jobs = set(), []
    for job in naukri_candidates:
        url = job['job_url'].split('?', 1)[0].rstrip('/').casefold()
        if url not in seen_urls:
            seen_urls.add(url)
            naukri_top_jobs.append(job)
            if len(naukri_top_jobs) == 3:
                break
    # Include a pool for each role before global truncation so a strong first role
    # cannot crowd every listing for the second and third roles out of the pool.
    pool = {r['job_id']: r for r in baseline[:100]}
    for role in roles:
        role_rows = [r for r in baseline if _matches_role(r['job_title'], role['role_title'])]
        newest = sorted(role_rows, key=lambda r: _posting_date(by_id[r['job_id']].get('posting_date')), reverse=True)
        for row in role_rows[:20] + newest[:20]:
            pool[row['job_id']] = row
    rows = list(pool.values())
    semantic_count = 0
    method = 'skills and experience'
    if rows and os.getenv('CAREER_SEMANTIC_ENABLED', '1') == '1':
        try:
            if semantic_engine is None:
                from ai_job_ranking import calculate_semantic_scores
                semantic_engine = calculate_semantic_scores
            scores = semantic_engine(profile['resume_text'], [by_id[r['job_id']] for r in rows])
            for row in rows:
                score = scores.get(row['job_id'])
                if score is None:
                    raise ValueError('Incomplete semantic job scores')
                row['semantic_score'] = score['semantic_score']
            for row in rows:
                row['ai_enhanced_score'] = round(.3 * row['final_score'] + .7 * row['semantic_score'], 2)
            semantic_count, method = len(rows), '30% skills/experience + 70% semantic similarity'
        except Exception:
            logger.exception('Semantic model unavailable; retaining baseline ranking')
            for row in rows:
                row.pop('semantic_score', None)
                row.pop('ai_enhanced_score', None)
            warnings.append('Semantic job scoring is unavailable; jobs are ranked using skills and experience.')
    rows.sort(key=lambda r: -(r.get('ai_enhanced_score', r['final_score'])))
    for rank, row in enumerate(rows, 1):
        original = by_id[row['job_id']]
        row.update(ai_rank=rank, job_url=original.get('job_url', ''), posting_date=str(original.get('posting_date') or ''),
                   ai_enhanced_score=row.get('ai_enhanced_score', row['final_score']))
    role_jobs, naukri_role_jobs = {}, {}
    for role in roles:
        eligible_role = [j for j in rows if _matches_role(j['job_title'], role['role_title'])]
        eligible_role.sort(key=lambda j: (_posting_date(j.get('posting_date')), j.get('ai_enhanced_score', 0)), reverse=True)
        seen, unique = set(), []
        for job in eligible_role:
            url = str(job.get('job_url') or '').split('?', 1)[0].rstrip('/').casefold() or f"job:{job['job_id']}"
            if url not in seen:
                seen.add(url)
                unique.append(job)
        role_jobs[role['role_title']] = unique[:10]
        naukri_role_jobs[role['role_title']] = [j for j in unique if _is_naukri_url(j.get('job_url'))][:10]
    return {'top_results': rows[:20], 'role_jobs': role_jobs, 'eligible_jobs': len(eligible),
            'candidate_pool_size': len(rows), 'gated_jobs': len(rows), 'semantic_jobs': semantic_count,
            'naukri_role_jobs': naukri_role_jobs, 'naukri_top_jobs': naukri_top_jobs,
            'source': source, 'method': method, 'warnings': warnings}
