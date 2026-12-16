import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from web_app.services.analysis_service import analyze_resume
from web_app.services.input_service import read_input
from web_app.services.snapshot_ranking import rank_profile_jobs
from resume_ai.resume_parser import _calculate_total_experience
from resume_ai.roadmap_generator import build_roadmap

TEXT = 'Jane Smith\njane@example.com\nSkills\nPython, SQL, Excel\nEducation\nBSc Computer Science 2024\nProjects\nBuilt a sales dashboard using SQL and Excel.'


def role(title='Data Analyst'):
    return {'role_title': title, 'fit_score': 72, 'essential_skills': [
        {'skill': 'SQL', 'candidate_level': 2, 'expected_level': 2, 'importance': 'Essential'},
        {'skill': 'Power BI', 'candidate_level': 0, 'expected_level': 2, 'importance': 'Important'}],
        'recommendation_status': 'exploratory', 'why_it_fits': ['SQL evidence found.']}


class AnalysisTests(unittest.TestCase):
    def test_pasted_text_has_current_profile_and_three_role_request(self):
        calls=[]
        stages = []
        def engine(profile, **kwargs):
            stages.append('roles')
            calls.append((profile, kwargs))
            return {'recommended_roles': [role('Data Analyst'), role('Business Analyst'), role('BI Analyst')]}

        def jobs(profile, roles):
            stages.append('jobs')
            return {'top_results': [], 'role_jobs': {}}

        result=analyze_resume({'kind':'text','name':'resume','data':TEXT.encode()},
            role_engine=engine, job_engine=jobs,
            profile_ready=lambda _: stages.append('profile preview'),
            roles_ready=lambda _: stages.append('roles preview'))
        self.assertEqual(stages, ['profile preview', 'roles', 'roles preview', 'jobs'])
        self.assertEqual(result['status'],'done')
        self.assertEqual(calls[0][1]['max_roles'],3)
        self.assertEqual(calls[0][1]['evidence_text'],TEXT)
        self.assertEqual(len(result['insights']['roles']),3)
        self.assertIn('sql',[s.lower() for s in result['profile']['unique_skills']])
        self.assertEqual(result['insights']['roles'][0]['existing_skills'],['SQL'])
        self.assertNotIn('candidate_id',result['profile'])

    def test_same_filename_different_text_cannot_reuse_history(self):
        results=[]
        for content in (TEXT, TEXT.replace('Python, SQL, Excel','Java, Docker, Linux').replace('SQL and Excel','Java and Docker')):
            results.append(analyze_resume({'kind':'text','name':'resume.docx','data':content.encode()},
                role_engine=lambda *a,**k:{'recommended_roles':[]},
                job_engine=lambda p,r:{'top_results':[], 'role_jobs':{}}))
        self.assertNotEqual(results[0]['profile']['content_hash'], results[1]['profile']['content_hash'])
        self.assertNotIn('sql',[s.lower() for s in results[1]['profile']['unique_skills']])

    def test_role_outage_preserves_profile_and_jobs(self):
        def fail(*a,**k): raise RuntimeError('offline')
        result=analyze_resume({'kind':'text','name':'resume','data':TEXT.encode()}, role_engine=fail,
            job_engine=lambda p,r:{'top_results':[{'job_title':'Analyst'}]})
        self.assertEqual(result['status'],'partial')
        self.assertTrue(result['profile']['unique_skills'])
        self.assertEqual(result['ranking']['top_results'][0]['job_title'],'Analyst')

    def test_job_outage_preserves_role_roadmap(self):
        def fail(*a,**k): raise RuntimeError('offline')
        result=analyze_resume({'kind':'text','name':'resume','data':TEXT.encode()},
            role_engine=lambda *a,**k:{'recommended_roles':[role()]},job_engine=fail)
        self.assertEqual(result['status'],'partial')
        self.assertTrue(result['insights']['roles'][0]['roadmap'])

    def test_docx_and_txt_preserve_content(self):
        from docx import Document
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            document=Document()
            document.sections[0].header.paragraphs[0].text='Jane Smith'
            document.add_paragraph('Skills')
            table=document.add_table(rows=1,cols=2)
            table.cell(0,0).text='Python'
            table.cell(0,1).text='SQL'
            document.add_paragraph('Education: BSc Computer Science, 2024')
            path=folder/'original.docx'
            document.save(path)
            text=read_input('docx','../../resume.docx',path.read_bytes(),folder)
            self.assertIn('Jane Smith',text)
            self.assertIn('Python',text)
            self.assertIn('SQL',text)
            self.assertEqual(read_input('txt','resume.txt',TEXT.encode(),folder),TEXT)

    def test_mixed_pdf_ocr_runs_on_scanned_page_only(self):
        from resume_extractor import extract_pdf_text
        reader=SimpleNamespace(is_encrypted=False,pages=[
            SimpleNamespace(extract_text=lambda:TEXT),
            SimpleNamespace(extract_text=lambda:'', get=lambda key: object())])
        with patch('pypdf.PdfReader',return_value=reader), patch('resume_extractor._ocr_pdf_page',return_value='Scanned page skills: Docker and Kubernetes') as ocr:
            text=extract_pdf_text(Path('mixed.pdf'))
        self.assertIn('Docker',text)
        self.assertIn('Jane Smith',text)
        ocr.assert_called_once_with(Path('mixed.pdf'),2)

    def test_resume_with_blank_last_page_does_not_require_ocr(self):
        from resume_extractor import extract_pdf_text

        reader = SimpleNamespace(is_encrypted=False, pages=[
            SimpleNamespace(extract_text=lambda: TEXT),
            SimpleNamespace(extract_text=lambda: '', get=lambda key: None),
        ])
        with patch('pypdf.PdfReader', return_value=reader), patch('resume_extractor._ocr_pdf_page') as ocr:
            self.assertEqual(extract_pdf_text(Path('resume.pdf')), TEXT)
            ocr.assert_not_called()

    def test_pdf_without_readable_text_is_rejected(self):
        from resume_extractor import extract_pdf_text

        reader = SimpleNamespace(is_encrypted=False, pages=[
            SimpleNamespace(extract_text=lambda: '', get=lambda key: object()),
        ])
        with patch('pypdf.PdfReader', return_value=reader), patch('resume_extractor._ocr_pdf_page', return_value=''):
            with self.assertRaisesRegex(ValueError, 'No readable text'):
                extract_pdf_text(Path('unreadable.pdf'))

    def test_image_ocr_route(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'resume.png'
            Image.new('RGB',(100,100),'white').save(path)
            with patch('resume_extractor._ocr_image',return_value=TEXT):
                self.assertEqual(read_input('png','resume.png',path.read_bytes(),Path(directory)),TEXT)

    def test_experience_overlap_counted_once(self):
        entries=[SimpleNamespace(start_date='2020-01-01',end_date='2022-01-01'),
                 SimpleNamespace(start_date='2021-01-01',end_date='2023-01-01')]
        self.assertAlmostEqual(_calculate_total_experience(entries),3.0,places=1)

    def test_roadmap_orders_prerequisite_before_dependent_skill(self):
        value=role()
        value['essential_skills']=[
            {'skill':'Machine Learning','candidate_level':0,'expected_level':3,'importance':'Essential'},
            {'skill':'Python','candidate_level':0,'expected_level':2,'importance':'Helpful'}]
        gaps,steps=build_roadmap(value)
        self.assertEqual([g['skill'] for g in gaps],['Python','Machine Learning'])
        self.assertEqual(gaps[1]['stars'],5)
        self.assertIn('completion_check',steps[0])

    def test_snapshot_ranking_keeps_newcomer_and_role_group(self):
        profile={'unique_skills':['SQL'],'experience_years':0,'resume_text':TEXT}
        jobs=[{'job_id':1,'job_title':'Data Analyst','company':'Example', 'location':'Remote',
               'skills_required':'SQL, Python','experience_required':'0-1 years','job_url':'https://example.com/job',
               'posting_date':'2026-10-01'}]
        with patch.dict(os.environ,{'CAREER_SEMANTIC_ENABLED':'0'}):
            result=rank_profile_jobs(profile,[role()],job_rows=jobs)
        self.assertEqual(result['eligible_jobs'],1)
        self.assertEqual(result['role_jobs']['Data Analyst'][0]['job_url'],'https://example.com/job')
        self.assertEqual(result['top_results'][0]['matched_skills'],1)
        self.assertIn('python',result['top_results'][0]['missing_skill_names'])

    def test_business_intelligence_group_requires_all_role_terms(self):
        profile = {'unique_skills': ['SQL'], 'experience_years': 0, 'resume_text': TEXT}
        job = {'company': 'Example', 'location': 'Remote', 'skills_required': 'SQL',
               'experience_required': '0-1 years', 'posting_date': '2025-06-01'}
        jobs = [
            dict(job, job_id=1, job_title='Business Analyst', job_url='https://www.naukri.com/business-analyst'),
            dict(job, job_id=2, job_title='Senior BI Analyst', job_url='https://www.naukri.com/bi-analyst'),
        ]
        with patch.dict(os.environ, {'CAREER_SEMANTIC_ENABLED': '0'}):
            result = rank_profile_jobs(profile, [role('Business Intelligence Analyst')], job_rows=jobs)

        self.assertEqual(result['eligible_jobs'], 2)
        self.assertEqual([row['job_id'] for row in result['role_jobs']['Business Intelligence Analyst']], [2])
        self.assertEqual([row['job_id'] for row in result['naukri_top_jobs']], [2])

    def test_app_shows_previous_job_posts_when_ollama_is_unavailable(self):
        from streamlit.testing.v1 import AppTest

        job = {'job_id': 1, 'job_title': 'Data Analyst', 'company': 'Example', 'location': 'Remote',
               'skills_required': 'SQL', 'experience_required': '0-1 years',
               'job_url': 'https://www.naukri.com/data-analyst', 'posting_date': '2025-06-01'}
        app_file = Path(__file__).resolve().parents[1] / 'web_app' / 'app.py'
        with patch.dict(os.environ, {'CAREER_SEMANTIC_ENABLED': '0'}), \
                patch('resume_ai.role_recommender_ai.start_model_warmup'), \
                patch('resume_ai.role_recommender_ai.recommend_roles', side_effect=ConnectionError('offline')), \
                patch('web_app.services.snapshot_ranking.load_jobs', return_value=([job], 'Test data', [])):
            app = AppTest.from_file(app_file, default_timeout=60).run()
            self.assertFalse(app.exception)
            app.text_area[0].set_value(TEXT)
            next(button for button in app.button if button.label == 'Analyze pasted text').click().run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['analysis']['status'], 'partial')
        jobs_tab = next(tab for tab in app.tabs if tab.label == 'Relevant jobs')
        self.assertTrue(any('Data Analyst' in item.value for item in jobs_tab.markdown))

    def test_role_market_gaps_integrate_with_actual_job_results(self):
        from web_app.services.insights_service import build_insights
        ranking={'role_jobs':{'Data Analyst':[{'job_id':1,'job_title':'Data Analyst',
            'missing_skill_names':'Power BI','final_score':70}]}}
        insights=build_insights({},ranking,{'recommended_roles':[role()]})
        gap=insights['roles'][0]['gap_details'][0]
        self.assertEqual(gap['market_frequency'],1)
        self.assertEqual(gap['market_sample_size'],1)

if __name__=='__main__':
    unittest.main()
