import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from resume_ai import role_recommender_ai
from web_app.services import chat_service


def chunk(text):
    return SimpleNamespace(message=SimpleNamespace(content=text))


class CareerAssistantTests(unittest.TestCase):
    def test_stream_uses_resume_tail_and_excludes_job_data(self):
        resume = 'Avery Example\n' + ('Helped retail teams with reporting and documentation.\n' * 240)
        resume += 'Certifications\nGoogle Cloud Professional Data Engineer, awarded 2024. Code AVERY-390.'
        report = {
            'profile': {'resume_text': resume, 'candidate_name': 'Avery Example'},
            'insights': {'roles': [{'title': 'Data Engineer', 'jobs': ['JOB-DATA-MARKER']}]},
            'ranking': {'naukri_top_jobs': [{'company': 'JOB-DATA-MARKER'}]},
        }
        history = [{'role': 'user', 'content': 'What certification code is listed for Google Cloud?'}]
        with patch.object(chat_service, 'chat_with_ollama', return_value=iter([chunk(None), chunk('Code '), chunk('AVERY-390')])) as chat:
            self.assertEqual(list(chat_service.stream_career_answer(report, history)), ['Code ', 'AVERY-390'])

        messages, = chat.call_args.args
        payload = messages[-1]['content'].removesuffix('\n/no_think')
        context = json.loads(payload)
        self.assertTrue(chat.call_args.kwargs['stream'])
        self.assertLessEqual(len(payload.encode('utf-8')), chat_service.INPUT_BUDGET)
        self.assertTrue(any('AVERY-390' in passage for passage in context['resume_passages']))
        self.assertEqual(context['role_analysis'][0]['title'], 'Data Engineer')
        self.assertNotIn('JOB-DATA-MARKER', payload)

    def test_follow_up_uses_earlier_question_to_find_resume_evidence(self):
        text = ('Retail reporting. Wrote internal documentation.\n' * 280)
        text += '\nProjects\nNorthwind billing migration launched in May 2022.\n'
        history = [
            {'role': 'user', 'content': 'Tell me about the Northwind billing migration.'},
            {'role': 'assistant', 'content': 'The Northwind billing migration is listed under Projects.'},
            {'role': 'user', 'content': 'When did it launch?'},
        ]
        messages = chat_service._messages({'profile': {'resume_text': text}}, history)
        context = json.loads(messages[-1]['content'].removesuffix('\n/no_think'))
        self.assertTrue(any('May 2022' in passage for passage in context['resume_passages']))
        self.assertEqual(context['recent_conversation'][-1]['role'], 'assistant')

    def test_compact_prompt_prioritizes_exact_resume_evidence(self):
        resume = ("Prepared weekly reporting packs.\n" * 150
                  + "Automated reconciliation across 24 stores and saved 6 hours each week.")
        question = "How many stores did the reconciliation work cover?"
        with patch.object(chat_service, "NUM_CTX", 2048):
            messages = chat_service._messages(
                {"profile": {"resume_text": resume}}, [{"role": "user", "content": question}]
            )
        evidence = messages[-1]["content"].split("\n\n", 1)[0]
        self.assertIn("24 stores", evidence)
        self.assertIn("Final question: " + question, messages[-1]["content"])
        self.assertIn("Copy exact names, numbers, dates", messages[0]["content"])

    def test_compact_chat_quotes_an_unambiguous_count(self):
        report = {"profile": {"resume_text": "Automated reconciliation across 24 stores and saved 6 hours."}}
        history = [{"role": "user", "content": "How many stores did my reconciliation work cover?"}]
        with patch.object(chat_service, "NUM_CTX", 2048), patch.object(chat_service, "chat_with_ollama") as chat:
            answer = chat_service.answer_career_question(report, history)
        self.assertTrue(answer.startswith("**24 stores.**"))
        self.assertIn("Automated reconciliation across 24 stores and saved 6 hours.", answer)
        chat.assert_not_called()
        self.assertIsNone(chat_service._explicit_resume_count(
            "Automated reconciliation across 24 stores in 2021.\nAutomated reconciliation across 27 stores in 2022.",
            "How many stores did my reconciliation work cover?",
        ))

    def test_stream_retries_legacy_think_error_before_first_chunk(self):
        class OldServerError(RuntimeError):
            status_code = 400

        def response(**kwargs):
            if 'think' in kwargs:
                raise OldServerError('unknown think field')
            yield chunk('Supported response')

        with patch.object(role_recommender_ai, '_THINK_SUPPORTED', None), \
                patch.object(role_recommender_ai, '_client') as client:
            method = client.return_value.chat
            method.side_effect = response
            result = list(role_recommender_ai.chat_with_ollama([], options={}, stream=True))

        self.assertEqual([part.message.content for part in result], ['Supported response'])
        first, second = method.call_args_list
        self.assertIs(first.kwargs['think'], False)
        self.assertNotIn('think', second.kwargs)

    def test_app_streams_answer_and_resets_chat_when_resume_changes(self):
        from streamlit.testing.v1 import AppTest

        path = Path(__file__).resolve().parents[1] / 'web_app' / 'app.py'
        first = b'Avery Example\nSkills\nSQL, Excel\nProjects\nBuilt weekly retail reports using SQL and Excel.'
        second = b'Jordan Example\nSkills\nJava, Maven\nProjects\nBuilt a library inventory system with Java.'
        with patch.object(role_recommender_ai, 'start_model_warmup'), \
                patch.object(role_recommender_ai, 'recommend_roles', return_value={'recommended_roles': []}) as recommend, \
                patch('web_app.services.ranking_service.rank_profile_jobs', return_value={}), \
                patch.object(chat_service, 'stream_career_answer', return_value=iter(['You listed ', '**SQL**.'])) as answer:
            app = AppTest.from_file(path, default_timeout=60).run()
            app.file_uploader[0].set_value(('resume.txt', first, 'text/plain')).run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value('Which skills are listed?').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state['career_chat_messages'][-1]['content'], 'You listed **SQL**.')
            self.assertIn('Avery Example', answer.call_args.args[0]['profile']['resume_text'])
            app.selectbox(key='career_theme').select('Midnight').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state['career_theme'], 'Midnight')
            self.assertEqual(app.session_state['career_chat_messages'][-1]['content'], 'You listed **SQL**.')
            self.assertEqual(recommend.call_count, 1)
            app.file_uploader[0].set_value(('resume.txt', second, 'text/plain')).run()

        self.assertFalse(app.exception)
        self.assertEqual(app.session_state['career_chat_messages'], [])
        self.assertIn('Jordan Example', app.session_state['analysis']['profile']['resume_text'])


if __name__ == '__main__':
    unittest.main()
