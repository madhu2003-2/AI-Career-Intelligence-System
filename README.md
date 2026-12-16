# AI Career Intelligence System

AI Career Intelligence System is a local Streamlit app that turns a resume into a career exploration report. It extracts skills and experience, recommends roles through Ollama, compares the resume with saved job posts, and suggests what to learn next.

Choose **Theme** in the sidebar to switch between Studio, Midnight, and Botanical. Each theme has its own resume illustration and works on desktop and mobile.

## What the app does

| Area | What you get |
| --- | --- |
| Resume fit | Detected skills, experience, and up to three recommended roles with explanations and fit scores. |
| Skills to improve | Learning priorities for each role. Select a skill to generate a topic outline and a practice project. |
| Relevant jobs | Naukri search links for suggested roles and up to three historical matches. Skill-based matches can still appear when role analysis is unavailable. |
| Career Assistant | Ask about the current resume and its role analysis. The configured Ollama model streams its replies. |

## Quick start on Windows

Install Python 3.14 and Ollama. The local project has been checked with Python 3.14.6. Run these commands in PowerShell:

```powershell
git clone https://github.com/madhu2003-2/AI-Career-Intelligence-System.git
Set-Location -LiteralPath 'AI-Career-Intelligence-System'
py -3.14 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run `ollama list` to verify Ollama is responding. If it is stopped, run `ollama serve` in a separate terminal. Download the default model and start Streamlit:

```powershell
ollama pull qwen3:4b
.\venv\Scripts\python.exe -m streamlit run .\web_app\app.py
```

Open the local URL printed by Streamlit. The upload screen starts loading the configured model in the background when Ollama is reachable. The report previews extracted skills and experience, then shows suggested roles while job ranking finishes. You can also use `start_app.ps1` once `venv` is ready. Upload a resume to begin automatically, or paste text and choose **Analyze pasted text**.

### Resume formats

- Text-based PDFs, DOCX files, TXT files, PNG and JPEG images, and pasted text are supported. Readable PDFs can contain blank pages.
- Image OCR uses Tesseract or the built-in Windows OCR engine. Scanned PDFs also require Poppler to render pages. Set `TESSERACT_CMD` or `POPPLER_PATH` for tools outside the default search locations.
- Legacy `.doc` conversion requires LibreOffice.

## Deploy on Railway

Deploy this repository as a Railway service. Railway detects the root Dockerfile, which runs Streamlit on the provided `PORT` and includes Poppler, Tesseract, and LibreOffice. In the service settings, set the healthcheck path to `/_stcore/health` and generate a Railway public domain.

The image excludes PDFs, CSV datasets, and local environment files. Resume parsing and the three themes work without a dataset. Historical matches require a MySQL jobs source, and the image uses skill and experience scoring. AI role recommendations, skill lessons, and Career Assistant require a reachable Ollama server. Set `OLLAMA_HOST` to that server and `RESUME_AI_MODEL` to an installed model. Use private networking if Ollama is a separate Railway service.

For Railway Trial, deploy a second service named `ollama` from the same repository with `/deploy/ollama` as its root directory. Set its `PORT` to `11434` and its healthcheck to `/api/tags`. The image includes the CPU runner and the Qwen3 0.6B model. Keep this service on the private network so only the web app can reach the API.

Set these variables on the Streamlit service:

| Variable | Railway Trial value |
| --- | --- |
| `OLLAMA_HOST` | `http://ollama.railway.internal:11434` |
| `RESUME_AI_MODEL` | `qwen3:0.6b` |
| `RESUME_AI_NUM_CTX` | `2048` |
| `RESUME_AI_MAX_ROLE_COUNT` | `2` |
| `RESUME_AI_NUM_THREAD` | `2` |
| `RESUME_AI_KEEP_ALIVE` | `2m` |

## How it works

1. The app validates the input, extracts text, recognizes skills, parses employment dates, and builds a profile for the current resume. Overlapping employment dates are counted once.
2. Ollama suggests role titles and the skills each role may require. Python checks the resume evidence and calculates **role fit = 70% skill score + 30% experience score**.
3. The job matcher compares extracted skills with the listed requirements of each posting. The historical cards use skill overlap, with posting date breaking ties. Optional semantic scoring affects the broader internal ranking.
4. The app turns below-target skills into learning priorities. Career Assistant finds relevant passages across the extracted resume and uses the current role analysis and recent messages to answer follow-up questions. The chat resets when the active resume changes.

## Configuration

Set these variables in the shell that starts Streamlit. `.env.example` lists the available settings. The app reads process environment variables.

| Variable | Default or effect |
| --- | --- |
| `RESUME_AI_MODEL` | `qwen3:4b` |
| `RESUME_AI_TIMEOUT` | `240` seconds for Ollama requests |
| `CAREER_SEMANTIC_ENABLED` | `1`. Set `0` to skip the sentence-transformer and use baseline ranking. |
| `DB_PASSWORD` | Leave unset to use the bundled CSV. Set it to enable the optional MySQL job query with `DB_HOST`, `DB_PORT`, `DB_USER`, and `DB_NAME`. |
| `TESSERACT_CMD`, `POPPLER_PATH` | Optional paths for OCR and PDF rendering tools. |

`cleaned_jobs.csv` is a historical listing snapshot. Follow the Naukri search links for current listings. `skill_final_master.csv` supports skill recognition and normalization. The web workflow builds a profile per upload and can read jobs from MySQL. The optional, separate `candidate_profile_cli.py` writes candidate records to a configured MySQL database.

## Project layout

| Path | Purpose |
| --- | --- |
| `web_app/app.py` | Streamlit upload, results, skill selection, and chat UI. |
| `web_app/styles.css`, `web_app/static/` | Theme styles and the three locally served illustrations. |
| `web_app/services/` | Input validation, analysis flow, ranking, insights, and chat. |
| `resume_ai/` | Resume parsing, profile building, role assessment, and learning plans. |
| `resume_extractor.py`, `scripts/windows_ocr.ps1` | Document and image text extraction. |
| `job_matching_engine.py`, `semantic_job_matcher.py` | Baseline job scoring and optional semantic similarity. |
| `tests/` | Focused analysis, file-handling, and ranking tests. |

## Tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests cover input isolation, PDF and OCR handling, role groups, partial analysis, and streamed resume answers. They also verify that changing the theme preserves the current analysis and conversation.

## Interpreting results

Role scores describe the evidence in the resume against the skill sample assessed for a role. Learning stars indicate priority. A resume can omit skills the user already has. Role suggestions and generated lessons depend on Ollama, and old job posts may have closed.
