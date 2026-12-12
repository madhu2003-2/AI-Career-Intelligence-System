import hashlib
import html
import json
import logging
import os
import re
import sys
from pathlib import Path

import streamlit as st

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# The Streamlit entry point lives in ``web_app`` while ``services`` is a
# sibling package at the project root. Ensure that root is importable even
# when Streamlit is launched from the web_app directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Imports are wrapped so a failure here (missing dependency, a backend
# service module that does something at import time) shows a clear
# in-app message instead of a raw Streamlit traceback page -- and is
# still fully logged server-side for debugging.
try:
    from web_app.services.analysis_service import analyze_resume
    from web_app.services.input_service import MAX_UPLOAD_BYTES, MIN_TEXT_CHARS, SUPPORTED_EXTENSIONS
    from web_app.services.insights_service import skill_names
except Exception as exc:
    logger.exception("Failed to import backend service modules")
    st.set_page_config(page_title="AI Career Intelligence System", page_icon="🎯")
    st.error(
        "The application failed to start because a required service "
        f"module could not be loaded: {exc}"
    )
    st.stop()


# ---------------------------------------------------------
# ANALYSIS SETTINGS
#
# Bump ANALYSIS_VERSION whenever the analysis logic changes. It is part
# of the cache key, so old results are never reused after an upgrade.
# ---------------------------------------------------------
ANALYSIS_VERSION = "3.2-top-three-jobs"

RANKING_CONFIG = {
    "base_weight": 0.30,
    "candidate_pool_size": 100,
    "min_matched_skills": 3,
    "top_k": 20,
}


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Career Intelligence System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown('<div id="top"></div>', unsafe_allow_html=True)


# ---------------------------------------------------------
# DESIGN TOKENS + CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Manrope:wght@400;500;600;700&display=swap');

        :root {
            --ink: #141B2E;
            --indigo: #4C5FD5;
            --indigo-soft: #EEF0FD;
            --gold: #E8A33D;
            --gold-soft: #FBF1DF;
            --teal: #1FAE8A;
            --teal-soft: #E7F7F2;
            --rose: #D1495B;
            --rose-soft: #FBEAEC;
            --paper: #F6F7FB;
            --line: #E2E5F0;
            --muted: #5B6478;
        }

        .stApp { background-color: var(--paper); font-family: 'Manrope', sans-serif; color: var(--ink); }
        h1, h2, h3, .main-title, .stage-number, .status-value, .metric-value { font-family: 'Sora', sans-serif; }

        .main-title { font-size: 46px; font-weight: 700; letter-spacing: -0.01em; line-height: 1.1; margin-bottom: 10px; color: var(--ink); }
        .subtitle { font-size: 18px; color: var(--muted); max-width: 640px; line-height: 1.5; margin-bottom: 18px; }
        .accent-rule { height: 4px; width: 96px; border-radius: 2px; background: linear-gradient(90deg, var(--indigo), var(--gold)); margin-bottom: 34px; }

        .section-heading { font-family: 'Sora', sans-serif; font-size: 22px; font-weight: 600; color: var(--ink); margin: 6px 0 16px 0; scroll-margin-top: 24px; }

        .info-card { padding: 24px; border-radius: 14px; border: 1px solid var(--line); background-color: #ffffff; height: 100%; }
        .info-badge { width: 44px; height: 44px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 22px; margin-bottom: 14px; background-color: var(--indigo-soft); }
        .info-badge.gold { background-color: var(--gold-soft); }
        .info-title { font-family: 'Sora', sans-serif; font-size: 19px; font-weight: 600; margin-bottom: 8px; color: var(--ink); }
        .info-text { color: var(--muted); font-size: 15px; line-height: 1.6; }

        .metric-card { padding: 18px 20px; border-radius: 14px; border: 1px solid var(--line); background-color: #ffffff; }
        .metric-icon { font-size: 19px; margin-bottom: 8px; }
        .metric-value { font-size: 22px; font-weight: 700; color: var(--ink); line-height: 1.25; word-break: break-word; }
        .metric-label { font-size: 12.5px; color: var(--muted); margin-top: 4px; }

        /* ---------------- Skills ---------------- */
        .chip-box { display: flex; flex-wrap: wrap; gap: 8px; max-height: 260px; overflow-y: auto; padding: 18px; border-radius: 14px; border: 1px solid var(--line); background: #ffffff; }
        .chip { padding: 5px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; background: var(--indigo-soft); color: var(--indigo); }
        .chip.mapped { background: var(--teal-soft); color: #0F7A5E; }

        /* ---------------- Role panels ---------------- */
        .role-card { padding: 22px; border-radius: 14px; border: 1px solid var(--line); background: #ffffff; height: 100%; }
        .role-rank { display: inline-block; font-family: 'Sora', sans-serif; font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px; background: var(--gold-soft); color: #8A5A12; margin-bottom: 10px; }
        .role-title { font-family: 'Sora', sans-serif; font-size: 19px; font-weight: 600; line-height: 1.3; margin-bottom: 6px; }
        .role-meta { font-size: 13px; color: var(--muted); margin-bottom: 14px; line-height: 1.5; }
        .role-sub { font-size: 12px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); margin: 16px 0 8px 0; }
        .gap-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 6px 0; border-bottom: 1px solid var(--line); font-size: 14px; }
        .stars { color: var(--gold); letter-spacing: 2px; white-space: nowrap; }
        .road-phase { font-size: 13.5px; line-height: 1.5; margin-bottom: 10px; }
        .road-phase b { color: var(--ink); }
        .road-phase span { color: var(--muted); }

        /* ---------------- Workflow ---------------- */
        .stage-row { display: flex; align-items: flex-start; gap: 16px; position: relative; padding-bottom: 26px; }
        .stage-row:last-child { padding-bottom: 0; }
        .stage-row::before { content: ""; position: absolute; left: 19px; top: 40px; bottom: 0; width: 2px; background-color: var(--line); }
        .stage-row:last-child::before { display: none; }
        .stage-number { flex-shrink: 0; width: 40px; height: 40px; border-radius: 50%; background-color: var(--indigo); color: #ffffff; font-size: 16px; font-weight: 600; display: flex; align-items: center; justify-content: center; z-index: 1; }
        .stage-body { padding-top: 6px; }
        .stage-title { font-size: 16px; font-weight: 600; color: var(--ink); margin-bottom: 3px; }
        .stage-text { font-size: 14.5px; color: var(--muted); line-height: 1.5; }

        /* ---------------- Status cards ---------------- */
        .status-card { padding: 20px 22px; border-radius: 14px; border: 1px solid var(--line); background-color: #ffffff; }
        .status-label { font-size: 13.5px; color: var(--muted); margin-bottom: 10px; }
        .status-value { font-size: 19px; font-weight: 600; color: var(--ink); display: flex; align-items: center; gap: 8px; }
        .status-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
        .status-dot.done { background-color: var(--teal); }
        .status-dot.active { background-color: var(--gold); }

        /* ---------------- Sidebar ---------------- */
        section[data-testid="stSidebar"] { background-color: var(--ink); }
        section[data-testid="stSidebar"] * { color: #E9ECF7 !important; font-family: 'Manrope', sans-serif; }
        .sidebar-brand { font-family: 'Sora', sans-serif; font-size: 20px; font-weight: 700; color: #ffffff !important; margin-bottom: 4px; }
        .sidebar-caption { font-size: 12.5px; color: #8C93AE !important; margin-bottom: 20px; }
        .nav-item { display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: 8px; font-size: 14.5px; margin-bottom: 4px; text-decoration: none; }
        .nav-item.active { background-color: rgba(76, 95, 213, 0.35); font-weight: 600; }
        .nav-item.disabled { opacity: 0.55; justify-content: space-between; }
        .nav-soon { font-size: 10px; background-color: rgba(255, 255, 255, 0.12); padding: 2px 7px; border-radius: 20px; }
        .nav-section-label { font-size: 12px; color: #717A96 !important; margin: 18px 0 8px 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SMALL RENDER HELPERS
# ---------------------------------------------------------

def esc(value) -> str:
    """Escape text that comes from a resume or database before putting it in HTML."""
    return html.escape(str(value), quote=True)


def render_metric_card(column, icon: str, value, label: str) -> None:
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{esc(value)}</div>
                <div class="metric-label">{esc(label)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def stars_html(count: int) -> str:
    count = max(0, min(5, int(count)))
    return f'<span class="stars" title="Importance {count}/5">{"★" * count}{"☆" * (5 - count)}</span>'


# ---------------------------------------------------------
# ANALYSIS KEY + PIPELINE
# ---------------------------------------------------------

def make_analysis_key(kind: str, data: bytes) -> str:
    """One fingerprint for: this input + this analysis version + these settings."""
    digest = hashlib.sha256()
    digest.update(kind.encode("utf-8"))
    digest.update(b"\0")
    digest.update(data)
    digest.update(b"\0")
    digest.update(ANALYSIS_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(json.dumps({**RANKING_CONFIG, "role_model": os.getenv("RESUME_AI_MODEL", "qwen3:4b"), "semantic_enabled": os.getenv("CAREER_SEMANTIC_ENABLED", "1")}, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def run_pipeline(active_input: dict, key: str) -> None:
    with st.status("Analyzing your resume...", expanded=True) as status:
        progress = st.progress(0)
        def update(percent, message):
            progress.progress(percent, text=message)
        try:
            report = analyze_resume(active_input, progress=update)
            st.session_state["analysis"] = dict(report, key=key, input_name=active_input["name"])
            partial = report["status"] == "partial"
            status.update(label="Analysis finished with some stages unavailable" if partial else "Analysis complete",
                          state="complete", expanded=partial)
        except Exception as exc:
            logger.exception("Resume analysis failed")
            st.session_state["analysis"] = {"key": key, "status": "error", "error": str(exc)}
            status.update(label="Analysis failed", state="error", expanded=True)


# ---------------------------------------------------------
# RESULT SECTIONS
# ---------------------------------------------------------

def render_skills(profile: dict) -> None:
    st.markdown(
        '<div class="section-heading" id="section-skills">Your existing skills</div>',
        unsafe_allow_html=True,
    )

    unique = skill_names(profile.get("unique_skills"))
    mapped = {s.lower() for s in skill_names(profile.get("mapped_skills"))}

    c1, c2, c3, c4 = st.columns(4)
    render_metric_card(c1, "🧩", len(unique), "Unique skills")
    render_metric_card(c2, "🛠️", len(profile.get("technical_skills") or []), "Technical skills")
    render_metric_card(c3, "💼", len(profile.get("experience_skills") or []), "Experience skills")
    render_metric_card(c4, "✅", len(mapped), "Mapped canonical skills")

    st.write("")
    st.write(f"**Candidate:** {profile.get('candidate_name', 'Unknown')}")

    if unique:
        chips = "".join(
            f'<span class="chip{" mapped" if s.lower() in mapped else ""}">{esc(s)}</span>'
            for s in unique
        )
        st.markdown(f'<div class="chip-box">{chips}</div>', unsafe_allow_html=True)
        st.caption("Green skills matched the local skill catalog; blue skills were extracted from the resume.")
    else:
        st.info("No skills were found in this resume.")

    unmapped = profile.get("unmapped_skills") or []
    if unmapped:
        st.warning(
            f"{len(unmapped)} skills could not be mapped to the local skill catalog."
        )


def render_role_fit(insights: dict) -> None:
    st.subheader("Recommended roles and resume fit")
    if insights.get("candidate_summary"):
        st.write(insights["candidate_summary"])
    roles = insights.get("roles") or []
    if not roles:
        st.info("Career roles are unavailable. Check the analysis messages below.")
        return
    for index, role in enumerate(roles, 1):
        with st.container(border=True):
            st.markdown(f"**{index}. {role['title']}**")
            st.metric("Resume fit", f"{role['best_score']:.1f} / 100")
            for reason in role.get("why_it_fits", []):
                st.write(reason)
            if role.get("note"):
                st.caption(role["note"])
            st.write("**Relevant skills in your resume:** " +
                     (", ".join(role.get("existing_skills", [])) or "None identified for this role."))


def render_skill_improvement(insights: dict, analysis_key: str) -> None:
    st.subheader("Skills to improve")
    st.write("Choose a skill to see its learning topics and a practice project.")
    roles = insights.get("roles") or []
    if not roles:
        st.info("Skills to improve will appear when career role analysis is available.")
        return
    selections = {}
    for role_index, role in enumerate(roles):
        st.markdown(f"**{role_index + 1}. {role['title']}**")
        gaps = role.get("gap_details") or []
        if not gaps:
            st.write("No learning suggestions were identified for this role.")
            continue
        for gap_index, gap in enumerate(gaps):
            skill = gap["skill"]
            selection = (analysis_key, role_index, skill)
            selections[selection] = (role["title"], skill)
            label = f"{skill}  ·  {'★' * gap['stars']}{'☆' * (5 - gap['stars'])}"
            if st.button(label, key=f"skill_{role_index}_{gap_index}", width="stretch"):
                st.session_state["selected_skill"] = selection
                cache = st.session_state.setdefault("skill_topic_cache", {})
                if selection not in cache:
                    try:
                        from resume_ai.skill_topics import generate_skill_topics
                        with st.spinner(f"Preparing topics for {skill}..."):
                            cache[selection] = generate_skill_topics(role["title"], skill)
                    except Exception:
                        logger.exception("Could not generate learning topics")
                        st.session_state["skill_topic_error"] = selection
                if selection in cache:
                    st.session_state.pop("skill_topic_error", None)
    selected = st.session_state.get("selected_skill")
    if selected in selections:
        _, skill = selections[selected]
        result = st.session_state.get("skill_topic_cache", {}).get(selected)
        if result:
            with st.container(border=True):
                st.write(f"**{len(result['topics'])} learning topics for {skill}**")
                for number, topic in enumerate(result["topics"], 1):
                    st.write(f"{number}. {topic}")
                st.write("**Practice project:** " + result["practice_project"])
        elif st.session_state.get("skill_topic_error") == selected:
            st.warning("Could not prepare these topics. Check Ollama and click the skill again to retry.")
    st.caption("Stars show learning priority. A skill missing from a resume may still be known.")

def render_relevant_jobs(insights: dict, ranking: dict) -> None:
    st.subheader("Relevant and recent job roles on Naukri")
    roles = insights.get("roles") or []
    if not roles:
        st.info("Job searches by role will appear when career role analysis is available.")
        return
    st.caption("Search Naukri for current jobs and sort by date there. Previous posts below come from the available dataset and may have closed.")
    for index, role in enumerate(roles, 1):
        title = role["title"]
        st.markdown(f"**{index}. {title}**")
        slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
        if slug:
            st.link_button(f"Search current {title} jobs on Naukri", f"https://www.naukri.com/{slug}-jobs", key=f"search_{index}")
    st.markdown("**Top three previous posts by resume skill match**")
    jobs = ranking.get("naukri_top_jobs", [])[:3]
    if not jobs:
        st.write("No previous Naukri posts matched the resume and recommended roles in the available dataset.")
        return
    for job_index, job in enumerate(jobs, 1):
        st.write(f"{job_index}. {job.get('job_title', 'Job')} — {job.get('company', '')} · {job.get('location', '')}")
        st.write(f"Resume skill match: **{job['skill_match_percentage']:.1f}%** "
                 f"({job['matched_skills']} of {job['total_required_skills']} listed skills)")
        st.caption("Posted: " + (job.get("posting_date") or "Date unavailable"))
        st.link_button("View previous post", job["job_url"], key=f"listing_{job_index}")


def render_career_assistant(report: dict | None) -> None:
    st.markdown('<div id="section-assistant"></div>', unsafe_allow_html=True)
    st.subheader("Career Assistant")
    st.write("Ask about your resume, career roles, skills to improve, or previous job posts.")
    if not report or report.get("status") not in ("done", "partial"):
        st.info("Upload or paste your resume to start a conversation.")
        return

    messages = st.session_state.setdefault("career_chat_messages", [])
    if messages and st.button("Clear conversation", key="clear_career_chat"):
        st.session_state["career_chat_messages"] = []
        st.session_state.pop("career_chat_failed", None)
        st.rerun()
    if not messages:
        st.caption("Try asking: Which skill should I learn first for my recommended role?")

    with st.container(border=True):
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        retry = False
        if st.session_state.get("career_chat_failed"):
            st.warning("The assistant could not respond. Check that Ollama and the model are running, then retry.")
            retry = st.button("Retry last question", key="retry_career_chat")

        prompt = st.chat_input("Ask your career assistant", key="career_chat_input", max_chars=1600)
        if prompt:
            messages.append({"role": "user", "content": prompt})
            st.session_state.pop("career_chat_failed", None)
            with st.chat_message("user"):
                st.markdown(prompt)
        if prompt or retry:
            try:
                from web_app.services.chat_service import answer_career_question
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        answer = answer_career_question(report, messages)
                    st.markdown(answer)
                messages.append({"role": "assistant", "content": answer})
                st.session_state.pop("career_chat_failed", None)
            except Exception:
                logger.exception("Career assistant could not respond")
                st.session_state["career_chat_failed"] = True
                st.rerun()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">🎯 AI Career Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">Web application &middot; Stage 4</div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-section-label">Navigate</div>', unsafe_allow_html=True)

    has_results = (st.session_state.get("analysis") or {}).get("status") in ("done", "partial")

    nav_items = [
        ("🏠", "Home", "#top", True),
        ("📄", "Add Resume", "#section-upload", False),
        ("🧩", "Analysis results", "#section-results" if has_results else None, False),
        ("💬", "Career Assistant", "#section-assistant", False),
    ]

    for icon, label, anchor, is_active in nav_items:
        if anchor:
            active_class = " active" if is_active else ""
            st.markdown(
                f'<a class="nav-item{active_class}" href="{anchor}">{icon}&nbsp;&nbsp;{label}</a>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="nav-item disabled">{icon}&nbsp;&nbsp;{label}'
                f'<span class="nav-soon">After analysis</span></div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------
st.markdown('<div class="main-title">AI Career Intelligence System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Turn your resume into personalized career intelligence.</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="accent-rule"></div>', unsafe_allow_html=True)


# ---------------------------------------------------------
# INPUT: UPLOAD OR PASTE
#
# A new input starts the full analysis automatically. Pasted text has
# no "finished" signal, so it needs one button press.
# ---------------------------------------------------------
st.markdown(
    '<div class="section-heading" id="section-upload">Add your resume</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="info-text" style="margin-bottom: 12px;">'
    "Upload a file or paste text. The analysis starts by itself."
    "</div>",
    unsafe_allow_html=True,
)

st.session_state.setdefault("uploader_nonce", 0)

tab_upload, tab_paste = st.tabs(["📎 Upload a file", "📝 Paste text"])

with tab_upload:
    uploaded_resume = st.file_uploader(
        "Choose your resume",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=False,
        help="PDF, DOCX, DOC, TXT, PNG, JPG or JPEG. Images use Tesseract or Windows OCR; DOC needs LibreOffice.",
        key=f"uploader_{st.session_state['uploader_nonce']}",
    )

    if uploaded_resume is None:
        # Forget the last upload so choosing the same file again works.
        st.session_state.pop("last_upload_fingerprint", None)
    else:
        upload_bytes = uploaded_resume.getvalue()
        fingerprint = hashlib.sha256(
            uploaded_resume.name.encode("utf-8") + b"\0" + upload_bytes
        ).hexdigest()

        # Only react to a NEW upload, so a paste submitted later is not overwritten.
        if st.session_state.get("last_upload_fingerprint") != fingerprint:
            st.session_state["last_upload_fingerprint"] = fingerprint
            if len(upload_bytes) > MAX_UPLOAD_BYTES:
                st.error(f"This file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
            else:
                st.session_state["active_input"] = {
                    "kind": uploaded_resume.name.rsplit(".", 1)[-1].lower(),
                    "name": uploaded_resume.name,
                    "data": upload_bytes,
                }

with tab_paste:
    with st.form("paste_form", clear_on_submit=False):
        pasted_text = st.text_area(
            "Paste your resume text",
            height=240,
            key=f"paste_{st.session_state['uploader_nonce']}",
            placeholder="Paste the full text of your resume here...",
        )
        paste_submitted = st.form_submit_button("Analyze pasted text", type="primary")

    if paste_submitted:
        if len(pasted_text.strip()) < MIN_TEXT_CHARS:
            st.warning("Please paste more of your resume (at least a few lines).")
        else:
            st.session_state["active_input"] = {
                "kind": "text",
                "name": "pasted_resume",
                "data": pasted_text.encode("utf-8"),
            }

active_input = st.session_state.get("active_input")

if active_input:
    info_col, reset_col = st.columns([4, 1])
    with info_col:
        size_kb = len(active_input["data"]) / 1024
        label = "Pasted text" if active_input["kind"] == "text" else active_input["name"]
        st.caption(f"Current input: **{label}** ({size_kb:.1f} KB)")
    with reset_col:
        if st.button("Start Over", width="stretch"):
            for state_key in ("active_input", "analysis", "last_upload_fingerprint", "selected_skill", "skill_topic_cache", "skill_topic_error", "career_chat_key", "career_chat_messages", "career_chat_failed"):
                st.session_state.pop(state_key, None)
            st.session_state["uploader_nonce"] += 1  # clears the file box
            st.rerun()


# ---------------------------------------------------------
# AUTOMATIC ANALYSIS (runs once per distinct input + version + settings)
# ---------------------------------------------------------
stored = None
if active_input:
    current_key = make_analysis_key(active_input["kind"], active_input["data"])
    if st.session_state.get("career_chat_key") != current_key:
        st.session_state["career_chat_key"] = current_key
        st.session_state["career_chat_messages"] = []
        st.session_state.pop("career_chat_failed", None)
    stored = st.session_state.get("analysis")

    if stored is None or stored.get("key") != current_key:
        run_pipeline(active_input, current_key)
        stored = st.session_state.get("analysis")

    if stored and stored.get("status") == "error":
        st.error(f"Analysis failed: {stored.get('error', 'Unknown error')}")
        if st.button("Try again"):
            st.session_state.pop("analysis", None)
            st.rerun()

    elif stored and stored.get("status") in ("done", "partial"):
        st.markdown('<div id="section-results"></div>', unsafe_allow_html=True)
        fit_tab, improvement_tab, jobs_tab = st.tabs(["Resume fit", "Skills to improve", "Relevant jobs"])
        with fit_tab:
            render_skills(stored["profile"])
            render_role_fit(stored["insights"])
        with improvement_tab:
            render_skill_improvement(stored["insights"], stored["key"])
        with jobs_tab:
            render_relevant_jobs(stored["insights"], stored["ranking"])
        for message in stored.get("warnings", []) + stored["profile"].get("warnings", []):
            st.warning(message)
        if stored["status"] == "partial" and st.button("Retry unavailable analysis"):
            st.session_state.pop("analysis", None)
            st.rerun()
        with st.expander("Extracted text and experience"):
            st.write(f"Experience: {stored['profile']['experience_years']:.1f} years (overlapping dates counted once)")
            st.write(", ".join(stored["profile"].get("experience_roles", [])))
            st.text(stored["profile"]["resume_text"])



render_career_assistant(stored)


# ---------------------------------------------------------
# WORKFLOW
# ---------------------------------------------------------
st.write("")
st.markdown('<div class="section-heading">How the system works</div>', unsafe_allow_html=True)

workflow = [
    ("1", "Add Resume", "Upload a PDF, DOCX, DOC, TXT, PNG or JPG, or paste text."),
    ("2", "Resume Analysis", "Extract skills and experience."),
    ("3", "Career roles", "Ollama suggests distinct roles; Python checks resume evidence."),
    ("4", "Relevant jobs", "Find role-based job posts and search Naukri."),
    ("5", "Career Insights", "See top roles, skill gaps and a roadmap."),
]

stage_html = ""
for number, title, description in workflow:
    stage_html += f"""
        <div class="stage-row">
            <div class="stage-number">{number}</div>
            <div class="stage-body">
                <div class="stage-title">{title}</div>
                <div class="stage-text">{description}</div>
            </div>
        </div>
    """
st.markdown(stage_html, unsafe_allow_html=True)

st.write("")


