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
    from resume_ai.role_recommender_ai import start_model_warmup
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
ANALYSIS_VERSION = "3.4-ollama-resume-assistant"

THEMES = {
    "Studio": ("studio", "An ivory resume and brass pen on a warm clay desk"),
    "Midnight": ("midnight", "A resume on dark glass beside two mint light trails"),
    "Botanical": ("botanical", "A cream resume and sage notebook beside an olive sprig"),
}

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
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="auto",
)

st.html(Path(__file__).with_name("styles.css"))


# ---------------------------------------------------------
# SMALL RENDER HELPERS
# ---------------------------------------------------------

def esc(value) -> str:
    """Escape text that comes from a resume or database before putting it in HTML."""
    return html.escape(str(value), quote=True)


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

        def show_profile(profile):
            st.write(f"**Experience found:** {profile['experience_years']:.1f} years")
            skills = skill_names(profile.get("unique_skills"))
            if skills:
                st.write("**Extracted skills:** " + ", ".join(skills[:12]))

        def show_roles(roles):
            st.write("**Suggested roles:** " + ", ".join(role["role_title"] for role in roles))

        try:
            report = analyze_resume(active_input, progress=update, profile_ready=show_profile, roles_ready=show_roles)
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
    st.subheader("Your existing skills", anchor="section-skills")

    unique = skill_names(profile.get("unique_skills"))
    mapped = {s.lower() for s in skill_names(profile.get("mapped_skills"))}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique skills", len(unique), border=True)
    c2.metric("Technical skills", len(profile.get("technical_skills") or []), border=True)
    c3.metric("Experience skills", len(profile.get("experience_skills") or []), border=True)
    c4.metric("Catalog matches", len(mapped), border=True)
    st.write(f"**Candidate:** {profile.get('candidate_name', 'Unknown')}")

    if unique:
        chips = "".join(
            f'<span class="skill-chip{" mapped" if s.lower() in mapped else ""}">{esc(s)}</span>'
            for s in unique
        )
        st.html(f'<div class="skill-list">{chips}</div>')
        st.caption("Check marks indicate skills matched to the skill catalog.")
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
        with st.container(border=True, key=f"career-role-{index}"):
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
    st.subheader("Relevant jobs on Naukri")
    roles = insights.get("roles") or []
    if roles:
        st.caption("Search Naukri for current jobs and sort by date there.")
        for index, role in enumerate(roles, 1):
            title = role["title"]
            st.markdown(f"**{index}. {title}**")
            slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
            if slug:
                st.link_button(f"Search current {title} jobs on Naukri", f"https://www.naukri.com/{slug}-jobs", key=f"search_{index}")
    else:
        st.info("Job searches by role will appear when career role analysis is available.")
    if not ranking.get("source"):
        st.caption("Historical job listings are unavailable without a job data source.")
        return
    jobs = ranking.get("naukri_top_jobs", [])[:3]
    if not jobs:
        target = "the resume and recommended roles" if roles else "the resume skills"
        st.write(f"No previous Naukri posts matched {target} in the available dataset.")
        return
    st.markdown("**Top previous posts by resume skill match**")
    st.caption("Previous posts come from the available dataset and may have closed.")
    for job_index, job in enumerate(jobs, 1):
        st.write(f"{job_index}. {job.get('job_title', 'Job')} — {job.get('company', '')} · {job.get('location', '')}")
        st.write(f"Resume skill match: **{job['skill_match_percentage']:.1f}%** "
                 f"({job['matched_skills']} of {job['total_required_skills']} listed skills)")
        st.caption("Posted: " + (job.get("posting_date") or "Date unavailable"))
        st.link_button("View previous post", job["job_url"], key=f"listing_{job_index}")


def render_career_assistant(report: dict | None) -> None:
    st.header("Career Assistant", anchor="section-assistant")
    st.write("Ask about your experience, projects, education, certifications, or recommended roles and learning steps.")
    if not report or report.get("status") not in ("done", "partial"):
        st.info("Upload or paste your resume to start a conversation.")
        return

    messages = st.session_state.setdefault("career_chat_messages", [])
    if messages and st.button("Clear conversation", key="clear_career_chat"):
        st.session_state["career_chat_messages"] = []
        st.session_state.pop("career_chat_failed", None)
        st.rerun()
    if not messages:
        st.caption("Try asking which projects support a recommended role, or what your resume says about a certification.")

    with st.container(border=True, key="career-conversation"):
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        retry = False
        if st.session_state.get("career_chat_failed"):
            st.warning("The assistant could not respond. Check that Ollama and the model are running, then retry.")
            retry = st.button("Retry last question", key="retry_career_chat")

        prompt = st.chat_input("Ask about your resume", key="career_chat_input", max_chars=1600, submit_mode="disable")
        if prompt:
            messages.append({"role": "user", "content": prompt})
            st.session_state.pop("career_chat_failed", None)
            with st.chat_message("user"):
                st.markdown(prompt)
        if prompt or retry:
            try:
                from web_app.services.chat_service import stream_career_answer
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        answer = st.write_stream(stream_career_answer(report, messages))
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
    has_results = (st.session_state.get("analysis") or {}).get("status") in ("done", "partial")
    results_link = '<a href="#section-results">Analysis results</a>' if has_results else ''
    st.html(f"""
        <a class="career-brand" href="#top">AI Career<br>Intelligence</a>
        <nav class="career-nav" aria-label="Workspace">
            <a href="#top">Overview</a>
            <a href="#section-upload">Add resume</a>
            {results_link}
            <a href="#section-assistant">Career Assistant</a>
        </nav>
    """)
    theme = st.selectbox("Theme", list(THEMES), key="career_theme")


# ---------------------------------------------------------
# MAIN HEADER
# ---------------------------------------------------------
theme_slug, image_alt = THEMES[theme]
base_path = st.get_option("server.baseUrlPath").strip("/")
static_path = f"/{base_path}/app/static" if base_path else "/app/static"
st.html(f"""
    <section class="career-hero career-theme-{theme_slug}" id="top" aria-labelledby="career-title">
        <div class="career-hero-copy">
            <h1 id="career-title">Find roles that fit your resume.</h1>
            <p>See where your experience fits, which skills to build, and what your resume says about your work.</p>
            <a class="career-action" href="#section-upload">Add your resume <span aria-hidden="true">→</span></a>
        </div>
        <div class="career-hero-media">
            <img src="{esc(static_path)}/{theme_slug}.webp" alt="{esc(image_alt)}"
                 width="1200" height="900" fetchpriority="high">
        </div>
    </section>
""")


# ---------------------------------------------------------
# INPUT: UPLOAD OR PASTE
#
# A new input starts the full analysis automatically. Pasted text has
# no "finished" signal, so it needs one button press.
# ---------------------------------------------------------
st.session_state.setdefault("uploader_nonce", 0)

with st.container(border=True, key="career-upload"):
    st.header("Add your resume", anchor="section-upload")
    st.caption("Upload a file to start automatically, or paste your resume text.")
    tab_upload, tab_paste = st.tabs(["Upload a file", "Paste text"])

with tab_upload:
    uploaded_resume = st.file_uploader(
        "Choose your resume",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=False,
        help="PDF, DOCX, DOC, TXT, PNG, JPG or JPEG. Images use Tesseract or Windows OCR; DOC needs LibreOffice.",
        label_visibility="collapsed",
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
        st.header("Analysis results", anchor="section-results")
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
else:
    start_model_warmup()



render_career_assistant(stored)
