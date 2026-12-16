FROM python:3.14-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CAREER_SEMANTIC_ENABLED=0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libreoffice-writer-nogui poppler-utils tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-web.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-web.txt \
    && useradd --create-home --uid 10001 career

COPY *.py ./
COPY resume_ai ./resume_ai
COPY web_app ./web_app
COPY .streamlit/config.toml ./.streamlit/config.toml

USER career
CMD ["sh", "-c", "exec python -m streamlit run web_app/app.py --server.address=0.0.0.0 --server.port=\"${PORT:-8501}\" --server.headless=true"]
