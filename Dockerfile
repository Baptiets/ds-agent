FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DS_AGENT_OUTPUT_DIR=/app/outputs \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY pyproject.toml README.md ./
COPY ds_agent ./ds_agent
RUN pip install .

# Utilisateur non-root : le code pandas écrit par le LLM s'exécute ici, on limite les droits.
RUN useradd --create-home agent && mkdir -p /app/outputs && chown agent /app/outputs
USER agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "ds_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
