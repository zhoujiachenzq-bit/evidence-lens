FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EVIDENCE_LENS_DB=/data/evidence_lens.db \
    EVIDENCE_LENS_MODEL_CACHE=/app/backend/.model-cache

WORKDIR /app/backend

COPY backend/requirements.txt backend/requirements-semantic.txt ./
RUN pip install --no-cache-dir -r requirements-semantic.txt \
    && addgroup --system evidence \
    && adduser --system --ingroup evidence evidence \
    && mkdir -p /data /app/backend/.model-cache \
    && chown -R evidence:evidence /data /app

COPY --chown=evidence:evidence backend/ ./

USER evidence
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
