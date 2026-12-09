# RECON container: Gradio UI by default, or the HTTP API (see README).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0

WORKDIR /app

# CPU-only torch keeps the image far smaller than the default CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt requirements-app.txt ./
RUN pip install -r requirements-app.txt uvicorn

COPY . .
# Download the embedding model at build time so the first query is not slow.
RUN python preload.py

RUN useradd --create-home --uid 1000 recon && mkdir -p data && chown -R recon /app
USER recon

EXPOSE 7860 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/')" || exit 1
CMD ["python", "app.py"]
