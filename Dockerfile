# One image for the API, the Streamlit app and the one-off scripts (see docker-compose.yml).
#   docker compose --profile app up -d --build
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Tesseract for OCR of scanned PDFs; libgomp for onnxruntime (the PDF layout model).
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# The web app's pre-load page (tab title, favicon, link previews) says CiteWise, not Streamlit.
RUN python -m scripts.brand_ui
# Run as an unprivileged user. data/ and artifacts/ are normally bind-mounted from the host.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data artifacts \
    && chown -R app:app data artifacts
USER app

EXPOSE 8010 8501
# One worker: rate limits, chat turn slots and the ingestion job worker live in the process.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
