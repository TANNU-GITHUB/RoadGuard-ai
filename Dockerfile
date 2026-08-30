FROM python:3.11-slim

LABEL org.opencontainers.image.title="RoadGuard-AI"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV VIDEO_SOURCE=8698-213454544.mp4
ENV DATABASE_PATH=/app/data/roadguard.db
ENV EVIDENCE_DIR=/app/evidence
ENV OCR_ENGINE=paddleocr

RUN mkdir -p /app/data /app/evidence

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
