# ── Backend Dockerfile ────────────────────────────────────────────────────────
FROM python:3.12-slim

WORKDIR /app

# System deps for psycopg binary
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && rm -rf /var/lib/apt/lists/*

# Copy and install Python deps
COPY pyproject.toml ./
COPY ingestion_agent/ ingestion_agent/

RUN pip install --no-cache-dir -e ".[api]"

# Create uploads directory
RUN mkdir -p /app/uploads

ENV UPLOAD_DIR=/app/uploads

EXPOSE 8080

CMD ["uvicorn", "ingestion_agent.server.api:app", "--host", "0.0.0.0", "--port", "8080"]
