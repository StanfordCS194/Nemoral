# ── Stage 1: Build the React frontend ────────────────────────────────────────
FROM node:20-slim AS frontend-builder

WORKDIR /app/ml-agent-frontend
COPY ml-agent-frontend/package*.json ./
RUN npm install
COPY ml-agent-frontend/ ./
RUN npm run build

# ── Stage 2: Python backend + serve frontend ─────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY configs/ ./configs/
COPY autoresearch/ ./autoresearch/

# Copy built frontend into FastAPI static files directory
COPY --from=frontend-builder /app/ml-agent-frontend/dist ./static/

# Serve frontend from FastAPI
RUN mkdir -p outputs/api-runs

EXPOSE 8000

CMD ["uvicorn", "src.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
