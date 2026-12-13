# Stage 1: Build React/Vite frontend
FROM node:20-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Lightweight Python runtime (CPU-only)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LEAFGUARD_DEVICE=cpu

WORKDIR /app
RUN useradd --create-home --shell /bin/bash appuser

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY backend/ ./backend/
COPY leafguard_sdk/ ./leafguard_sdk/
COPY ml/__init__.py ml/model.py ./ml/
COPY configs/ ./configs/
COPY artifacts/leafguard_mv3small.pt artifacts/manifest.json ./artifacts/
COPY reports/evaluation_report.json ./reports/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')" || exit 1

CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
