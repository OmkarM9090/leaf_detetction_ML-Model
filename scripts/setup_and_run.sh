#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TRAIN=0
PORT=8000
for arg in "$@"; do
  case "$arg" in
    --train) TRAIN=1 ;;
    --port=*) PORT="${arg#*=}" ;;
  esac
done

echo "=== LeafGuard AI Setup & Launcher ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is not installed. Please install Python 3.11+." >&2
  exit 1
fi
if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is not installed. Please install Node.js LTS from https://nodejs.org/." >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[1/4] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
else
  echo "[1/4] Found existing .venv."
fi

VENV_PY="$ROOT/.venv/bin/python"

if [ "$TRAIN" -eq 1 ]; then
  echo "[2/4] Installing full training & runtime dependencies..."
  "$VENV_PY" -m pip install -r requirements.txt
else
  if ! "$VENV_PY" -c "import torch, torchvision, fastapi, uvicorn, PIL" >/dev/null 2>&1; then
    echo "[2/4] Installing runtime dependencies..."
    "$VENV_PY" -m pip install -r requirements-runtime.txt
  else
    echo "[2/4] Runtime Python dependencies already installed."
  fi
fi

if [ ! -f "frontend/dist/index.html" ]; then
  echo "[3/4] Installing frontend packages and building UI..."
  (cd frontend && npm install && npm run build)
else
  echo "[3/4] Frontend build already exists (frontend/dist)."
fi

if [ "$TRAIN" -eq 1 ]; then
  echo "[4/4] Running data preparation, training, calibration, and evaluation..."
  "$VENV_PY" -m ml.prepare_data
  "$VENV_PY" -m ml.train
  "$VENV_PY" -m ml.calibrate
  "$VENV_PY" -m ml.evaluate --device cpu
elif [ ! -f "artifacts/leafguard_mv3small.pt" ]; then
  echo "WARNING: Trained model artifact not found at artifacts/leafguard_mv3small.pt."
  echo "Run './scripts/setup_and_run.sh --train' or use notebooks/train_colab.ipynb."
else
  echo "[4/4] Found trained model artifact: artifacts/leafguard_mv3small.pt"
fi

echo ""
echo "Starting LeafGuard AI at http://127.0.0.1:$PORT (Press Ctrl+C to stop)"
exec "$VENV_PY" -m uvicorn backend.app.main:app --host 127.0.0.1 --port "$PORT"
