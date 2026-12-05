#!/usr/bin/env bash
set -euo pipefail

echo "=== LinguaVoice AI Setup (Linux/macOS) ==="

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

if [ ! -d "backend/.venv" ]; then
  python3 -m venv backend/.venv
fi

backend/.venv/bin/python -m pip install -r backend/requirements.txt -r backend/requirements-dev.txt

(cd frontend && npm install)

echo "Setup complete!"
echo "Start backend: cd backend && .venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
echo "Start frontend: cd frontend && npm run dev"
