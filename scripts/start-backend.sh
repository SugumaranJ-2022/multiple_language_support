#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi

exec ./backend/.venv/bin/uvicorn app.main:app --app-dir backend --host "${BACKEND_HOST:-127.0.0.1}" --port "${BACKEND_PORT:-8000}"
