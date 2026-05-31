#!/bin/bash
set -e

# Load .env if it exists
if [ -f ".env" ]; then
  export $(grep -v '^#' .env | xargs)
else
  echo "No .env file found. Copy .env.example to .env and fill in your API keys."
  exit 1
fi

# Check required keys
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "Error: ANTHROPIC_API_KEY is not set in .env"
  exit 1
fi
if [ -z "$TINKER_API_KEY" ]; then
  echo "Warning: TINKER_API_KEY is not set — Tinker training will fail."
fi

# Activate venv
if [ -d ".venv" ]; then
  VENV_DIR=".venv"
elif [ -d "venv" ]; then
  VENV_DIR="venv"
else
  echo "No virtualenv found. Create .venv or run ./setup.sh."
  exit 1
fi
source "$VENV_DIR/bin/activate"

echo "Starting backend on http://localhost:8000 ..."
uvicorn src.server.app:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

echo "Starting frontend on http://localhost:5173 ..."
cd ml-agent-frontend && npm run dev &
FRONTEND_PID=$!

echo ""
echo "ML Agent is running:"
echo "  Frontend: http://localhost:5173"
echo "  Backend:  http://localhost:8000"
echo ""
echo "Press Ctrl+C to stop."

# Cleanup both processes on exit
trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" SIGINT SIGTERM
wait
