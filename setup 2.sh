#!/bin/bash
set -e

echo "Setting up ML Agent demo..."

# Python venv
if [ -d ".venv" ]; then
  VENV_DIR=".venv"
elif [ -d "venv" ]; then
  VENV_DIR="venv"
else
  echo "Creating Python venv..."
  python3 -m venv .venv
  VENV_DIR=".venv"
fi

echo "Installing Python dependencies..."
source "$VENV_DIR/bin/activate"
pip install --upgrade pip -q
pip install -r requirements.txt -q

# Frontend
echo "Installing frontend dependencies..."
cd ml-agent-frontend && npm install --silent && cd ..

echo ""
echo "Setup complete. Copy .env.example to .env and fill in your API keys:"
echo "  cp .env.example .env"
echo ""
echo "Then run: ./start.sh"
