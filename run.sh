#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate

echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

cd backend

if [ ! -f "model/classifier.joblib" ]; then
  echo "Training Layer 2 classifier (first run only)..."
  python train_classifier.py
fi

if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo ""
  echo "NOTE: ANTHROPIC_API_KEY is not set. Layer 3 (LLM judge) will pass-through"
  echo "everything instead of actually judging. To enable it, run:"
  echo "  export ANTHROPIC_API_KEY=sk-ant-..."
  echo "before running this script again."
  echo ""
fi

echo "Starting server at http://localhost:8000"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
