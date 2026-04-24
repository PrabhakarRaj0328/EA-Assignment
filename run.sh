#!/bin/bash
set -e

echo "🚀 Starting RAG Technical Documentation Assistant..."

# Activate venv if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check .env
if [ ! -f .env ]; then
    echo "⚠️  .env not found. Copying from .env.example..."
    cp .env.example .env
    echo "Please edit .env and add your GROQ_API_KEY before running again."
    exit 1
fi

# Run
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
