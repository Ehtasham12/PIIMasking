#!/bin/bash
set -e

echo "=========================================="
echo "PII Privacy Pipeline - Docker Startup"
echo "=========================================="

# Start Ollama in the background
echo "[1/4] Starting Ollama service..."
ollama serve &
OLLAMA_PID=$!
sleep 3

# Wait for Ollama to be ready
echo "[2/4] Waiting for Ollama API to be ready..."
max_attempts=30
attempt=0
while [ $attempt -lt $max_attempts ]; do
    if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "✓ Ollama API is ready"
        break
    fi
    echo "  Attempt $((attempt + 1))/$max_attempts - waiting..."
    sleep 2
    attempt=$((attempt + 1))
done

if [ $attempt -eq $max_attempts ]; then
    echo "✗ Ollama API failed to start"
    kill $OLLAMA_PID 2>/dev/null || true
    exit 1
fi

# Pull Qwen model
echo "[3/4] Pulling qwen2.5:1.5b model (may take a few minutes on first run)..."
ollama pull qwen2.5:1.5b

# Start Gradio app
echo "[4/4] Starting PII Privacy Pipeline on port 7860..."
python /app/run_app.py
