#!/bin/bash

# ============================================================
# Pakistan PII Privacy Pipeline - Main App Launcher
# ============================================================

echo "🚀 Starting Pakistan PII Privacy Pipeline..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "❌ Python is not installed. Please install Python 3.8 or higher."
    exit 1
fi

# Set Python command
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
else
    PYTHON_CMD="python"
fi

echo "✓ Python found: $($PYTHON_CMD --version)"
echo ""

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    $PYTHON_CMD -m venv venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "📥 Installing dependencies..."
$PYTHON_CMD -m pip install --quiet --upgrade pip
$PYTHON_CMD -m pip install --quiet gradio transformers datasets torch presidio-analyzer presidio-anonymizer spacy scikit-learn seqeval

# Check if CUDA is available
echo ""
echo "🔍 Checking for GPU support..."
$PYTHON_CMD -c "import torch; print('✓ GPU available' if torch.cuda.is_available() else '⚠️  GPU not available (CPU only)')"

# Create necessary directories
mkdir -p saved_models
mkdir -p results
mkdir -p logs

echo ""
echo "============================================================"
echo "✅ Setup complete!"
echo ""
echo "🌐 App will open at: http://localhost:7860"
echo ""
echo "📝 Features:"
echo "   - Dual-mode PII detection (Standard gates or Ollama)"
echo "   - Real-time masking"
echo "   - Entity vault storage"
echo "   - LLM response generation"
echo "   - English, Roman Urdu & Native Urdu support"
echo ""
echo "💾 Models and logs saved to: ./saved_models/ and ./logs/"
echo "============================================================"
echo ""

# Run the app
echo "🎬 Launching main pipeline app..."
echo ""

$PYTHON_CMD app.py

# Deactivate virtual environment on exit
deactivate
