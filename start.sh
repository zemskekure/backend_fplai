#!/bin/bash
# Quick start script for FPL Neural Network API

echo "🚀 Starting FPL Neural Network API..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check if dependencies are installed
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

echo "📦 Activating virtual environment..."
source venv/bin/activate

echo "📦 Installing dependencies..."
pip install -r requirements.txt --quiet

echo ""
echo "✅ Starting API server..."
echo "📡 API will be available at http://localhost:5000"
echo ""

python api.py

