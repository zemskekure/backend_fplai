#!/bin/bash
# Super Simple Training Script
# Just run: ./train_simple.sh

echo "🚀 FPL Neural Network - Simple Training"
echo "========================================"
echo ""

# Check if we're in the right directory
if [ ! -f "train_model.py" ]; then
    echo "❌ Error: train_model.py not found"
    echo "   Make sure you're in the backend folder"
    exit 1
fi

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment (first time only)..."
    python3 -m venv venv
fi

# Activate venv
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
if ! python -c "import tensorflow" 2>/dev/null; then
    echo "📦 Installing dependencies (this takes a few minutes)..."
    pip install tensorflow numpy pandas scikit-learn -q
else
    echo "✅ Dependencies already installed"
fi

# Check if data exists
if [ ! -f "data/historical_fpl_data.csv" ]; then
    echo ""
    echo "⚠️  No data file found!"
    echo "   Please put your CSV file here:"
    echo "   backend/data/historical_fpl_data.csv"
    echo ""
    echo "   Creating data folder..."
    mkdir -p data
    echo ""
    read -p "Press Enter after you've copied your CSV file to data/historical_fpl_data.csv, or Ctrl+C to cancel..."
fi

# Train the model
echo ""
echo "🚀 Starting training..."
echo "   This will take 5-10 minutes..."
echo ""
python train_model.py

echo ""
echo "✅ Training complete!"
echo ""
echo "Next: Start the API with: python api.py"

