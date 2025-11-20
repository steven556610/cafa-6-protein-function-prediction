#!/bin/bash

# Quick Start Script for Protein Function Prediction API

echo "=========================================="
echo "Protein Function Prediction API"
echo "Quick Start Guide"
echo "=========================================="
echo ""

# Check if Docker is installed
if command -v docker &> /dev/null; then
    echo "✓ Docker found"
    
    echo ""
    echo "Option 1: Run with Docker Compose (Recommended)"
    echo "----------------------------------------------"
    echo "docker-compose up --build"
    echo ""
    echo "Option 2: Run with Docker manually"
    echo "-----------------------------------"
    echo "docker build -t protein-api ."
    echo "docker run --gpus all -p 8000:8000 protein-api"
    echo ""
else
    echo "⚠ Docker not found"
fi

# Check if Python is installed
if command -v python &> /dev/null || command -v python3 &> /dev/null; then
    echo "✓ Python found"
    
    echo ""
    echo "Option 3: Run locally"
    echo "---------------------"
    echo "pip install -r requirements.txt"
    echo "python app.py"
    echo ""
else
    echo "⚠ Python not found"
fi

echo ""
echo "After starting the API:"
echo "-----------------------"
echo "• API Documentation: http://localhost:8000/docs"
echo "• Health Check: http://localhost:8000/health"
echo "• Test API: python test_api.py"
echo ""

echo "Predict Test Dataset:"
echo "---------------------"
echo "curl -X POST http://localhost:8000/predict/fasta \\"
echo "  -F 'file=@Test/testsuperset.fasta' \\"
echo "  -F 'threshold=0.5' \\"
echo "  -F 'top_k=10' \\"
echo "  -o predictions.tsv"
echo ""

echo "=========================================="
