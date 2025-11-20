"""
FastAPI application for protein function prediction
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import uvicorn
import tempfile
import os
from pathlib import Path
import pandas as pd

from inference import ProteinFunctionPredictor

# Initialize FastAPI app
app = FastAPI(
    title="Protein Function Prediction API",
    description="API for predicting protein functions using Transformer model",
    version="1.0.0"
)

# Global predictor instance
predictor = None


class PredictionRequest(BaseModel):
    """Request model for single sequence prediction"""
    sequence: str = Field(..., description="Protein sequence (amino acids)")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Confidence threshold")
    top_k: Optional[int] = Field(10, ge=1, description="Return top k predictions")


class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction"""
    sequences: List[str] = Field(..., description="List of protein sequences")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Confidence threshold")
    top_k: Optional[int] = Field(10, ge=1, description="Return top k predictions")
    batch_size: int = Field(16, ge=1, le=64, description="Batch size for inference")


class GOTermPrediction(BaseModel):
    """Single GO term prediction"""
    go_term: str
    confidence: float


class PredictionResponse(BaseModel):
    """Response model for predictions"""
    sequence: str
    sequence_length: int
    predictions: List[GOTermPrediction]
    num_predictions: int


@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    global predictor
    
    model_path = os.getenv("MODEL_PATH", "best_transformer_model.pt")
    go_terms_path = os.getenv("GO_TERMS_PATH", None)
    device = os.getenv("DEVICE", None)
    
    print(f"Loading model from: {model_path}")
    predictor = ProteinFunctionPredictor(
        model_path=model_path,
        go_terms_path=go_terms_path,
        device=device
    )
    print("Model loaded successfully!")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Protein Function Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "predict_fasta": "/predict/fasta",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": predictor.device,
        "num_go_terms": predictor.num_labels
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(request: PredictionRequest):
    """
    Predict GO terms for a single protein sequence
    
    Args:
        request: Prediction request with sequence and parameters
        
    Returns:
        Prediction results with GO terms and confidences
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = predictor.predict(
            sequences=[request.sequence],
            threshold=request.threshold,
            top_k=request.top_k
        )
        return results[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict GO terms for multiple protein sequences
    
    Args:
        request: Batch prediction request
        
    Returns:
        List of prediction results
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if len(request.sequences) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Too many sequences. Maximum 1000 sequences per request."
        )
    
    try:
        results = predictor.predict_batch(
            sequences=request.sequences,
            batch_size=request.batch_size,
            threshold=request.threshold,
            top_k=request.top_k
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/predict/fasta")
async def predict_fasta(
    file: UploadFile = File(...),
    threshold: float = 0.5,
    top_k: int = 10,
    batch_size: int = 16
):
    """
    Predict GO terms for sequences in a FASTA file
    
    Args:
        file: FASTA file upload
        threshold: Confidence threshold
        top_k: Return top k predictions
        batch_size: Batch size for inference
        
    Returns:
        TSV file with predictions
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.filename.endswith(('.fasta', '.fa', '.faa')):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a FASTA file (.fasta, .fa, or .faa)"
        )
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.fasta') as tmp_input:
            content = await file.read()
            tmp_input.write(content)
            tmp_input_path = tmp_input.name
        
        # Create temporary output file
        tmp_output_path = tempfile.mktemp(suffix='.tsv')
        
        # Run prediction
        df = predictor.predict_fasta(
            fasta_path=tmp_input_path,
            output_path=tmp_output_path,
            batch_size=batch_size,
            threshold=threshold,
            top_k=top_k
        )
        
        # Clean up input file
        os.unlink(tmp_input_path)
        
        # Return output file
        return FileResponse(
            path=tmp_output_path,
            media_type='text/tab-separated-values',
            filename=f"predictions_{file.filename.replace('.fasta', '.tsv')}",
            background=BackgroundTasks().add_task(os.unlink, tmp_output_path)
        )
        
    except Exception as e:
        # Clean up on error
        if 'tmp_input_path' in locals() and os.path.exists(tmp_input_path):
            os.unlink(tmp_input_path)
        if 'tmp_output_path' in locals() and os.path.exists(tmp_output_path):
            os.unlink(tmp_output_path)
        raise HTTPException(status_code=500, detail=f"FASTA prediction failed: {str(e)}")


@app.get("/example")
async def get_example():
    """Get example request for testing"""
    return {
        "single_prediction": {
            "endpoint": "/predict",
            "method": "POST",
            "example": {
                "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
                "threshold": 0.5,
                "top_k": 10
            }
        },
        "batch_prediction": {
            "endpoint": "/predict/batch",
            "method": "POST",
            "example": {
                "sequences": [
                    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
                    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
                ],
                "threshold": 0.5,
                "top_k": 10,
                "batch_size": 16
            }
        },
        "fasta_prediction": {
            "endpoint": "/predict/fasta",
            "method": "POST",
            "description": "Upload a FASTA file with form-data",
            "parameters": {
                "file": "FASTA file",
                "threshold": 0.5,
                "top_k": 10,
                "batch_size": 16
            }
        }
    }


if __name__ == "__main__":
    # Run with: python app.py
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
