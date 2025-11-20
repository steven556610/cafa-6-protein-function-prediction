# Protein Function Prediction API

FastAPI application for predicting protein functions using a Transformer model trained on CAFA-6 dataset.

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build and run manually
docker build -t protein-api .
docker run --gpus all -p 8000:8000 protein-api
```

### Option 2: Local Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
python app.py
```

## 📚 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

### Single Sequence Prediction
```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
  "threshold": 0.5,
  "top_k": 10
}
```

### Batch Prediction
```bash
POST http://localhost:8000/predict/batch
Content-Type: application/json

{
  "sequences": [
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
  ],
  "threshold": 0.5,
  "top_k": 10,
  "batch_size": 16
}
```

### FASTA File Prediction
```bash
POST http://localhost:8000/predict/fasta
Content-Type: multipart/form-data

file: <upload FASTA file>
threshold: 0.5
top_k: 10
batch_size: 16
```

## 🧪 Example Usage

### Using Python requests
```python
import requests

# Single prediction
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        "threshold": 0.5,
        "top_k": 10
    }
)
print(response.json())

# FASTA file prediction
with open("Test/testsuperset.fasta", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict/fasta",
        files={"file": f},
        params={"threshold": 0.5, "top_k": 10, "batch_size": 16}
    )
    
# Save predictions
with open("predictions.tsv", "wb") as f:
    f.write(response.content)
```

### Using curl
```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "sequence": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
    "threshold": 0.5,
    "top_k": 10
  }'

# FASTA file prediction
curl -X POST "http://localhost:8000/predict/fasta" \
  -F "file=@Test/testsuperset.fasta" \
  -F "threshold=0.5" \
  -F "top_k=10" \
  -F "batch_size=16" \
  -o predictions.tsv
```

## 🏗️ Project Structure

```
.
├── app.py                      # FastAPI application
├── model.py                    # Transformer model architecture
├── inference.py                # Inference wrapper
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker configuration
├── docker-compose.yml          # Docker Compose configuration
├── .dockerignore              # Docker ignore file
├── best_transformer_model.pt   # Trained model weights
├── run.ipynb                   # Training notebook
└── Test/                       # Test dataset
    └── testsuperset.fasta
```

## 🔧 Configuration

### Environment Variables

- `MODEL_PATH`: Path to model weights (default: `best_transformer_model.pt`)
- `GO_TERMS_PATH`: Path to GO terms mapping pickle file (optional)
- `DEVICE`: Device for inference (`cuda` or `cpu`, auto-detected if not set)

### Docker GPU Support

Ensure you have:
1. NVIDIA GPU with CUDA support
2. NVIDIA Docker runtime installed
3. Docker Compose with GPU support

```bash
# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

## 📊 Model Information

- **Architecture**: Transformer Encoder
- **Parameters**: ~10-15M
- **Input**: Protein sequences (amino acids)
- **Output**: GO term predictions with confidence scores
- **Max Sequence Length**: 512 amino acids
- **GPU Memory**: ~2-3GB (GTX 1650 compatible)

## 🐛 Troubleshooting

### Out of Memory Error
If you encounter CUDA OOM errors on GTX 1650:
- Reduce `batch_size` parameter (try 8 or 4)
- Use CPU inference by setting `DEVICE=cpu`

### Model Not Found
Ensure `best_transformer_model.pt` exists in the project directory.

### Port Already in Use
Change the port mapping in `docker-compose.yml`:
```yaml
ports:
  - "8080:8000"  # Use port 8080 instead
```

## 📖 API Documentation

Interactive API documentation is available at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 📝 License

This project is for the CAFA-6 protein function prediction competition.
"# cafa-6-protein-function-prediction" 
