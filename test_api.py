"""
Example script to test the API with the test dataset
"""

import requests
import time
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}\n")
    return response.status_code == 200

def test_single_prediction():
    """Test single sequence prediction"""
    print("Testing single prediction...")
    
    # Example protein sequence
    sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    
    response = requests.post(
        f"{BASE_URL}/predict",
        json={
            "sequence": sequence,
            "threshold": 0.5,
            "top_k": 10
        }
    )
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Sequence length: {result['sequence_length']}")
        print(f"Number of predictions: {result['num_predictions']}")
        print(f"Top predictions:")
        for pred in result['predictions'][:5]:
            print(f"  {pred['go_term']}: {pred['confidence']:.4f}")
    else:
        print(f"Error: {response.text}")
    print()

def test_batch_prediction():
    """Test batch prediction"""
    print("Testing batch prediction...")
    
    sequences = [
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
        "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
    ]
    
    response = requests.post(
        f"{BASE_URL}/predict/batch",
        json={
            "sequences": sequences,
            "threshold": 0.5,
            "top_k": 10,
            "batch_size": 16
        }
    )
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        results = response.json()
        print(f"Processed {len(results)} sequences")
        for i, result in enumerate(results):
            print(f"\nSequence {i+1}:")
            print(f"  Length: {result['sequence_length']}")
            print(f"  Predictions: {result['num_predictions']}")
            print(f"  Top 3:")
            for pred in result['predictions'][:3]:
                print(f"    {pred['go_term']}: {pred['confidence']:.4f}")
    else:
        print(f"Error: {response.text}")
    print()

def test_fasta_prediction():
    """Test FASTA file prediction"""
    print("Testing FASTA file prediction...")
    
    fasta_path = Path("Test/testsuperset.fasta")
    
    if not fasta_path.exists():
        print(f"FASTA file not found: {fasta_path}")
        print("Skipping FASTA test\n")
        return
    
    print(f"Uploading {fasta_path}...")
    start_time = time.time()
    
    with open(fasta_path, "rb") as f:
        response = requests.post(
            f"{BASE_URL}/predict/fasta",
            files={"file": f},
            params={
                "threshold": 0.5,
                "top_k": 10,
                "batch_size": 16
            }
        )
    
    elapsed = time.time() - start_time
    
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        output_path = "predictions_test.tsv"
        with open(output_path, "wb") as f:
            f.write(response.content)
        print(f"Predictions saved to: {output_path}")
        print(f"Time elapsed: {elapsed:.2f} seconds")
        
        # Show first few lines
        with open(output_path, "r") as f:
            lines = f.readlines()[:10]
            print(f"\nFirst {len(lines)} lines:")
            for line in lines:
                print(f"  {line.strip()}")
    else:
        print(f"Error: {response.text}")
    print()

def main():
    """Run all tests"""
    print("=" * 60)
    print("Protein Function Prediction API - Test Suite")
    print("=" * 60)
    print()
    
    # Test health
    if not test_health():
        print("Health check failed. Is the API running?")
        print("Start the API with: python app.py")
        return
    
    # Test endpoints
    test_single_prediction()
    test_batch_prediction()
    test_fasta_prediction()
    
    print("=" * 60)
    print("All tests completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()
