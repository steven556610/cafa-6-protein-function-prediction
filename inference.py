"""
Inference module for protein function prediction
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple
import pickle

from model import ProteinTransformer, prepare_batch, vocab_size


class ProteinFunctionPredictor:
    """Wrapper class for model inference"""
    
    def __init__(self, model_path: str, go_terms_path: str = None, device: str = None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model weights (.pt file)
            go_terms_path: Path to GO terms mapping (pickle file)
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load GO terms mapping if provided
        if go_terms_path and Path(go_terms_path).exists():
            with open(go_terms_path, 'rb') as f:
                self.go_term_mapping = pickle.load(f)
                self.idx_to_go_term = self.go_term_mapping['idx_to_go_term']
                self.go_term_to_idx = self.go_term_mapping['go_term_to_idx']
                self.num_labels = len(self.idx_to_go_term)
        else:
            # Default: will be loaded from model state if available
            self.num_labels = 1000  # Placeholder
            self.idx_to_go_term = {i: f"GO:{i:07d}" for i in range(self.num_labels)}
            self.go_term_to_idx = {v: k for k, v in self.idx_to_go_term.items()}
        
        # Initialize model
        self.model = ProteinTransformer(
            vocab_size=vocab_size,
            num_labels=self.num_labels,
            d_model=256,
            nhead=8,
            num_layers=4,
            dropout=0.1
        ).to(self.device)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'go_term_mapping' in checkpoint:
                self.idx_to_go_term = checkpoint['go_term_mapping']['idx_to_go_term']
                self.go_term_to_idx = checkpoint['go_term_mapping']['go_term_to_idx']
                self.num_labels = len(self.idx_to_go_term)
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        print(f"Model loaded on {self.device}")
        print(f"Number of GO terms: {self.num_labels}")
    
    @torch.no_grad()
    def predict(self, sequences: List[str], threshold: float = 0.5, 
                top_k: int = None) -> List[Dict]:
        """
        Predict GO terms for protein sequences
        
        Args:
            sequences: List of protein sequences
            threshold: Confidence threshold for predictions
            top_k: Return only top k predictions per sequence
            
        Returns:
            List of prediction dictionaries
        """
        # Prepare batch
        batch = prepare_batch(sequences)
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        
        # Forward pass
        logits = self.model(input_ids, attention_mask)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        
        # Process predictions
        results = []
        for i, (seq, probs) in enumerate(zip(sequences, probabilities)):
            predictions = []
            
            if top_k:
                # Get top k predictions
                top_indices = np.argsort(probs)[-top_k:][::-1]
                for idx in top_indices:
                    predictions.append({
                        'go_term': self.idx_to_go_term.get(idx, f"GO:{idx:07d}"),
                        'confidence': float(probs[idx])
                    })
            else:
                # Get predictions above threshold
                for idx, prob in enumerate(probs):
                    if prob >= threshold:
                        predictions.append({
                            'go_term': self.idx_to_go_term.get(idx, f"GO:{idx:07d}"),
                            'confidence': float(prob)
                        })
            
            # Sort by confidence
            predictions.sort(key=lambda x: x['confidence'], reverse=True)
            
            results.append({
                'sequence': seq,
                'sequence_length': len(seq),
                'predictions': predictions,
                'num_predictions': len(predictions)
            })
        
        return results
    
    @torch.no_grad()
    def predict_batch(self, sequences: List[str], batch_size: int = 16,
                     threshold: float = 0.5, top_k: int = None) -> List[Dict]:
        """
        Predict GO terms for large number of sequences in batches
        
        Args:
            sequences: List of protein sequences
            batch_size: Batch size for inference
            threshold: Confidence threshold
            top_k: Return only top k predictions
            
        Returns:
            List of prediction dictionaries
        """
        all_results = []
        
        for i in range(0, len(sequences), batch_size):
            batch_sequences = sequences[i:i+batch_size]
            results = self.predict(batch_sequences, threshold=threshold, top_k=top_k)
            all_results.extend(results)
        
        return all_results
    
    def predict_fasta(self, fasta_path: str, output_path: str = None,
                     batch_size: int = 16, threshold: float = 0.5,
                     top_k: int = 10) -> pd.DataFrame:
        """
        Predict GO terms for sequences in FASTA file
        
        Args:
            fasta_path: Path to FASTA file
            output_path: Path to save predictions (TSV format)
            batch_size: Batch size for inference
            threshold: Confidence threshold
            top_k: Return only top k predictions
            
        Returns:
            DataFrame with predictions
        """
        # Parse FASTA
        sequences_dict = self._parse_fasta(fasta_path)
        protein_ids = list(sequences_dict.keys())
        sequences = list(sequences_dict.values())
        
        print(f"Loaded {len(sequences)} sequences from {fasta_path}")
        
        # Predict in batches
        results = self.predict_batch(sequences, batch_size=batch_size,
                                    threshold=threshold, top_k=top_k)
        
        # Convert to submission format
        rows = []
        for protein_id, result in zip(protein_ids, results):
            for pred in result['predictions']:
                rows.append({
                    'EntryID': protein_id,
                    'term': pred['go_term'],
                    'confidence': pred['confidence']
                })
        
        df = pd.DataFrame(rows)
        
        if output_path:
            df.to_csv(output_path, sep='\t', index=False)
            print(f"Predictions saved to {output_path}")
        
        return df
    
    @staticmethod
    def _parse_fasta(fasta_file: str) -> Dict[str, str]:
        """Parse FASTA file and return dict of {protein_id: sequence}"""
        sequences = {}
        current_id = None
        current_seq = []
        
        with open(fasta_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    # Save previous sequence
                    if current_id is not None:
                        sequences[current_id] = ''.join(current_seq)
                    
                    # Extract protein ID (between | characters)
                    parts = line[1:].split('|')
                    current_id = parts[1] if len(parts) > 1 else parts[0].split()[0]
                    current_seq = []
                else:
                    current_seq.append(line)
            
            # Save last sequence
            if current_id is not None:
                sequences[current_id] = ''.join(current_seq)
        
        return sequences
