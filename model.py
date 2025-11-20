"""
Protein Transformer Model Architecture
Extracted from run.ipynb for inference
"""

import torch
import torch.nn as nn
import numpy as np


# Amino acid vocabulary
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
SPECIAL_TOKENS = ['<PAD>', '<UNK>', '<CLS>', '<SEP>']
vocab = SPECIAL_TOKENS + list(AMINO_ACIDS)
aa_to_idx = {aa: idx for idx, aa in enumerate(vocab)}
idx_to_aa = {idx: aa for aa, idx in aa_to_idx.items()}
vocab_size = len(vocab)

PAD_IDX = aa_to_idx['<PAD>']
UNK_IDX = aa_to_idx['<UNK>']
CLS_IDX = aa_to_idx['<CLS>']
SEP_IDX = aa_to_idx['<SEP>']


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ProteinTransformer(nn.Module):
    """Transformer model for protein function prediction"""
    
    def __init__(self, vocab_size, num_labels, d_model=256, nhead=8, num_layers=4, 
                 dim_feedforward=1024, dropout=0.1, max_len=512):
        super().__init__()
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_IDX)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_labels)
        )
    
    def forward(self, input_ids, attention_mask=None):
        # Create padding mask
        if attention_mask is not None:
            padding_mask = (attention_mask == 0)
        else:
            padding_mask = None
        
        # Embed and add positional encoding
        x = self.embedding(input_ids)
        x = self.pos_encoder(x)
        x = self.dropout(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        
        # Global pooling (mean over sequence)
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).expand(x.size())
            sum_embeddings = torch.sum(x * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            x = sum_embeddings / sum_mask
        else:
            x = x.mean(dim=1)
        
        # Classification
        logits = self.classifier(x)
        
        return logits


def encode_sequence(sequence, max_length=512):
    """Encode protein sequence to indices"""
    # Add CLS token at start
    encoded = [CLS_IDX]
    
    # Encode amino acids
    for aa in sequence[:max_length-2]:  # Leave room for CLS and SEP
        encoded.append(aa_to_idx.get(aa, UNK_IDX))
    
    # Add SEP token
    encoded.append(SEP_IDX)
    
    return encoded


def prepare_batch(sequences, max_length=512):
    """Prepare batch of sequences for inference"""
    encoded_sequences = [encode_sequence(seq, max_length) for seq in sequences]
    
    # Find max length in batch
    max_len = max(len(seq) for seq in encoded_sequences)
    
    # Pad sequences
    padded_ids = []
    attention_masks = []
    
    for encoded in encoded_sequences:
        padding_length = max_len - len(encoded)
        padded = encoded + [PAD_IDX] * padding_length
        mask = [1] * len(encoded) + [0] * padding_length
        
        padded_ids.append(padded)
        attention_masks.append(mask)
    
    return {
        'input_ids': torch.tensor(padded_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_masks, dtype=torch.float)
    }
