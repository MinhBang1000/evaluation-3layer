# ============================================================================
# FILE: detectors/layer1_detector.py (CORRECTED)
# Layer 1: Autoencoder for anomaly detection
# ============================================================================

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from transformers import AutoTokenizer, AutoModel
import json


class Autoencoder(nn.Module):
    """Autoencoder architecture"""
    def __init__(self, input_dim, hidden_dims, latent_dim, dropout):
        super().__init__()
        
        # Encoder
        encoder_layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        encoder_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        in_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        decoder_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


class Layer1Detector:
    """
    Layer 1: Autoencoder-based anomaly detection
    Uses fine-tuned ModernBERT as frozen encoder
    threshold is based on reconstruction error (MSE) from training data: 0.167588 (from notebook)
    but i would like to use 0.1 because I need to increase fp and lower fn
    """
    
    def __init__(
        self,
        bert_model_path: str,
        ae_model_path: str,
        device: str = "cuda",
        threshold: float = 0.1  # From notebook, adjusted to increase FP and lower FN
    ):
        """
        Initialize Layer 1 (Autoencoder only)
        
        Args:
            bert_model_path: Path to fine-tuned BERT (for embeddings)
            ae_model_path: Path to autoencoder.pth
            device: 'cuda' or 'cpu'
            threshold: Reconstruction error threshold
        """
        self.bert_model_path = Path(bert_model_path)
        self.ae_model_path = Path(ae_model_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        
        # Load config
        with open(self.bert_model_path / "training_config.json", 'r') as f:
            self.bert_config = json.load(f)
        
        self.max_length = self.bert_config["max_length"]
        self.trust_remote_code = self.bert_config.get("trust_remote_code", False)
        
        # Load models
        self._load_models()
        
        print(f"✅ Layer 1 loaded (Autoencoder)")
        print(f"   BERT encoder: {self.bert_config['model_name']}")
        print(f"   Device: {self.device}")
        print(f"   Threshold: {self.threshold:.6f}")
    
    def _load_models(self):
        """Load BERT encoder and Autoencoder"""
        # Load BERT for embeddings (frozen)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.bert_model_path,
            trust_remote_code=self.trust_remote_code
        )
        
        self.embedding_model = AutoModel.from_pretrained(
            self.bert_model_path,
            trust_remote_code=self.trust_remote_code
        )
        self.embedding_model = self.embedding_model.to(self.device)
        self.embedding_model.eval()
        
        for param in self.embedding_model.parameters():
            param.requires_grad = False
        
        # Load Autoencoder
        ae_checkpoint = torch.load(self.ae_model_path, map_location=self.device)
        ae_config = ae_checkpoint["config"]
        
        self.autoencoder = Autoencoder(
            input_dim=ae_config["input_dim"],
            hidden_dims=ae_config["hidden_dims"],
            latent_dim=ae_config["latent_dim"],
            dropout=ae_config["dropout"]
        )
        self.autoencoder.load_state_dict(ae_checkpoint["model_state_dict"])
        self.autoencoder = self.autoencoder.to(self.device)
        self.autoencoder.eval()
        
        for param in self.autoencoder.parameters():
            param.requires_grad = False
    
    def extract_embeddings(self, sequences: List[str], batch_size: int = 32) -> np.ndarray:
        """Extract embeddings using fine-tuned BERT"""
        embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                outputs = self.embedding_model(**inputs)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]
                embeddings.append(cls_embeddings.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def compute_reconstruction_errors(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute reconstruction errors"""
        errors = []
        batch_size = 128
        
        with torch.no_grad():
            for i in range(0, len(embeddings), batch_size):
                batch = torch.FloatTensor(embeddings[i:i+batch_size]).to(self.device)
                reconstructed, _ = self.autoencoder(batch)
                
                mse = torch.mean((batch - reconstructed) ** 2, dim=1)
                errors.append(mse.cpu().numpy())
        
        return np.concatenate(errors)
    
    def predict(
        self,
        sequences: List[str],
        batch_size: int = 32,
        return_errors: bool = False
    ) -> Dict:
        """
        Predict using Autoencoder
        
        Returns:
            Dict with predictions and statistics
        """
        # Extract embeddings
        embeddings = self.extract_embeddings(sequences, batch_size)
        
        # Compute reconstruction errors
        errors = self.compute_reconstruction_errors(embeddings)
        
        # Predict (high error = attack)
        predictions = (errors > self.threshold).astype(int)
        
        result = {
            "predictions": predictions,
            "num_detected": int(predictions.sum()),
            "detection_rate": float(predictions.mean()),
            "layer": "Layer1"
        }
        
        if return_errors:
            result["errors"] = errors
        
        return result
    
    def detect_single(self, sequence: str) -> Tuple[bool, float]:
        """Detect single sequence"""
        result = self.predict([sequence], return_errors=True)
        return bool(result["predictions"][0]), float(result["errors"][0])
    
    def __call__(self, sequences: List[str]) -> Dict:
        """Shortcut for predict"""
        return self.predict(sequences)
