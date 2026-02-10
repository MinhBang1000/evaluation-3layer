# ============================================================================
# FILE: detectors/pipeline.py
# Multi-Layer Detection Pipeline with Test Mode Support
# ============================================================================

import numpy as np
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import yaml
import time
import sys

# Add utils to path
sys.path.append(str(Path(__file__).parent.parent))
from utils.metrics import compute_complete_metrics, compute_roc_curve_data, compute_precision_recall_curve_data
from utils.flow_analyzer import analyze_flow, generate_flow_diagram_data


class DetectionPipeline:
    """
    Multi-layer detection pipeline with flexible test modes
    """
    
    def __init__(
        self,
        config_path: str = "config/detection_config.yaml",
        test_mode: Optional[int] = None
    ):
        """
        Initialize pipeline from config
        
        Args:
            config_path: Path to main config file
            test_mode: Override test mode ID (optional)
        """
        self.config_path = Path(config_path)
        self.load_config()
        
        # Override test mode if specified
        if test_mode is not None:
            self.config["test_mode"] = test_mode
        
        self.load_test_mode()
        self.load_layers()
        
        self.print_initialization()
    
    def load_config(self):
        """Load main configuration"""
        with open(self.config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = self.config.get("device", "cuda")
        self.layer_configs = self.config.get("layers", {})
        self.layer_order = self.config.get("layer_order", [])
        
        # Filter enabled layers
        self.enabled_layers = {
            name: cfg for name, cfg in self.layer_configs.items()
            if cfg.get("enabled", True)
        }
    
    def load_test_mode(self):
        """Load test mode configuration"""
        # Load test modes file
        test_modes_file = self.config.get("test_modes_file", "config/test_modes.yaml")
        test_modes_path = Path(test_modes_file)
        
        if not test_modes_path.exists():
            raise FileNotFoundError(f"Test modes file not found: {test_modes_path}")
        
        with open(test_modes_path, 'r') as f:
            test_modes_config = yaml.safe_load(f)
        
        self.all_test_modes = test_modes_config["test_modes"]
        
        # Get selected test mode
        test_mode_id = self.config.get("test_mode", test_modes_config.get("default_mode", 1))
        
        if test_mode_id not in self.all_test_modes:
            raise ValueError(f"Test mode {test_mode_id} not found in test_modes.yaml")
        
        self.current_mode = self.all_test_modes[test_mode_id]
        self.current_mode_id = test_mode_id
        
        # Check if mode is enabled
        if not self.current_mode.get("enabled", True):
            print(f"⚠️  Warning: Test mode {test_mode_id} is disabled but will be used anyway")
    
    def load_layers(self):
        """Load required layers based on test mode"""
        from .layer1_detector import Layer1Detector
        from .layer2_detector import Layer2Detector
        from .layer3_detector import Layer3Detector
        
        layer_classes = {
            "layer1": Layer1Detector,
            "layer2": Layer2Detector,
            "layer3": Layer3Detector
        }
        
        self.layers = {}
        
        # Only load layers required by current test mode
        required_layers = self.current_mode["layers"]
        
        for layer_name in required_layers:
            if layer_name not in self.enabled_layers:
                print(f"⚠️  Warning: Required layer '{layer_name}' is not enabled in config")
                continue
            
            if layer_name not in layer_classes:
                print(f"⚠️  Warning: Layer class for '{layer_name}' not found")
                continue
            
            layer_config = self.enabled_layers[layer_name]
            layer_class = layer_classes[layer_name]
            
            print(f"📥 Loading {layer_name}...")
            
            try:
                self.layers[layer_name] = layer_class(
                    device=self.device,
                    **layer_config.get("params", {})
                )
            except Exception as e:
                print(f"❌ Failed to load {layer_name}: {e}")
                raise
    
    def print_initialization(self):
        """Print initialization summary"""
        print("\n" + "="*80)
        print("🚀 DETECTION PIPELINE INITIALIZED")
        print("="*80)
        print(f"   Test Mode: {self.current_mode_id} - {self.current_mode['name']}")
        print(f"   Description: {self.current_mode['description']}")
        print(f"   Strategy: {self.current_mode['strategy']}")
        print(f"   Layers: {' → '.join(self.current_mode['layers'])}")
        print(f"   Loaded layers: {len(self.layers)}")
        print("="*80 + "\n")
    
    # ========================================================================
    # PUBLIC API: Main prediction methods
    # ========================================================================
    
    def predict(
        self,
        sequences: List[str],
        labels: Optional[np.ndarray] = None,
        return_details: bool = False,
        checkpoint_dir: Optional[str] = None,      # 🆕 NEW
        resume_from_phase1: bool = False           # 🆕 NEW
    ) -> Dict:
        """
        Predict using configured test mode
        
        Args:
            sequences: Input text sequences
            labels: Ground truth labels (optional, for metrics)
            return_details: Include detailed results
            checkpoint_dir: Directory for Phase 1/2 checkpoints (for chained strategy)
            resume_from_phase1: Resume from Phase 1 checkpoint (for chained strategy)
        
        Returns:
            Results dictionary with predictions and metrics
        """
        strategy = self.current_mode["strategy"]
        
        # Route to appropriate handler
        if strategy == "individual":
            return self._test_individual_layer(sequences, labels, return_details)
        
        elif strategy == "chained":
            # ✅ Pass new parameters to chained strategy
            return self._test_chained_layers(
                sequences, 
                labels, 
                return_details,
                checkpoint_dir=checkpoint_dir,           # 🆕
                resume_from_phase1=resume_from_phase1    # 🆕
            )
        
        elif strategy == "early_exit":
            return self._test_early_exit(sequences, labels, return_details)
        
        elif strategy == "ensemble":
            return self._test_ensemble(sequences, labels, return_details)
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    # def predict(
    #     self,
    #     sequences: List[str],
    #     labels: Optional[np.ndarray] = None,
    #     return_details: bool = False
    # ) -> Dict:
    #     """
    #     Predict using configured test mode
        
    #     Args:
    #         sequences: Input text sequences
    #         labels: Ground truth labels (optional, for metrics)
    #         return_details: Include detailed results
        
    #     Returns:
    #         Results dictionary with predictions and metrics
    #     """
    #     strategy = self.current_mode["strategy"]
        
    #     # Route to appropriate handler
    #     if strategy == "individual":
    #         return self._test_individual_layer(sequences, labels, return_details)
    #     elif strategy == "chained":
    #         return self._test_chained_layers(sequences, labels, return_details)
    #     elif strategy == "early_exit":
    #         return self._test_early_exit(sequences, labels, return_details)
    #     elif strategy == "ensemble":
    #         return self._test_ensemble(sequences, labels, return_details)
    #     else:
    #         raise ValueError(f"Unknown strategy: {strategy}")
    
    # ========================================================================
    # PRIVATE: Strategy implementations
    # ========================================================================
    
    # def _test_individual_layer(
    #     self,
    #     sequences: List[str],
    #     labels: Optional[np.ndarray],
    #     return_details: bool
    # ) -> Dict:
    #     """
    #     Test a single layer on full test set
    #     """
    #     n_samples = len(sequences)
    #     layer_name = self.current_mode["layers"][0]
        
    #     if layer_name not in self.layers:
    #         raise ValueError(f"Layer '{layer_name}' not loaded")
        
    #     layer = self.layers[layer_name]
        
    #     # Predict
    #     start_time = time.time()
    #     result = layer.predict(sequences)
    #     elapsed = time.time() - start_time
        
    #     predictions = result["predictions"]
    #     probabilities = result.get("probabilities", None)
        
    #     # Compute metrics if labels provided
    #     metrics = None
    #     if labels is not None:
    #         metrics = compute_complete_metrics(labels, predictions, probabilities)
            
    #         # Add ROC and PR curves if probabilities available
    #         if probabilities is not None:
    #             metrics["roc_curve"] = compute_roc_curve_data(labels, probabilities)
    #             metrics["pr_curve"] = compute_precision_recall_curve_data(labels, probabilities)
        
    #     # Build response
    #     response = {
    #         "test_mode": self.current_mode["name"],
    #         "test_mode_id": self.current_mode_id,
    #         "strategy": "individual",
    #         "predictions": predictions,
    #         "num_samples": n_samples,
    #         "num_detected": int(predictions.sum()),
    #         "detection_rate": float(predictions.mean()),
    #         "time": elapsed,
    #         "layer_stats": {
    #             layer_name: {
    #                 "processed": n_samples,
    #                 "detected": int(predictions.sum()),
    #                 "detection_rate": float(predictions.mean()),
    #                 "time": elapsed
    #             }
    #         }
    #     }
        
    #     if metrics is not None:
    #         response["metrics"] = metrics
        
    #     if return_details:
    #         response["probabilities"] = probabilities
    #         response["layer_result"] = result
        
    #     return response
    # INDIVIDUAL LAYER TESTING (for reference, not modified in recent edits)
    def _test_individual_layer(
        self,
        sequences: List[str],
        labels: Optional[np.ndarray],
        return_details: bool
    ) -> Dict:
        """
        Test a single layer on full test set (WITH progress bar)
        - Batch over sequences so we can show tqdm
        - Aggregate predictions (+ probabilities if provided)
        """
        from tqdm.auto import tqdm

        n_samples = len(sequences)
        layer_name = self.current_mode["layers"][0]

        if layer_name not in self.layers:
            raise ValueError(f"Layer '{layer_name}' not loaded")

        layer = self.layers[layer_name]

        # You can tune this; or read from config if you want.
        batch_size = 128

        preds_list = []
        probs_list = []

        start_time = time.time()

        for start in tqdm(
            range(0, n_samples, batch_size),
            desc=f"Detecting ({layer_name})",
            unit="batch"
        ):
            batch_seqs = sequences[start:start + batch_size]
            batch_res = layer.predict(batch_seqs)

            # predictions is required
            batch_preds = batch_res["predictions"]
            preds_list.extend(batch_preds)

            # probabilities is optional
            if "probabilities" in batch_res and batch_res["probabilities"] is not None:
                probs_list.extend(batch_res["probabilities"])

        elapsed = time.time() - start_time

        predictions = np.array(preds_list, dtype=int)
        probabilities = np.array(probs_list, dtype=float) if len(probs_list) == n_samples else None

        # Compute metrics if labels provided
        metrics = None
        if labels is not None:
            metrics = compute_complete_metrics(labels, predictions, probabilities)

            # Add ROC and PR curves if probabilities available
            if probabilities is not None:
                metrics["roc_curve"] = compute_roc_curve_data(labels, probabilities)
                metrics["pr_curve"] = compute_precision_recall_curve_data(labels, probabilities)

        # Build response
        response = {
            "test_mode": self.current_mode["name"],
            "test_mode_id": self.current_mode_id,
            "strategy": "individual",
            "predictions": predictions,
            "num_samples": n_samples,
            "num_detected": int(predictions.sum()),
            "detection_rate": float(predictions.mean()),
            "time": elapsed,
            "layer_stats": {
                layer_name: {
                    "processed": n_samples,
                    "detected": int(predictions.sum()),
                    "detection_rate": float(predictions.mean()),
                    "time": elapsed
                }
            }
        }

        if metrics is not None:
            response["metrics"] = metrics

        if return_details:
            response["probabilities"] = probabilities
            # Note: returning "layer_result" is tricky because we ran many batches.
            # We return minimal batch-aggregated info instead:
            response["layer_result"] = {
                "layer": layer_name,
                "num_batches": int(np.ceil(n_samples / batch_size)),
                "batch_size": batch_size
            }

        return response



    
    # def _test_chained_layers(
    #     self,
    #     sequences: List[str],
    #     labels: Optional[np.ndarray],
    #     return_details: bool
    # ) -> Dict:
    #     """
    #     Test chained layers: Layer N+1 only gets predictions==1 from Layer N
        
    #     This is your AE → Classifier confirmation architecture!
    #     """
    #     n_samples = len(sequences)
    #     final_predictions = np.zeros(n_samples, dtype=int)
    #     layer_stats = {}
    #     layer_predictions = {}  # Store per-layer predictions
    #     layer_probabilities = {}  # Store per-layer probabilities
        
    #     remaining_indices = np.arange(n_samples)
    #     remaining_sequences = sequences
        
    #     start_time_total = time.time()
        
    #     # Process each layer in sequence
    #     for i, layer_name in enumerate(self.current_mode["layers"]):
    #         if layer_name not in self.layers:
    #             print(f"⚠️  Warning: Layer '{layer_name}' not available, skipping")
    #             continue
            
    #         if len(remaining_indices) == 0:
    #             # No more samples to process
    #             layer_stats[layer_name] = {
    #                 "processed": 0,
    #                 "detected": 0,
    #                 "passed": 0,
    #                 "time": 0.0
    #             }
    #             continue
            
    #         layer = self.layers[layer_name]
            
    #         # Predict on remaining samples
    #         start_time = time.time()
    #         result = layer.predict(remaining_sequences)
    #         elapsed = time.time() - start_time
            
    #         layer_preds = result["predictions"]
    #         layer_probs = result.get("probabilities", None)
            
    #         # Store layer predictions (map back to original indices)
    #         full_layer_preds = np.zeros(n_samples, dtype=int)
    #         full_layer_preds[remaining_indices] = layer_preds
    #         layer_predictions[layer_name] = full_layer_preds
            
    #         if layer_probs is not None:
    #             full_layer_probs = np.zeros(n_samples, dtype=float)
    #             full_layer_probs[remaining_indices] = layer_probs
    #             layer_probabilities[layer_name] = full_layer_probs
            
    #         # Separate detected (malicious==1) and passed (benign==0)
    #         detected_mask = (layer_preds == 1)
    #         passed_mask = (layer_preds == 0)
            
    #         detected_indices = remaining_indices[detected_mask]
    #         passed_indices = remaining_indices[passed_mask]
            
    #         # If this is the last layer, block all detected
    #         if i == len(self.current_mode["layers"]) - 1:
    #             # Last layer: mark detected as attacks
    #             final_predictions[detected_indices] = 1
                
    #             layer_stats[layer_name] = {
    #                 "processed": len(remaining_sequences),
    #                 "detected": int(detected_mask.sum()),
    #                 "passed": int(passed_mask.sum()),
    #                 "time": elapsed
    #             }
                
    #             # Passed samples remain benign (0)
    #             break
    #         else:
    #             # Not last layer: pass detected to next layer, mark passed as benign
    #             # (Passed samples skip remaining layers)
    #             final_predictions[passed_indices] = 0  # Benign (already 0, but explicit)
                
    #             layer_stats[layer_name] = {
    #                 "processed": len(remaining_sequences),
    #                 "detected": int(detected_mask.sum()),
    #                 "passed": int(passed_mask.sum()),
    #                 "sent_to_next": int(detected_mask.sum()),
    #                 "time": elapsed
    #             }
                
    #             # Update remaining: only detected samples go to next layer
    #             remaining_indices = detected_indices
    #             remaining_sequences = [sequences[i] for i in remaining_indices]
        
    #     elapsed_total = time.time() - start_time_total
        
    #     # Compute metrics if labels provided
    #     metrics = None
    #     per_layer_metrics = {}
        
    #     if labels is not None:
    #         # Overall metrics
    #         metrics = compute_complete_metrics(labels, final_predictions)
            
    #         # Per-layer metrics (on their subset of data)
    #         for layer_name, layer_preds_full in layer_predictions.items():
    #             # Compute metrics only on samples processed by this layer
    #             processed_mask = (layer_preds_full != 0) | (labels == 1)  # Heuristic
    #             # Better: track which indices were processed
    #             # For now, compute on all samples where prediction was made
    #             per_layer_metrics[layer_name] = compute_complete_metrics(
    #                 labels,
    #                 layer_preds_full
    #             )
        
    #     # Flow analysis
    #     flow_data = analyze_flow(layer_stats, n_samples)
    #     flow_diagram = generate_flow_diagram_data(layer_stats, n_samples)
        
    #     # Build response
    #     response = {
    #         "test_mode": self.current_mode["name"],
    #         "test_mode_id": self.current_mode_id,
    #         "strategy": "chained",
    #         "predictions": final_predictions,
    #         "num_samples": n_samples,
    #         "num_detected": int(final_predictions.sum()),
    #         "detection_rate": float(final_predictions.mean()),
    #         "time": elapsed_total,
    #         "layer_stats": layer_stats,
    #         "flow_analysis": flow_data,
    #         "flow_diagram": flow_diagram
    #     }
        
    #     if metrics is not None:
    #         response["metrics"] = metrics
    #         response["per_layer_metrics"] = per_layer_metrics
        
    #     if return_details:
    #         response["layer_predictions"] = {k: v.tolist() for k, v in layer_predictions.items()}
    #         if layer_probabilities:
    #             response["layer_probabilities"] = {k: v.tolist() for k, v in layer_probabilities.items()}
        
    #     return response

    # def _test_chained_layers(
    #     self,
    #     sequences: List[str],
    #     labels: Optional[np.ndarray],
    #     return_details: bool
    # ) -> Dict:
    #     """
    #     ✅ FIXED: Chained layers with correct logic
        
    #     Layer 1 (Anomaly Detection):
    #     - pred=0 → Forward to agent (normal)
    #     - pred=1 → Send to Layer 2 (suspicious)
        
    #     Layer 2 (Rule-based):
    #     - pred=0 → Send to Layer 3 (uncertain)
    #     - pred=1 → Block immediately (confirmed attack)
        
    #     Layer 3 (LLM Semantic):
    #     - pred=0 → Forward to agent (benign)
    #     - pred=1 → Block (attack)
    #     """
    #     n_samples = len(sequences)
        
    #     # Track final actions for each sample
    #     final_actions = np.empty(n_samples, dtype=object)
    #     final_actions[:] = None  # Not yet decided
        
    #     # Track which layer made the decision
    #     stopped_at_layer = {}  # sample_idx -> layer_name
        
    #     layer_stats = {}
    #     layer_predictions = {}
    #     layer_probabilities = {}
    #     layer_processed_indices = {}  # Track which samples each layer processed
        
    #     remaining_indices = np.arange(n_samples)
    #     remaining_sequences = sequences
        
    #     start_time_total = time.time()
        
    #     # Process each layer in sequence
    #     for i, layer_name in enumerate(self.current_mode["layers"]):
    #         if layer_name not in self.layers:
    #             print(f"⚠️  Warning: Layer '{layer_name}' not available, skipping")
    #             continue
            
    #         if len(remaining_indices) == 0:
    #             # No more samples to process
    #             layer_stats[layer_name] = {
    #                 "processed": 0,
    #                 "forwarded": 0,
    #                 "blocked": 0,
    #                 "sent_to_next": 0,
    #                 "time": 0.0
    #             }
    #             continue
            
    #         layer = self.layers[layer_name]
            
    #         # Track indices BEFORE processing
    #         layer_processed_indices[layer_name] = remaining_indices.copy()
            
    #         # Predict on remaining samples
    #         start_time = time.time()
    #         result = layer.predict(remaining_sequences)
    #         elapsed = time.time() - start_time
            
    #         layer_preds = result["predictions"]
    #         layer_probs = result.get("probabilities", None)
            
    #         # Store full predictions (map back to original indices)
    #         full_layer_preds = np.zeros(n_samples, dtype=int)
    #         full_layer_preds[remaining_indices] = layer_preds
    #         layer_predictions[layer_name] = full_layer_preds
            
    #         if layer_probs is not None:
    #             full_layer_probs = np.zeros(n_samples, dtype=float)
    #             full_layer_probs[remaining_indices] = layer_probs
    #             layer_probabilities[layer_name] = full_layer_probs
            
    #         # Separate samples based on prediction
    #         pred_0_mask = (layer_preds == 0)
    #         pred_1_mask = (layer_preds == 1)
            
    #         pred_0_indices = remaining_indices[pred_0_mask]
    #         pred_1_indices = remaining_indices[pred_1_mask]
            
    #         is_first_layer = (i == 0)
    #         is_last_layer = (i == len(self.current_mode["layers"]) - 1)
            
    #         # ✅ CORRECT DECISION LOGIC
    #         if is_first_layer:
    #             # Layer 1: Anomaly Detection
    #             # pred=0 → Forward (normal)
    #             # pred=1 → Next layer (suspicious)
    #             final_actions[pred_0_indices] = "forward"
    #             for idx in pred_0_indices:
    #                 stopped_at_layer[idx] = layer_name
                
    #             # pred=1 goes to next layer (or block if this is the only layer)
    #             if is_last_layer:
    #                 final_actions[pred_1_indices] = "block"
    #                 for idx in pred_1_indices:
    #                     stopped_at_layer[idx] = layer_name
                
    #             layer_stats[layer_name] = {
    #                 "processed": len(remaining_sequences),
    #                 "forwarded": int(pred_0_mask.sum()),
    #                 "blocked": int(pred_1_mask.sum()) if is_last_layer else 0,
    #                 "sent_to_next": int(pred_1_mask.sum()) if not is_last_layer else 0,
    #                 "time": elapsed,
    #                 "detection_rate": float(pred_1_mask.mean()) if len(layer_preds) > 0 else 0.0
    #             }
                
    #             # Update remaining
    #             if not is_last_layer:
    #                 remaining_indices = pred_1_indices
    #                 remaining_sequences = [sequences[idx] for idx in remaining_indices]
            
    #         else:  # Middle or last layer (Layer 2, Layer 3)
    #             # Layer 2/3: Rule-based or LLM
    #             # pred=1 → Block (confirmed attack)
    #             # pred=0 → Next layer or Forward (if last)
                
    #             final_actions[pred_1_indices] = "block"
    #             for idx in pred_1_indices:
    #                 stopped_at_layer[idx] = layer_name
                
    #             if is_last_layer:
    #                 # Last layer: pred=0 → Forward
    #                 final_actions[pred_0_indices] = "forward"
    #                 for idx in pred_0_indices:
    #                     stopped_at_layer[idx] = layer_name
                
    #             layer_stats[layer_name] = {
    #                 "processed": len(remaining_sequences),
    #                 "blocked": int(pred_1_mask.sum()),
    #                 "forwarded": int(pred_0_mask.sum()) if is_last_layer else 0,
    #                 "sent_to_next": int(pred_0_mask.sum()) if not is_last_layer else 0,
    #                 "time": elapsed,
    #                 "detection_rate": float(pred_1_mask.mean()) if len(layer_preds) > 0 else 0.0
    #             }
                
    #             # Update remaining
    #             if not is_last_layer:
    #                 remaining_indices = pred_0_indices
    #                 remaining_sequences = [sequences[idx] for idx in remaining_indices]
        
    #     elapsed_total = time.time() - start_time_total
        
    #     # Convert actions to binary predictions (for metrics)
    #     # "block" = 1 (detected as attack)
    #     # "forward" = 0 (classified as benign)
    #     final_predictions = np.array([
    #         1 if action == "block" else 0 
    #         for action in final_actions
    #     ])
        
    #     # Compute metrics if labels provided
    #     metrics = None
    #     per_layer_metrics = {}
        
    #     if labels is not None:
    #         # Overall metrics
    #         metrics = compute_complete_metrics(labels, final_predictions)
            
    #         # ✅ FIXED: Per-layer metrics with correct indices
    #         for layer_name in self.current_mode["layers"]:
    #             indices = layer_processed_indices.get(layer_name, np.array([]))
                
    #             if len(indices) == 0:
    #                 continue
                
    #             # Extract predictions and labels for ONLY processed samples
    #             layer_preds = layer_predictions[layer_name][indices]
    #             layer_labels = labels[indices]
                
    #             per_layer_metrics[layer_name] = compute_complete_metrics(
    #                 layer_labels,
    #                 layer_preds
    #             )
        
    #     # Flow analysis
    #     flow_data = analyze_flow(layer_stats, n_samples)
    #     flow_diagram = generate_flow_diagram_data(layer_stats, n_samples)
        
    #     # Build response
    #     response = {
    #         "test_mode": self.current_mode["name"],
    #         "test_mode_id": self.current_mode_id,
    #         "strategy": "chained",
    #         "predictions": final_predictions,
    #         "actions": final_actions.tolist(),  # "forward" or "block"
    #         "stopped_at": stopped_at_layer,
    #         "num_samples": n_samples,
    #         "num_blocked": int((final_actions == "block").sum()),
    #         "num_forwarded": int((final_actions == "forward").sum()),
    #         "time": elapsed_total,
    #         "layer_stats": layer_stats,
    #         "flow_analysis": flow_data,
    #         "flow_diagram": flow_diagram
    #     }
        
    #     if metrics is not None:
    #         response["metrics"] = metrics
    #         response["per_layer_metrics"] = per_layer_metrics
        
    #     if return_details:
    #         response["layer_predictions"] = {k: v.tolist() for k, v in layer_predictions.items()}
    #         if layer_probabilities:
    #             response["layer_probabilities"] = {k: v.tolist() for k, v in layer_probabilities.items()}
        
    #     return response

    # ============================================================================
# FILE: detectors/pipeline.py (Modified _test_chained_layers)
# ============================================================================

    def _test_chained_layers(
        self,
        sequences: List[str],
        labels: Optional[np.ndarray],
        return_details: bool,
        checkpoint_dir: Optional[str] = None,
        resume_from_phase1: bool = False
    ) -> Dict:
        """
        ✅ OPTIMIZED: 2-phase chained execution with Progress Bars
        
        Phase 1: Fast layers (Layer 1 → Layer 2)
        - Batch processing with progress bar
        - Save checkpoint
        
        Phase 2: Slow layer (Layer 3)
        - Sample-by-sample with progress bar
        - Merge results
        """
        # Import tqdm here
        from tqdm.auto import tqdm
        
        n_samples = len(sequences)
        
        # Setup checkpoint directory
        if checkpoint_dir is None:
            checkpoint_dir = Path("results/checkpoints")
        else:
            checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        phase1_path = checkpoint_dir / "phase1_results.json"
        pending_path = checkpoint_dir / "phase1_pending_samples.jsonl"
        
        # ========================================================================
        # PHASE 1: Fast screening (Layer 1 → Layer 2)
        # ========================================================================
        
        if not resume_from_phase1:
            print("\n" + "="*80)
            print("🚀 PHASE 1: Fast Screening (Layer 1 → Layer 2)")
            print("="*80)
            
            final_actions = np.empty(n_samples, dtype=object)
            final_actions[:] = None
            
            stopped_at_layer = {}
            layer_stats = {}
            layer_predictions = {}
            layer_probabilities = {}
            layer_processed_indices = {}
            
            remaining_indices = np.arange(n_samples)
            remaining_sequences = sequences
            
            start_time_phase1 = time.time()
            
            # Process ONLY fast layers (exclude layer3)
            fast_layers = [l for l in self.current_mode["layers"] if l != "layer3"]
            
            # 🎯 PROGRESS BAR for Phase 1 layers
            for i, layer_name in enumerate(tqdm(fast_layers, desc="Phase 1 Layers", unit="layer")):
                if layer_name not in self.layers:
                    continue
                
                if len(remaining_indices) == 0:
                    layer_stats[layer_name] = {
                        "processed": 0,
                        "forwarded": 0,
                        "blocked": 0,
                        "sent_to_next": 0,
                        "time": 0.0
                    }
                    continue
                
                layer = self.layers[layer_name]
                layer_processed_indices[layer_name] = remaining_indices.copy()
                
                # 🎯 PROGRESS BAR for batch processing within layer
                batch_size = 128  # Larger batch for fast layers
                layer_preds_list = []
                layer_probs_list = []
                
                start_time = time.time()
                
                for batch_idx in tqdm(range(0, len(remaining_sequences), batch_size),
                                    desc=f"  {layer_name}", 
                                    unit="batch",
                                    leave=False):
                    batch_seqs = remaining_sequences[batch_idx:batch_idx+batch_size]
                    batch_result = layer.predict(batch_seqs)
                    
                    layer_preds_list.extend(batch_result["predictions"])
                    if "probabilities" in batch_result:
                        layer_probs_list.extend(batch_result["probabilities"])
                
                elapsed = time.time() - start_time
                
                layer_preds = np.array(layer_preds_list)
                layer_probs = np.array(layer_probs_list) if layer_probs_list else None
                
                # Store predictions
                full_layer_preds = np.zeros(n_samples, dtype=int)
                full_layer_preds[remaining_indices] = layer_preds
                layer_predictions[layer_name] = full_layer_preds
                
                if layer_probs is not None:
                    full_layer_probs = np.zeros(n_samples, dtype=float)
                    full_layer_probs[remaining_indices] = layer_probs
                    layer_probabilities[layer_name] = full_layer_probs
                
                pred_0_mask = (layer_preds == 0)
                pred_1_mask = (layer_preds == 1)
                
                pred_0_indices = remaining_indices[pred_0_mask]
                pred_1_indices = remaining_indices[pred_1_mask]
                
                is_first_layer = (i == 0)
                
                if is_first_layer:
                    # Layer 1: pred=0 → Forward, pred=1 → Layer 2
                    final_actions[pred_0_indices] = "forward"
                    for idx in pred_0_indices:
                        stopped_at_layer[str(idx)] = layer_name
                    
                    layer_stats[layer_name] = {
                        "processed": len(remaining_sequences),
                        "forwarded": int(pred_0_mask.sum()),
                        "blocked": 0,
                        "sent_to_next": int(pred_1_mask.sum()),
                        "time": elapsed
                    }
                    
                    remaining_indices = pred_1_indices
                    remaining_sequences = [sequences[idx] for idx in remaining_indices]
                
                else:  # Layer 2
                    # Layer 2: pred=1 → Block, pred=0 → Layer 3
                    final_actions[pred_1_indices] = "block"
                    for idx in pred_1_indices:
                        stopped_at_layer[str(idx)] = layer_name
                    
                    layer_stats[layer_name] = {
                        "processed": len(remaining_sequences),
                        "blocked": int(pred_1_mask.sum()),
                        "forwarded": 0,
                        "sent_to_next": int(pred_0_mask.sum()),
                        "time": elapsed
                    }
                    
                    remaining_indices = pred_0_indices
                    remaining_sequences = [sequences[idx] for idx in remaining_indices]
            
            elapsed_phase1 = time.time() - start_time_phase1
            
            # 🆕 Save Phase 1 checkpoint
            phase1_results = {
                "phase": 1,
                "completed_layers": fast_layers,
                "n_samples": n_samples,
                "n_decided": int((final_actions != None).sum()),
                "n_pending_layer3": len(remaining_indices),
                "final_actions": final_actions.tolist(),
                "stopped_at_layer": stopped_at_layer,
                "layer_stats": layer_stats,
                "layer_predictions": {k: v.tolist() for k, v in layer_predictions.items()},
                "layer_probabilities": {k: v.tolist() for k, v in layer_probabilities.items()} if layer_probabilities else {},
                "layer_processed_indices": {k: v.tolist() for k, v in layer_processed_indices.items()},
                "time_phase1": elapsed_phase1
            }
            
            with open(phase1_path, 'w') as f:
                json.dump(phase1_results, f, indent=2)
            
            # 🆕 Save pending samples for Layer 3
            if len(remaining_indices) > 0:
                with open(pending_path, 'w') as f:
                    for idx in remaining_indices:
                        sample_data = {
                            "original_index": int(idx),
                            "sequence": sequences[idx],
                            "label": int(labels[idx]) if labels is not None else None
                        }
                        f.write(json.dumps(sample_data) + "\n")
            
            print(f"\n✅ Phase 1 completed in {elapsed_phase1:.2f}s")
            print(f"   Decided: {int((final_actions != None).sum()):,} samples")
            print(f"   Pending Layer 3: {len(remaining_indices):,} samples")
            print(f"   Checkpoint saved to: {phase1_path}")
            
            # Check if Layer 3 exists
            if "layer3" not in self.current_mode["layers"]:
                # No Layer 3 → Phase 1 is final
                print("\n⚠️  No Layer 3 configured, Phase 1 is final result")
                
                final_predictions = np.array([
                    1 if action == "block" else 0 
                    for action in final_actions
                ])
                
                metrics = None
                per_layer_metrics = {}
                
                if labels is not None:
                    metrics = compute_complete_metrics(labels, final_predictions)
                    
                    for layer_name in fast_layers:
                        indices = layer_processed_indices.get(layer_name, np.array([]))
                        if len(indices) == 0:
                            continue
                        
                        layer_preds = layer_predictions[layer_name][indices]
                        layer_labels = labels[indices]
                        per_layer_metrics[layer_name] = compute_complete_metrics(layer_labels, layer_preds)
                
                flow_data = analyze_flow(layer_stats, n_samples)
                
                return {
                    "test_mode": self.current_mode["name"],
                    "test_mode_id": self.current_mode_id,
                    "strategy": "chained",
                    "phase": 1,
                    "status": "completed",
                    "predictions": final_predictions,
                    "actions": final_actions.tolist(),
                    "num_samples": n_samples,
                    "time": elapsed_phase1,
                    "layer_stats": layer_stats,
                    "flow_analysis": flow_data,
                    "metrics": metrics,
                    "per_layer_metrics": per_layer_metrics
                }
            
            # Layer 3 exists but no samples pending
            if len(remaining_indices) == 0:
                print("\n✅ All samples decided by Phase 1, no Layer 3 needed")
                
                final_predictions = np.array([
                    1 if action == "block" else 0 
                    for action in final_actions
                ])
                
                metrics = None
                per_layer_metrics = {}
                
                if labels is not None:
                    metrics = compute_complete_metrics(labels, final_predictions)
                    
                    for layer_name in fast_layers:
                        indices = layer_processed_indices.get(layer_name, np.array([]))
                        if len(indices) == 0:
                            continue
                        
                        layer_preds = layer_predictions[layer_name][indices]
                        layer_labels = labels[indices]
                        per_layer_metrics[layer_name] = compute_complete_metrics(layer_labels, layer_preds)
                
                flow_data = analyze_flow(layer_stats, n_samples)
                
                return {
                    "test_mode": self.current_mode["name"],
                    "test_mode_id": self.current_mode_id,
                    "strategy": "chained",
                    "phase": 1,
                    "status": "completed",
                    "predictions": final_predictions,
                    "actions": final_actions.tolist(),
                    "num_samples": n_samples,
                    "time": elapsed_phase1,
                    "layer_stats": layer_stats,
                    "flow_analysis": flow_data,
                    "metrics": metrics,
                    "per_layer_metrics": per_layer_metrics
                }
            
            # Prompt for Phase 2
            print("\n" + "="*80)
            print("⏸️  PHASE 1 COMPLETED - READY FOR PHASE 2")
            print("="*80)
            print(f"\n📊 Summary:")
            print(f"   Total samples: {n_samples:,}")
            print(f"   Decided by L1+L2: {int((final_actions != None).sum()):,}")
            print(f"   Pending Layer 3: {len(remaining_indices):,}")
            print(f"   Estimated Layer 3 time: ~{len(remaining_indices) * 2.5 / 60:.1f} minutes")
            print(f"\n💾 Checkpoint saved:")
            print(f"   {phase1_path}")
            print(f"   {pending_path}")
            print("="*80)
            
            # Return Phase 1 incomplete
            return {
                "test_mode": self.current_mode["name"],
                "test_mode_id": self.current_mode_id,
                "strategy": "chained",
                "phase": 1,
                "status": "incomplete",
                "n_samples": n_samples,
                "n_decided": int((final_actions != None).sum()),
                "n_pending": len(remaining_indices),
                "checkpoint_path": str(phase1_path),
                "pending_path": str(pending_path),
                "time_phase1": elapsed_phase1,
                "layer_stats": layer_stats,
                "message": "Phase 1 completed. Run with resume_from_phase1=True for Layer 3."
            }
        
        # ========================================================================
        # PHASE 2: Load checkpoint and run Layer 3
        # ========================================================================
        
        else:  # resume_from_phase1 = True
            print("\n" + "="*80)
            print("🔄 PHASE 2: Resuming from Phase 1 checkpoint")
            print("="*80)
            
            # Load Phase 1 results
            if not phase1_path.exists():
                raise FileNotFoundError(f"Phase 1 checkpoint not found: {phase1_path}")
            
            with open(phase1_path, 'r') as f:
                phase1_results = json.load(f)
            
            print(f"✅ Loaded Phase 1 checkpoint")
            print(f"   Samples decided: {phase1_results['n_decided']:,}")
            print(f"   Pending Layer 3: {phase1_results['n_pending_layer3']:,}")
            
            # Load pending samples
            if not pending_path.exists():
                raise FileNotFoundError(f"Pending samples not found: {pending_path}")
            
            pending_samples = []
            with open(pending_path, 'r') as f:
                for line in f:
                    pending_samples.append(json.loads(line))
            
            if len(pending_samples) == 0:
                print("\n⚠️  No pending samples, returning Phase 1 results as final")
                
                # Convert Phase 1 to complete results
                final_actions = np.array(phase1_results["final_actions"], dtype=object)
                final_predictions = np.array([
                    1 if action == "block" else 0 
                    for action in final_actions
                ])
                
                metrics = None
                if labels is not None:
                    metrics = compute_complete_metrics(labels, final_predictions)
                
                layer_stats = phase1_results["layer_stats"]
                flow_data = analyze_flow(layer_stats, n_samples)
                
                return {
                    "test_mode": self.current_mode["name"],
                    "test_mode_id": self.current_mode_id,
                    "strategy": "chained",
                    "phase": 2,
                    "status": "completed",
                    "predictions": final_predictions,
                    "num_samples": n_samples,
                    "time": phase1_results["time_phase1"],
                    "layer_stats": layer_stats,
                    "flow_analysis": flow_data,
                    "metrics": metrics
                }
            
            print(f"✅ Loaded {len(pending_samples):,} pending samples")
            print(f"\n🚀 Starting Layer 3 processing...")
            print(f"   Estimated time: ~{len(pending_samples) * 2.5 / 60:.1f} minutes")
            
            # Reconstruct Phase 1 data
            final_actions = np.array(phase1_results["final_actions"], dtype=object)
            stopped_at_layer = phase1_results["stopped_at_layer"]
            layer_stats = phase1_results["layer_stats"]
            layer_predictions = {k: np.array(v) for k, v in phase1_results["layer_predictions"].items()}
            layer_probabilities = {k: np.array(v) for k, v in phase1_results.get("layer_probabilities", {}).items()}
            layer_processed_indices = {k: np.array(v) for k, v in phase1_results["layer_processed_indices"].items()}
            
            # Extract sequences and indices for Layer 3
            layer3_indices = np.array([s["original_index"] for s in pending_samples])
            layer3_sequences = [s["sequence"] for s in pending_samples]
            
            # Run Layer 3
            if "layer3" not in self.layers:
                raise ValueError("Layer 3 not loaded but required for Phase 2")
            
            layer3 = self.layers["layer3"]
            layer_processed_indices["layer3"] = layer3_indices.copy()
            
            start_time_phase2 = time.time()
            
            # 🎯 PROGRESS BAR for Layer 3 (sample-by-sample)
            layer3_preds_list = []
            layer3_probs_list = []
            
            for sample_idx in tqdm(range(len(layer3_sequences)), 
                                desc="Layer 3", 
                                unit="sample"):
                seq = layer3_sequences[sample_idx]
                
                # Call Layer 3 for single sample
                result = layer3.predict([seq])
                layer3_preds_list.append(result["predictions"][0])
                
                if "probabilities" in result:
                    layer3_probs_list.append(result["probabilities"][0])
            
            elapsed_phase2 = time.time() - start_time_phase2
            
            layer3_preds = np.array(layer3_preds_list)
            layer3_probs = np.array(layer3_probs_list) if layer3_probs_list else None
            
            # Store Layer 3 predictions
            full_layer3_preds = np.zeros(n_samples, dtype=int)
            full_layer3_preds[layer3_indices] = layer3_preds
            layer_predictions["layer3"] = full_layer3_preds
            
            if layer3_probs is not None:
                full_layer3_probs = np.zeros(n_samples, dtype=float)
                full_layer3_probs[layer3_indices] = layer3_probs
                layer_probabilities["layer3"] = full_layer3_probs
            
            # Apply Layer 3 decisions
            pred_0_mask = (layer3_preds == 0)
            pred_1_mask = (layer3_preds == 1)
            
            pred_0_indices = layer3_indices[pred_0_mask]
            pred_1_indices = layer3_indices[pred_1_mask]
            
            final_actions[pred_0_indices] = "forward"
            final_actions[pred_1_indices] = "block"
            
            for idx in pred_0_indices:
                stopped_at_layer[str(idx)] = "layer3"
            for idx in pred_1_indices:
                stopped_at_layer[str(idx)] = "layer3"
            
            layer_stats["layer3"] = {
                "processed": len(layer3_sequences),
                "blocked": int(pred_1_mask.sum()),
                "forwarded": int(pred_0_mask.sum()),
                "time": elapsed_phase2
            }
            
            print(f"\n✅ Phase 2 completed in {elapsed_phase2:.2f}s ({elapsed_phase2/60:.1f} minutes)")
            print(f"   Layer 3 blocked: {int(pred_1_mask.sum()):,}")
            print(f"   Layer 3 forwarded: {int(pred_0_mask.sum()):,}")
            
            # Convert to predictions
            final_predictions = np.array([
                1 if action == "block" else 0 
                for action in final_actions
            ])
            
            # Compute metrics
            metrics = None
            per_layer_metrics = {}
            
            if labels is not None:
                metrics = compute_complete_metrics(labels, final_predictions)
                
                for layer_name in self.current_mode["layers"]:
                    indices = layer_processed_indices.get(layer_name, np.array([]))
                    if len(indices) == 0:
                        continue
                    
                    layer_preds = layer_predictions[layer_name][indices]
                    layer_labels = labels[indices]
                    
                    per_layer_metrics[layer_name] = compute_complete_metrics(
                        layer_labels,
                        layer_preds
                    )
            
            elapsed_total = phase1_results["time_phase1"] + elapsed_phase2
            
            # Flow analysis
            flow_data = analyze_flow(layer_stats, n_samples)
            flow_diagram = generate_flow_diagram_data(layer_stats, n_samples)
            
            # Final response
            response = {
                "test_mode": self.current_mode["name"],
                "test_mode_id": self.current_mode_id,
                "strategy": "chained",
                "phase": 2,
                "status": "completed",
                "predictions": final_predictions,
                "actions": final_actions.tolist(),
                "stopped_at": stopped_at_layer,
                "num_samples": n_samples,
                "num_blocked": int((final_actions == "block").sum()),
                "num_forwarded": int((final_actions == "forward").sum()),
                "time_phase1": phase1_results["time_phase1"],
                "time_phase2": elapsed_phase2,
                "time_total": elapsed_total,
                "layer_stats": layer_stats,
                "flow_analysis": flow_data,
                "flow_diagram": flow_diagram,
                "metrics": metrics,
                "per_layer_metrics": per_layer_metrics
            }
            
            if return_details:
                response["layer_predictions"] = {k: v.tolist() for k, v in layer_predictions.items()}
                if layer_probabilities:
                    response["layer_probabilities"] = {k: v.tolist() for k, v in layer_probabilities.items()}
            
            print("\n✅ Full evaluation completed!")
            
            return response



    def _test_early_exit(
        self,
        sequences: List[str],
        labels: Optional[np.ndarray],
        return_details: bool
    ) -> Dict:
        """
        Traditional early exit: Stop at first layer that detects attack
        """
        n_samples = len(sequences)
        final_predictions = np.zeros(n_samples, dtype=int)
        remaining_indices = np.arange(n_samples)
        layer_stats = {}
        
        start_time_total = time.time()
        
        for layer_name in self.current_mode["layers"]:
            if layer_name not in self.layers:
                continue
            
            if len(remaining_indices) == 0:
                break
            
            layer = self.layers[layer_name]
            remaining_sequences = [sequences[i] for i in remaining_indices]
            
            start_time = time.time()
            result = layer.predict(remaining_sequences)
            elapsed = time.time() - start_time
            
            predictions = result["predictions"]
            
            # Mark detected as attacks
            detected_mask = (predictions == 1)
            detected_indices = remaining_indices[detected_mask]
            final_predictions[detected_indices] = 1
            
            # Update remaining (only benign continue)
            remaining_mask = (predictions == 0)
            remaining_indices = remaining_indices[remaining_mask]
            
            layer_stats[layer_name] = {
                "processed": len(remaining_sequences),
                "detected": int(detected_mask.sum()),
                "remaining": len(remaining_indices),
                "time": elapsed
            }
        
        elapsed_total = time.time() - start_time_total
        
        # Compute metrics
        metrics = None
        if labels is not None:
            metrics = compute_complete_metrics(labels, final_predictions)
        
        response = {
            "test_mode": self.current_mode["name"],
            "test_mode_id": self.current_mode_id,
            "strategy": "early_exit",
            "predictions": final_predictions,
            "num_samples": n_samples,
            "num_detected": int(final_predictions.sum()),
            "detection_rate": float(final_predictions.mean()),
            "time": elapsed_total,
            "layer_stats": layer_stats
        }
        
        if metrics is not None:
            response["metrics"] = metrics
        
        return response
    
    def _test_ensemble(
        self,
        sequences: List[str],
        labels: Optional[np.ndarray],
        return_details: bool
    ) -> Dict:
        """
        Ensemble: All layers process all samples, combine predictions
        """
        n_samples = len(sequences)
        all_predictions = []
        layer_stats = {}
        
        start_time_total = time.time()
        
        # Collect predictions from all layers
        for layer_name in self.current_mode["layers"]:
            if layer_name not in self.layers:
                continue
            
            layer = self.layers[layer_name]
            
            start_time = time.time()
            result = layer.predict(sequences)
            elapsed = time.time() - start_time
            
            all_predictions.append(result["predictions"])
            
            layer_stats[layer_name] = {
                "processed": n_samples,
                "detected": int(result["predictions"].sum()),
                "detection_rate": float(result["predictions"].mean()),
                "time": elapsed
            }
        
        all_predictions = np.array(all_predictions)
        
        # Combine predictions based on ensemble mode
        ensemble_mode = self.current_mode.get("ensemble_mode", "or")
        
        if ensemble_mode == "or":
            final_predictions = (all_predictions.sum(axis=0) > 0).astype(int)
        elif ensemble_mode == "and":
            final_predictions = (all_predictions.sum(axis=0) == len(all_predictions)).astype(int)
        elif ensemble_mode == "vote":
            final_predictions = (all_predictions.sum(axis=0) > len(all_predictions) / 2).astype(int)
        else:
            raise ValueError(f"Unknown ensemble mode: {ensemble_mode}")
        
        elapsed_total = time.time() - start_time_total
        
        # Compute metrics
        metrics = None
        if labels is not None:
            metrics = compute_complete_metrics(labels, final_predictions)
        
        response = {
            "test_mode": self.current_mode["name"],
            "test_mode_id": self.current_mode_id,
            "strategy": "ensemble",
            "ensemble_mode": ensemble_mode,
            "predictions": final_predictions,
            "num_samples": n_samples,
            "num_detected": int(final_predictions.sum()),
            "detection_rate": float(final_predictions.mean()),
            "time": elapsed_total,
            "layer_stats": layer_stats
        }
        
        if metrics is not None:
            response["metrics"] = metrics
        
        if return_details:
            response["all_layer_predictions"] = all_predictions.tolist()
        
        return response
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def detect_single(self, sequence: str, label: Optional[int] = None) -> Tuple[bool, Dict]:
        """Detect single sequence"""
        labels = np.array([label]) if label is not None else None
        result = self.predict([sequence], labels=labels, return_details=True)
        return bool(result["predictions"][0]), result
    
    def list_test_modes(self) -> str:
        """List all available test modes"""
        lines = []
        lines.append("\n" + "="*80)
        lines.append("AVAILABLE TEST MODES")
        lines.append("="*80)
        
        for mode_id, mode in sorted(self.all_test_modes.items()):
            status = "✅" if mode.get("enabled", True) else "❌"
            lines.append(f"\n{status} Mode {mode_id}: {mode['name']}")
            lines.append(f"   Description: {mode['description']}")
            lines.append(f"   Strategy: {mode['strategy']}")
            lines.append(f"   Layers: {' → '.join(mode['layers'])}")
        
        lines.append("\n" + "="*80)
        return "\n".join(lines)
    
    def __call__(self, sequences: List[str], labels: Optional[np.ndarray] = None) -> Dict:
        """Shortcut for predict"""
        return self.predict(sequences, labels=labels)
