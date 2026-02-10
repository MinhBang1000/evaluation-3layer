# ============================================================================
# FILE: evaluate_layers.py
# Evaluate detection layers with different test modes
# ============================================================================

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, List
from tqdm.auto import tqdm
import sys
import warnings

from detectors.pipeline import DetectionPipeline
from utils.metrics import format_metrics_table, compare_metrics
from utils.flow_analyzer import format_flow_report

# Suppress sklearn warnings for single-sample metrics
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


def load_jsonl(path: Path) -> List[Dict]:
    """Load JSONL file"""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line.strip()))
    return data


def evaluate_configuration(
    config_path: Path,
    test_data: List[Dict],
    test_labels: np.ndarray,
    test_mode: int = None
) -> Dict:
    """
    Evaluate a configuration on test data
    
    Args:
        config_path: Path to config file
        test_data: Test data (list of dicts with 'sequence' key)
        test_labels: Ground truth labels
        test_mode: Test mode ID to use (overrides config)
    
    Returns:
        Evaluation results dictionary
    """
    print("\n" + "="*80)
    print(f"⚙️  EVALUATING CONFIGURATION")
    print("="*80)
    print(f"   Config: {config_path}")
    if test_mode is not None:
        print(f"   Test mode override: {test_mode}")
    print("")
    
    # Initialize pipeline
    pipeline = DetectionPipeline(
        config_path=str(config_path),
        test_mode=test_mode
    )
    
    # Extract sequences
    sequences = [d["sequence"] for d in test_data]
    
    # Check if Layer 3 is being used
    uses_layer3 = "layer3" in [layer.lower() for layer in pipeline.config.get("layers", [])]
    
    # Run detection
    print(f"\n🔍 Running detection on {len(sequences)} samples...")
    
    if uses_layer3:
        # Layer 3: Process sample by sample WITHOUT computing metrics per sample
        print("   Note: Layer 3 detected - processing sequentially (overnight mode)")
        print("   Estimated time: ~2-3 hours for 5445 samples")
        
        # Get layer directly to avoid per-sample metrics computation
        layer = pipeline.layers["layer3"]
        predictions_list = []
        
        # Process each sample, collect predictions only
        for i in tqdm(range(len(sequences)), desc="Detecting", unit="sample"):
            seq = sequences[i]
            
            # Call layer.predict directly (no metrics, just predictions)
            result = layer.predict([seq])
            predictions_list.extend(result["predictions"])
        
        predictions = np.array(predictions_list)
        
        # Compute final metrics on all predictions at once
        print("\n📊 Computing final metrics...")
        final_result = pipeline.predict(sequences, labels=test_labels, return_details=True)
        
    else:
        # Layer 1/2: Use batching with progress bar
        predictions_list = []
        batch_size = 32
        
        for i in tqdm(range(0, len(sequences), batch_size), desc="Detecting", unit="batch"):
            batch_seqs = sequences[i:i+batch_size]
            batch_labels = test_labels[i:i+batch_size] if test_labels is not None else None
            
            # For individual batches, just get predictions
            result = pipeline.predict(batch_seqs, labels=batch_labels, return_details=False)
            predictions_list.extend(result["predictions"])
        
        predictions = np.array(predictions_list)
        
        # Compute final metrics on all predictions
        print("\n📊 Computing final metrics...")
        final_result = pipeline.predict(sequences, labels=test_labels, return_details=True)
    
    print("\n✅ Evaluation completed")
    
    return final_result


def print_results(results: Dict):
    """Print evaluation results"""
    print("\n" + "="*80)
    print("📊 EVALUATION RESULTS")
    print("="*80)
    
    # Test mode info
    print(f"\nTest Mode: {results['test_mode']} (ID: {results['test_mode_id']})")
    print(f"Strategy: {results['strategy']}")
    
    # Overall metrics
    if "metrics" in results:
        print("\n" + format_metrics_table(results["metrics"]))
    
    # Layer statistics
    print("\n" + "="*80)
    print("LAYER STATISTICS")
    print("="*80)
    
    for layer_name, stats in results["layer_stats"].items():
        print(f"\n📊 {layer_name}:")
        for key, value in stats.items():
            if key == "time":
                print(f"   {key}: {value:.2f}s")
            elif isinstance(value, (int, np.integer)):
                print(f"   {key}: {value:,}")
            elif isinstance(value, (float, np.floating)):
                print(f"   {key}: {value:.4f}")
            else:
                print(f"   {key}: {value}")
    
    # Flow analysis (if available)
    if "flow_analysis" in results:
        print("\n" + format_flow_report(results["flow_analysis"]))
    
    # Per-layer metrics (if available)
    if "per_layer_metrics" in results:
        print("\n" + "="*80)
        print("PER-LAYER METRICS")
        print("="*80)
        
        for layer_name, metrics in results["per_layer_metrics"].items():
            print(f"\n📊 {layer_name}:")
            cm = metrics["confusion_matrix"]
            print(f"   Accuracy:  {metrics['accuracy']:.4f}")
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall:    {metrics['recall']:.4f}")
            print(f"   F1 Score:  {metrics['f1_score']:.4f}")
            print(f"   TP: {cm['tp']}, TN: {cm['tn']}, FP: {cm['fp']}, FN: {cm['fn']}")
    
    print("\n" + "="*80)


def save_results(results: Dict, output_path: Path):
    """Save results to JSON file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    def convert_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: convert_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert_types(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")


def list_test_modes(config_path: Path):
    """List all available test modes"""
    pipeline = DetectionPipeline(config_path=str(config_path))
    print(pipeline.list_test_modes())


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate multi-layer detection system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate with default test mode from config
  python evaluate_layers.py --test-data processed/test_processed.jsonl
  
  # Evaluate with specific test mode
  python evaluate_layers.py --test-data processed/test_processed.jsonl --test-mode 1
  
  # List all available test modes
  python evaluate_layers.py --list-modes
  
  # Evaluate multiple test modes
  python evaluate_layers.py --test-data processed/test_processed.jsonl --test-modes 1 2 10
        """
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        required=False,
        help="Path to test data JSONL file"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/detection_config.yaml",
        help="Path to config file (default: config/detection_config.yaml)"
    )
    
    parser.add_argument(
        "--test-mode",
        type=int,
        default=None,
        help="Test mode ID to use (overrides config)"
    )
    
    parser.add_argument(
        "--test-modes",
        type=int,
        nargs="+",
        default=None,
        help="Multiple test mode IDs to evaluate"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="results/evaluation_results.json",
        help="Output path for results (default: results/evaluation_results.json)"
    )
    
    parser.add_argument(
        "--list-modes",
        action="store_true",
        help="List all available test modes and exit"
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare multiple test modes (use with --test-modes)"
    )
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    
    # List modes and exit
    if args.list_modes:
        list_test_modes(config_path)
        return
    
    # Validate required arguments
    if not args.test_data:
        parser.error("--test-data is required unless using --list-modes")
    
    test_data_path = Path(args.test_data)
    
    print("="*80)
    print("🔬 MULTI-LAYER DETECTION EVALUATION")
    print("="*80)
    
    # Load test data
    print(f"\n📂 Loading test data from {test_data_path}...")
    test_data = load_jsonl(test_data_path)
    test_labels = np.array([d["label"] for d in test_data])
    
    print(f"✅ Loaded {len(test_data):,} samples")
    print(f"   Benign: {(test_labels == 0).sum():,} ({(test_labels == 0).sum()/len(test_labels)*100:.1f}%)")
    print(f"   Malicious: {(test_labels == 1).sum():,} ({(test_labels == 1).sum()/len(test_labels)*100:.1f}%)")
    
    # Evaluate multiple test modes
    if args.test_modes:
        all_results = {}
        
        for mode_id in args.test_modes:
            print(f"\n{'#'*80}")
            print(f"# Test Mode {mode_id}")
            print(f"{'#'*80}")
            
            try:
                results = evaluate_configuration(
                    config_path=config_path,
                    test_data=test_data,
                    test_labels=test_labels,
                    test_mode=mode_id
                )
                
                print_results(results)
                
                # Save individual results
                output_path = Path(args.output).parent / f"mode_{mode_id}_results.json"
                save_results(results, output_path)
                
                all_results[mode_id] = results
                
            except Exception as e:
                print(f"\n❌ Error evaluating mode {mode_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Compare modes if requested
        if args.compare and len(all_results) > 1:
            print("\n" + "="*80)
            print("📊 COMPARISON ACROSS TEST MODES")
            print("="*80)
            
            mode_names = [f"Mode {mid}" for mid in all_results.keys()]
            metrics_list = [res["metrics"] for res in all_results.values() if "metrics" in res]
            
            if metrics_list:
                print("\n" + compare_metrics(metrics_list, mode_names))
        
        # Save combined results
        combined_output = Path(args.output).parent / "all_modes_comparison.json"
        save_results(all_results, combined_output)
        
    else:
        # Evaluate single test mode
        results = evaluate_configuration(
            config_path=config_path,
            test_data=test_data,
            test_labels=test_labels,
            test_mode=args.test_mode
        )
        
        print_results(results)
        
        # Save results
        output_path = Path(args.output)
        save_results(results, output_path)
    
    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETED")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
