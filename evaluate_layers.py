# ============================================================================
# FILE: evaluate_layers.py (FIXED for 2-phase execution)
# ============================================================================

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from tqdm.auto import tqdm
import sys
import warnings

from detectors.pipeline import DetectionPipeline
from utils.metrics import format_metrics_table, compare_metrics
from utils.flow_analyzer import format_flow_report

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
    test_mode: int = None,
    checkpoint_dir: Optional[str] = None,     # 🆕 NEW
    resume_from_phase1: bool = False,         # 🆕 NEW
    phase1_only: bool = False                 # 🆕 NEW
) -> Dict:
    """
    ✅ FIXED: Evaluate with 2-phase support
    
    Args:
        config_path: Path to config file
        test_data: Test data
        test_labels: Ground truth labels
        test_mode: Test mode ID
        checkpoint_dir: Directory for checkpoints
        resume_from_phase1: Resume from Phase 1 checkpoint
        phase1_only: Stop after Phase 1 (for chained with layer3)
    
    Returns:
        Evaluation results
    """
    print("\n" + "="*80)
    print(f"⚙️  EVALUATING CONFIGURATION")
    print("="*80)
    print(f"   Config: {config_path}")
    if test_mode is not None:
        print(f"   Test mode: {test_mode}")
    if resume_from_phase1:
        print(f"   Mode: Phase 2 (resuming)")
    elif phase1_only:
        print(f"   Mode: Phase 1 only")
    print("")
    
    # Initialize pipeline
    pipeline = DetectionPipeline(
        config_path=str(config_path),
        test_mode=test_mode
    )
    
    # Extract sequences
    sequences = [d["sequence"] for d in test_data]
    
    # Check strategy and layers
    strategy = pipeline.current_mode["strategy"]
    layers = pipeline.current_mode["layers"]
    uses_layer3 = "layer3" in layers
    is_chained = (strategy == "chained")
    
    # ========================================================================
    # CHAINED STRATEGY WITH LAYER 3: 2-phase execution
    # ========================================================================
    
    if is_chained and uses_layer3:
        if not resume_from_phase1:
            # PHASE 1: Run fast layers only
            print(f"\n🚀 PHASE 1: Fast screening (Layer 1 → Layer 2)")
            print(f"   Processing {len(sequences):,} samples...")
            
            result = pipeline.predict(
                sequences=sequences,
                labels=test_labels,
                return_details=True,
                checkpoint_dir=checkpoint_dir,
                resume_from_phase1=False  # Start fresh
            )
            
            # Check if Phase 1 is incomplete
            if result.get("status") == "incomplete":
                print(f"\n⏸️  Phase 1 completed, awaiting Phase 2")
                
                if not phase1_only:
                    # Ask user if they want to continue
                    print("\n" + "="*80)
                    print("❓ Continue with Phase 2 now? (Layer 3 processing)")
                    print(f"   Pending samples: {result['n_pending']:,}")
                    print(f"   Estimated time: ~{result['n_pending'] * 2.5 / 60:.1f} minutes")
                    print("="*80)
                    
                    response = input("\nContinue? [y/N]: ").strip().lower()
                    
                    if response == 'y':
                        print("\n🚀 Starting Phase 2...")
                        
                        # PHASE 2: Run Layer 3
                        result = pipeline.predict(
                            sequences=sequences,
                            labels=test_labels,
                            return_details=True,
                            checkpoint_dir=checkpoint_dir,
                            resume_from_phase1=True
                        )
                    else:
                        print("\n⏸️  Stopping after Phase 1")
                        print(f"   To resume later, run with --resume-phase1")
                        return result
                else:
                    print("\n⏸️  Phase 1 only mode - stopping here")
                    return result
            
            return result
        
        else:
            # PHASE 2: Resume from checkpoint
            print(f"\n🔄 PHASE 2: Resuming from checkpoint")
            print(f"   Loading Phase 1 results...")
            
            result = pipeline.predict(
                sequences=sequences,
                labels=test_labels,
                return_details=True,
                checkpoint_dir=checkpoint_dir,
                resume_from_phase1=True
            )
            
            return result
    
    # ========================================================================
    # OTHER STRATEGIES: Standard execution
    # ========================================================================
    
    else:
        print(f"\n🔍 Running detection on {len(sequences):,} samples...")
        print(f"   Strategy: {strategy}")
        print(f"   Layers: {' → '.join(layers)}")
        
        # Standard batch processing
        if strategy == "individual":
            # Single layer - can use batching
            result = pipeline.predict(
                sequences=sequences,
                labels=test_labels,
                return_details=True
            )
        
        elif strategy in ["chained", "early_exit"]:
            # Multi-layer sequential (no layer3)
            # Process in batches for progress tracking
            
            batch_size = 32
            all_predictions = []
            
            print(f"   Using batch processing (batch_size={batch_size})")
            
            for i in tqdm(range(0, len(sequences), batch_size), 
                         desc="Processing", unit="batch"):
                batch_seqs = sequences[i:i+batch_size]
                batch_labels = test_labels[i:i+batch_size] if test_labels is not None else None
                
                batch_result = pipeline.predict(
                    sequences=batch_seqs,
                    labels=batch_labels,
                    return_details=False
                )
                all_predictions.extend(batch_result["predictions"])
            
            # Compute final metrics
            print("\n📊 Computing final metrics...")
            result = pipeline.predict(
                sequences=sequences,
                labels=test_labels,
                return_details=True
            )
        
        elif strategy == "ensemble":
            # Ensemble - all layers run on full set
            result = pipeline.predict(
                sequences=sequences,
                labels=test_labels,
                return_details=True
            )
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return result


def print_results(results: Dict):
    """Print evaluation results"""
    print("\n" + "="*80)
    print("📊 EVALUATION RESULTS")
    print("="*80)
    
    # Phase info (if applicable)
    if "phase" in results:
        status = results.get("status", "completed")
        print(f"\nPhase: {results['phase']} ({status})")
    
    # Test mode info
    print(f"\nTest Mode: {results['test_mode']} (ID: {results['test_mode_id']})")
    print(f"Strategy: {results['strategy']}")
    
    # Phase 1 incomplete warning
    if results.get("status") == "incomplete":
        print("\n⚠️  Phase 1 only - evaluation incomplete")
        print(f"   Samples decided: {results.get('n_decided', 0):,}")
        print(f"   Pending Layer 3: {results.get('n_pending', 0):,}")
        print(f"\nTo complete evaluation, run with --resume-phase1")
        return
    
    # Overall metrics
    if "metrics" in results:
        print("\n" + format_metrics_table(results["metrics"]))
    
    # Time breakdown (if 2-phase)
    if "time_phase1" in results and "time_phase2" in results:
        print("\n" + "="*80)
        print("TIME BREAKDOWN")
        print("="*80)
        print(f"   Phase 1 (L1+L2): {results['time_phase1']:.2f}s")
        print(f"   Phase 2 (L3):    {results['time_phase2']:.2f}s")
        print(f"   Total:           {results['time_total']:.2f}s")
    
    # Layer statistics
    if "layer_stats" in results:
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
    
    # Flow analysis
    if "flow_analysis" in results:
        print("\n" + format_flow_report(results["flow_analysis"]))
    
    # Per-layer metrics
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
  # Run Phase 1 only (for modes with layer3)
  python evaluate_layers.py --test-data test.jsonl --test-mode 11 --phase1-only
  
  # Run Phase 2 (resume from checkpoint)
  python evaluate_layers.py --test-data test.jsonl --test-mode 11 --resume-phase1
  
  # Run both phases automatically (with confirmation)
  python evaluate_layers.py --test-data test.jsonl --test-mode 11
  
  # Standard evaluation (modes without layer3)
  python evaluate_layers.py --test-data test.jsonl --test-mode 1
        """
    )
    
    parser.add_argument("--test-data", type=str, required=False)
    parser.add_argument("--config", type=str, default="config/detection_config.yaml")
    parser.add_argument("--test-mode", type=int, default=None)
    parser.add_argument("--test-modes", type=int, nargs="+", default=None)
    parser.add_argument("--output", type=str, default="results/evaluation_results.json")
    parser.add_argument("--list-modes", action="store_true")
    parser.add_argument("--compare", action="store_true")
    
    # 🆕 NEW: 2-phase options
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="results/checkpoints",
        help="Directory for Phase 1/2 checkpoints"
    )
    parser.add_argument(
        "--phase1-only",
        action="store_true",
        help="Stop after Phase 1 (for chained modes with layer3)"
    )
    parser.add_argument(
        "--resume-phase1",
        action="store_true",
        help="Resume from Phase 1 checkpoint to run Phase 2"
    )
    
    args = parser.parse_args()
    
    config_path = Path(args.config)
    
    if args.list_modes:
        list_test_modes(config_path)
        return
    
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
    
    # Evaluate
    if args.test_modes:
        # Multiple modes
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
                    test_mode=mode_id,
                    checkpoint_dir=args.checkpoint_dir,
                    resume_from_phase1=args.resume_phase1,
                    phase1_only=args.phase1_only
                )
                
                print_results(results)
                
                output_path = Path(args.output).parent / f"mode_{mode_id}_results.json"
                save_results(results, output_path)
                
                all_results[mode_id] = results
                
            except Exception as e:
                print(f"\n❌ Error evaluating mode {mode_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if args.compare and len(all_results) > 1:
            print("\n" + "="*80)
            print("📊 COMPARISON ACROSS TEST MODES")
            print("="*80)
            
            mode_names = [f"Mode {mid}" for mid in all_results.keys()]
            metrics_list = [res["metrics"] for res in all_results.values() 
                           if "metrics" in res and res.get("status") != "incomplete"]
            
            if metrics_list:
                print("\n" + compare_metrics(metrics_list, mode_names))
        
        combined_output = Path(args.output).parent / "all_modes_comparison.json"
        save_results(all_results, combined_output)
    
    else:
        # Single mode
        results = evaluate_configuration(
            config_path=config_path,
            test_data=test_data,
            test_labels=test_labels,
            test_mode=args.test_mode,
            checkpoint_dir=args.checkpoint_dir,
            resume_from_phase1=args.resume_phase1,
            phase1_only=args.phase1_only
        )
        
        print_results(results)
        
        output_path = Path(args.output)
        save_results(results, output_path)
    
    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETED")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
