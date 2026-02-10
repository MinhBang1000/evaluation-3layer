# ============================================================================
# FILE: scripts/compare_modes.py
# Compare results from different test modes
# ============================================================================

import argparse
import json
from pathlib import Path
from typing import Dict, List
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.metrics import compare_metrics


def load_results(results_dir: Path) -> Dict[int, Dict]:
    """Load all mode results from directory"""
    results = {}
    
    for filepath in results_dir.glob("mode_*_results.json"):
        # Extract mode ID from filename
        mode_id = int(filepath.stem.split("_")[1])
        
        with open(filepath, 'r') as f:
            results[mode_id] = json.load(f)
    
    return results


def print_comparison_table(all_results: Dict[int, Dict]):
    """Print comparison table"""
    print("\n" + "="*100)
    print("TEST MODE COMPARISON")
    print("="*100)
    
    # Header
    print(f"\n{'Mode':<6} {'Name':<25} {'Strategy':<15} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8}")
    print("-" * 100)
    
    # Sort by mode ID
    for mode_id in sorted(all_results.keys()):
        result = all_results[mode_id]
        
        if "metrics" not in result:
            continue
        
        metrics = result["metrics"]
        
        print(
            f"{mode_id:<6} "
            f"{result['test_mode'][:24]:<25} "
            f"{result['strategy']:<15} "
            f"{metrics['accuracy']:<8.4f} "
            f"{metrics['precision']:<8.4f} "
            f"{metrics['recall']:<8.4f} "
            f"{metrics['f1_score']:<8.4f}"
        )
    
    print("="*100)
    
    # Detailed comparison
    metrics_list = []
    names = []
    
    for mode_id in sorted(all_results.keys()):
        if "metrics" in all_results[mode_id]:
            metrics_list.append(all_results[mode_id]["metrics"])
            names.append(f"Mode {mode_id}")
    
    if metrics_list:
        print("\n" + compare_metrics(metrics_list, names))


def main():
    parser = argparse.ArgumentParser(description="Compare test mode results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing mode results"
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    print("📊 Loading results...")
    all_results = load_results(results_dir)
    
    print(f"✅ Loaded {len(all_results)} test mode results")
    
    print_comparison_table(all_results)


if __name__ == "__main__":
    main()
