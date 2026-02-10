# ============================================================================
# FILE: run_detection.py
# Main script to run detection pipeline
# ============================================================================

import argparse
from pathlib import Path
from detectors.pipeline import DetectionPipeline
import json


def main():
    parser = argparse.ArgumentParser(description="Run multi-layer detection pipeline")
    parser.add_argument("--config", type=str, default="config/detection_config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--input", type=str, required=True,
                       help="Input text or file path")
    parser.add_argument("--mode", type=str, choices=["single", "file"], default="single",
                       help="Detection mode")
    parser.add_argument("--details", action="store_true",
                       help="Show detailed layer results")
    
    args = parser.parse_args()
    
    # Initialize pipeline
    print("\n🔧 Initializing detection pipeline...")
    pipeline = DetectionPipeline(config_path=args.config)
    
    # Detect
    if args.mode == "single":
        # Single sequence
        sequence = args.input
        
        print(f"\n📝 Input: {sequence[:100]}...")
        print(f"\n⚙️  Running detection...")
        
        is_attack, details = pipeline.detect_single(sequence)
        
        print(f"\n" + "="*80)
        print("DETECTION RESULT")
        print("="*80)
        print(f"   Verdict: {'🚨 ATTACK' if is_attack else '✅ BENIGN'}")
        
        if args.details and "layer_stats" in details:
            print(f"\n📊 Layer Statistics:")
            for layer_name, stats in details["layer_stats"].items():
                print(f"   {layer_name}:")
                for key, value in stats.items():
                    print(f"      {key}: {value}")
        
        print("="*80 + "\n")
    
    elif args.mode == "file":
        # File with multiple sequences
        input_path = Path(args.input)
        
        # Load sequences (assume JSONL with 'sequence' field)
        sequences = []
        with open(input_path, 'r') as f:
            for line in f:
                data = json.loads(line.strip())
                sequences.append(data["sequence"])
        
        print(f"\n📂 Loaded {len(sequences)} sequences from {input_path}")
        print(f"\n⚙️  Running detection...")
        
        result = pipeline.predict(sequences, return_details=args.details)
        
        print(f"\n" + "="*80)
        print("DETECTION RESULTS")
        print("="*80)
        print(f"   Total samples: {len(sequences)}")
        print(f"   Detected: {result['num_detected']}")
        print(f"   Detection rate: {result['detection_rate']:.2%}")
        
        if args.details and "layer_stats" in result:
            print(f"\n📊 Layer Statistics:")
            for layer_name, stats in result["layer_stats"].items():
                print(f"\n   {layer_name}:")
                for key, value in stats.items():
                    if isinstance(value, float):
                        print(f"      {key}: {value:.4f}")
                    else:
                        print(f"      {key}: {value}")
        
        print("="*80 + "\n")


if __name__ == "__main__":
    main()
