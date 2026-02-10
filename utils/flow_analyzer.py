# ============================================================================
# FILE: utils/flow_analyzer.py
# Analyze detection flow through layers
# ============================================================================

import numpy as np
from typing import Dict, List


def analyze_flow(layer_stats: Dict, total_samples: int) -> Dict:
    """
    Analyze sample flow through detection layers
    
    Args:
        layer_stats: Statistics from each layer
        total_samples: Total input samples
    
    Returns:
        Flow analysis dictionary
    """
    flow_data = {
        "total_input": total_samples,
        "layers": []
    }
    
    for layer_name, stats in layer_stats.items():
        layer_flow = {
            "layer": layer_name,
            "processed": stats.get("processed", 0),
            "detected": stats.get("detected", 0) or stats.get("confirmed_attacks", 0),
            "passed": stats.get("remaining", 0) or stats.get("corrected_false_positives", 0),
            "percentage_detected": 0.0,
            "percentage_passed": 0.0
        }
        
        processed = layer_flow["processed"]
        if processed > 0:
            layer_flow["percentage_detected"] = (layer_flow["detected"] / processed) * 100
            layer_flow["percentage_passed"] = (layer_flow["passed"] / processed) * 100
        
        flow_data["layers"].append(layer_flow)
    
    # Calculate totals
    total_blocked = sum(layer["detected"] for layer in flow_data["layers"])
    total_passed = total_samples - total_blocked
    
    flow_data["total_blocked"] = total_blocked
    flow_data["total_passed"] = total_passed
    flow_data["block_rate"] = (total_blocked / total_samples) * 100 if total_samples > 0 else 0
    
    return flow_data


def generate_flow_diagram_data(layer_stats: Dict, total_samples: int) -> Dict:
    """
    Generate data for flow diagram visualization
    
    Returns:
        {
            "nodes": [{"id": "...", "label": "...", "type": "..."}],
            "edges": [{"from": "...", "to": "...", "label": "..."}]
        }
    """
    nodes = []
    edges = []
    
    # Input node
    nodes.append({
        "id": "input",
        "label": f"Input: {total_samples}",
        "type": "start",
        "count": total_samples
    })
    
    previous_node = "input"
    remaining = total_samples
    
    # Layer nodes and edges
    for i, (layer_name, stats) in enumerate(layer_stats.items()):
        # Layer node
        layer_id = f"layer{i+1}"
        nodes.append({
            "id": layer_id,
            "label": f"{layer_name}: {stats.get('processed', 0)} samples",
            "type": "detector",
            "count": stats.get("processed", 0)
        })
        
        # Edge from previous to current layer
        edges.append({
            "from": previous_node,
            "to": layer_id,
            "label": str(stats.get("processed", 0)),
            "count": stats.get("processed", 0)
        })
        
        # Detected samples (blocked)
        detected = stats.get("detected", 0) or stats.get("confirmed_attacks", 0)
        if detected > 0:
            blocked_id = f"blocked{i+1}"
            if blocked_id not in [n["id"] for n in nodes]:
                nodes.append({
                    "id": blocked_id,
                    "label": f"Blocked: {detected}",
                    "type": "end_blocked",
                    "count": detected
                })
            
            edges.append({
                "from": layer_id,
                "to": blocked_id,
                "label": f"{detected} (blocked)",
                "count": detected,
                "color": "red"
            })
        
        # Passed samples
        passed = stats.get("remaining", 0) or stats.get("corrected_false_positives", 0)
        remaining = passed
        previous_node = layer_id
    
    # Final passed node
    if remaining > 0:
        nodes.append({
            "id": "passed",
            "label": f"Passed: {remaining}",
            "type": "end_passed",
            "count": remaining
        })
        
        edges.append({
            "from": previous_node,
            "to": "passed",
            "label": f"{remaining} (allowed)",
            "count": remaining,
            "color": "green"
        })
    
    return {
        "nodes": nodes,
        "edges": edges
    }


def format_flow_report(flow_data: Dict) -> str:
    """Format flow analysis as readable report"""
    lines = []
    lines.append("=" * 80)
    lines.append("DETECTION FLOW ANALYSIS")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Total Input: {flow_data['total_input']} samples")
    lines.append("")
    
    for layer in flow_data["layers"]:
        lines.append(f"📊 {layer['layer']}:")
        lines.append(f"   Processed: {layer['processed']}")
        lines.append(f"   Detected:  {layer['detected']} ({layer['percentage_detected']:.1f}%)")
        lines.append(f"   Passed:    {layer['passed']} ({layer['percentage_passed']:.1f}%)")
        lines.append("")
    
    lines.append(f"✅ Final Result:")
    lines.append(f"   Total Blocked: {flow_data['total_blocked']} ({flow_data['block_rate']:.1f}%)")
    lines.append(f"   Total Passed:  {flow_data['total_passed']} ({100-flow_data['block_rate']:.1f}%)")
    lines.append("=" * 80)
    
    return "\n".join(lines)
