# ============================================================================
# FILE: detectors/__init__.py (CORRECTED)
# ============================================================================

from .layer1_detector import Layer1Detector  # AE only
from .layer2_detector import Layer2Detector  # Classifier
from .layer3_detector import Layer3Detector  # Placeholder
from .pipeline import DetectionPipeline

__all__ = [
    "Layer1Detector",
    "Layer2Detector",
    "Layer3Detector",
    "DetectionPipeline"
]
