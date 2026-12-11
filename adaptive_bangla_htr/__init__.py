"""Public API for the Adaptive Hybrid Bangla HTR package."""

from adaptive_bangla_htr.recognizer import BanglaHTR, RecognitionConfig
from backend.client import BanglaHTRClient
from engines.base import LinePrediction, OCRResult

__version__ = "1.0.0"

__all__ = [
    "BanglaHTR",
    "BanglaHTRClient",
    "LinePrediction",
    "OCRResult",
    "RecognitionConfig",
    "__version__",
]
