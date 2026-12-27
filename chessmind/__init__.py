"""ChessMind: learning to look ahead in a single forward pass."""

from .config import ABLATIONS, PRESETS, ModelConfig, make_config
from .model import ChessMindNet

__version__ = "1.0.0"
__all__ = ["ABLATIONS", "PRESETS", "ChessMindNet", "ModelConfig", "make_config"]
