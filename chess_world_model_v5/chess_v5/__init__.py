"""Chess Mind V5 — Breakthrough H100 Architecture Package."""
from .config import PRESETS, V5Config, make_config
from .model import ChessModelV5
from .losses import V5LossSuite
from .optim import MuonAdamW, wsd_lr_scale

__all__ = [
    "V5Config",
    "PRESETS",
    "make_config",
    "ChessModelV5",
    "V5LossSuite",
    "MuonAdamW",
    "wsd_lr_scale",
]
