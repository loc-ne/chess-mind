"""Saving and loading checkpoints."""

from __future__ import annotations

import os
from typing import Any

import torch

from .config import ModelConfig
from .model import ChessMindNet


def save(obj: dict[str, Any], path: str) -> None:
    """Atomic: an interrupted save never destroys the previous checkpoint."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(path: str, device="cpu") -> ChessMindNet:
    """Loads the EMA weights for inference. Accepts full and inference-only checkpoints."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ChessMindNet(ModelConfig.from_dict(ck["config"]))
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    missing = [k for k in missing if not k.startswith("aux_heads.")]
    if missing or unexpected:
        raise ValueError(f"{path} does not match its config: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return model.to(device).eval()
