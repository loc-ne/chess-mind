"""
Chess World Model — Phase 2 (v3.2 Parity-Verified & Go-Live Ready)
100% channel-aligned with `chess_wm/dataset.py`, `rust_loader/src/lib.rs`,
`chess_wm/action_space.py`, and `chess_wm/model.py`.
"""
import os
import sys

_V31_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "chess_world_model_v3.1"))
if os.path.isdir(_V31_DIR) and _V31_DIR not in sys.path:
    sys.path.insert(0, _V31_DIR)

from .config import Phase2Config
from .utils import (
    load_phase1_checkpoint,
    ActionCodec,
    BoardFeatureEncoder,
    hl_gauss_targets,
    hl_gauss_stats,
    cp_to_win_prob,
    win_prob_to_cp,
    GPUZobristHasher,
)
from .data_stream import Phase2RootParquetDataset
from .pondering import LatentPonderingModule, ConceptBottleneckProbes
from .mcts_arena import StaticTensorGumbelMCTS, MCTSOutput
from .replay_buffer import PrioritizedSurpriseReplayBuffer
from .async_oracle import AsyncStockfishOracle
from .losses import apply_asymmetric_physics_freeze, Phase2Loss
from .qwen_bridge import (
    SymbolicEvidencePacket,
    SearchEvidenceExtractor,
    QwenLatentAdapter,
    CitationGuard,
    ChessCoachEngine,
)

__all__ = [
    "Phase2Config",
    "load_phase1_checkpoint",
    "ActionCodec",
    "BoardFeatureEncoder",
    "hl_gauss_targets",
    "hl_gauss_stats",
    "cp_to_win_prob",
    "win_prob_to_cp",
    "GPUZobristHasher",
    "Phase2RootParquetDataset",
    "LatentPonderingModule",
    "ConceptBottleneckProbes",
    "StaticTensorGumbelMCTS",
    "MCTSOutput",
    "PrioritizedSurpriseReplayBuffer",
    "AsyncStockfishOracle",
    "apply_asymmetric_physics_freeze",
    "Phase2Loss",
    "SymbolicEvidencePacket",
    "SearchEvidenceExtractor",
    "QwenLatentAdapter",
    "CitationGuard",
    "ChessCoachEngine",
]
