"""Model configuration and presets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class ModelConfig:
    # Trunk
    d_model: int = 512
    n_layers: int = 10
    n_heads: int = 16
    d_ff: int = 1024
    num_registers: int = 7

    # Input planes: 19 per square now, 92 per square of history, 18 rule features (castling, en passant,
    # history length)
    in_square_dim: int = 19
    in_hist_dim: int = 92
    in_rule_dim: int = 18
    history_dropout: float = 0.15

    # Attention bias: geometry, learned basis, position-dependent mixture, and the exact attack graph
    d_bias_sq: int = 32
    n_bias_basis: int = 32
    n_attack_channels: int = 7

    # Opponent-threat circuit: read out after this layer and fed back into the trunk
    threat_layer: int = 5

    # Move head
    d_move: int = 256
    n_move_heads: int = 8
    d_ff_move: int = 512
    move_feat_dim: int = 31
    policy_proj: int = 128
    value_bins: int = 64

    # The four ideas studied in this repository; each can be switched off for ablations
    typed_ffn: bool = True  # one FFN per kind of square instead of a shared one
    ladder: bool = True  # own move <-> opposing reply, alternating attention
    cone: bool = True  # A -> B -> C look-ahead in the move head
    mid_cone: bool = True  # the same look-ahead halfway through the trunk, written back to the squares
    rule_features: bool = True  # exact chess rules as inputs; needs ladder, cone and mid_cone

    ladder_rounds: int = 3
    ladder_replies: int = 32
    cone_rounds: int = 2
    cone_width: tuple = (12, 4, 3)  # moves A, replies B, follow-ups C
    d_cone: int = 128
    mid_cone_layer: int = 5
    mid_cone_width: tuple = (8, 4, 2)
    pawn_layers: int = 3
    d_pawn: int = 128
    n_ray_layers: int = 2
    n_count_injections: int = 2

    # Training
    aux_every: int = 2  # run the expensive auxiliary losses every k steps, scaled by k
    final_policy_weight: float = 4.0  # policy loss weight reached at the end of the learning-rate decay

    def __post_init__(self) -> None:
        self.cone_width, self.mid_cone_width = tuple(self.cone_width), tuple(self.mid_cone_width)
        if self.rule_features and not (self.ladder and self.cone and self.mid_cone):
            raise ValueError("rule_features feeds the ladder and both cones: enable them too")
        if self.d_model % self.n_heads or self.d_move % self.n_move_heads:
            raise ValueError("width must be divisible by the number of heads")

    @property
    def total_tokens(self) -> int:
        return 64 + 1 + self.num_registers

    @property
    def width_mult(self) -> float:
        """Width relative to the 256-wide base model (muP)."""
        return self.d_model / 256.0

    @property
    def depth_mult(self) -> float:
        """Depth relative to the 8-layer base model (depth-muP)."""
        return self.n_layers / 8.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown config fields: {unknown}")
        return cls(**d)


PRESETS = {
    # For tests: trains on a laptop CPU
    "tiny": dict(
        d_model=64,
        n_layers=4,
        n_heads=2,
        d_ff=128,
        d_bias_sq=8,
        n_bias_basis=8,
        threat_layer=1,
        d_move=32,
        n_move_heads=2,
        d_ff_move=64,
        policy_proj=32,
        d_cone=32,
        mid_cone_layer=1,
        d_pawn=32,
        pawn_layers=1,
    ),
    # For quick ablations on one consumer GPU
    "mini": dict(
        d_model=256,
        n_layers=8,
        n_heads=8,
        d_ff=512,
        d_bias_sq=16,
        n_bias_basis=16,
        threat_layer=4,
        d_move=128,
        n_move_heads=4,
        d_ff_move=256,
    ),
    # The model reported in the README
    "base": dict(),
}

ABLATIONS = {
    "transformer": dict(typed_ffn=False, ladder=False, cone=False, mid_cone=False, rule_features=False),
    "typed_ffn": dict(ladder=False, cone=False, mid_cone=False, rule_features=False),
    "no_rules": dict(rule_features=False),
    "full": dict(),
}


def make_config(preset: str = "base", ablation: str = "full", **overrides) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}, expected one of {sorted(PRESETS)}")
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation {ablation!r}, expected one of {sorted(ABLATIONS)}")
    return ModelConfig(**{**PRESETS[preset], **ABLATIONS[ablation], **overrides})
