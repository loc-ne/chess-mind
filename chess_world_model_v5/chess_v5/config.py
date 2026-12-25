"""Configuration & Presets for Chess Mind V5 (Parts 1, 2, 3)."""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class V5Config:
    # Core dimensions (AE: d_head = 32 fixed)
    d_model: int = 256
    n_sq_layers: int = 8
    n_heads: int = 8
    d_ff: int = 512
    num_registers: int = 7

    # Input dimensions (W: 19 cur + 92 hist; rule: 16 base + 2 nhist/has_hist)
    in_square_dim: int = 19
    in_hist_dim: int = 92
    in_rule_dim: int = 18

    # GAB [V] & Attack Graph [A]
    gab_mode: str = "chessformer"     # "none" | "static" | "dynamic" | "chessformer"
    gab_per_layer: bool = False
    d_gab_sq: int = 32
    d_gab_basis: int = 32
    use_attack_bias: bool = True
    n_atk_channels: int = 7

    # Transformer block upgrades [AC, AD, AG]
    use_gated_attn: bool = True
    use_value_residual: bool = True
    use_mup: bool = True
    d_base: int = 256
    l_base: int = 8

    # History [W]
    use_history: bool = True
    history_dropout: float = 0.15

    # Prophylaxis circuit [F]
    threat_mode: str = "feedback"     # "none" | "aux" | "feedback"
    threat_layer_idx: int = 5

    # Move-Token Reasoning + SEE [D] & Action-Value [R]
    use_move_reasoning: bool = True
    d_move: int = 128
    n_move_heads: int = 4
    d_ff_move: int = 256
    move_feat_dim: int = 31
    policy_proj: int = 128
    value_bins: int = 64

    # Aux heads (Part 2: E, Q, Z — 0ms inference overhead)
    use_future_head: bool = True
    use_multimove_head: bool = True
    use_concepts_head: bool = True

    # Head moves-left (số nửa nước còn lại, thang log1p), giữ cả lúc suy luận để search dùng. Mặc định tắt: checkpoint cũ không có
    use_moves_left: bool = False
    # Head policy mềm (chỉ lúc train): học nhãn Leela làm phẳng pi^(1/4) => phân biệt cả các nước gần ngang nhau. Mặc định tắt
    use_soft_policy: bool = False
    # Optimistic policy (KataGo): policy học nặng ở các thế mà điểm ngắn hạn tốt hơn hẳn model tưởng. Cần nhãn trong data. Mặc định tắt
    use_optimistic: bool = False
    # Mắt mở từng tầng: mỗi tầng (từ tầng 2) tính lại bản đồ chú ý động từ những gì ĐANG nghĩ, như smolgen của Leela.
    # Cộng thêm vào bản đồ chung, khởi tạo 0 => gắn vào checkpoint cũ thì lúc đầu ra y hệt. Mặc định tắt
    use_bias_refresh: bool = False
    d_refresh_sq: int = 8
    d_refresh_hidden: int = 128
    # Đồ thị ý định: giữa thân, nháp nước mình muốn đi + nước địch đáp, thành đường nối chú ý cho các tầng sau. Khởi tạo 0. Mặc định tắt
    use_intent: bool = False
    intent_layer: int = 5

    @property
    def total_tokens(self) -> int:
        return 64 + 1 + self.num_registers

    @property
    def width_mult(self) -> float:
        return self.d_model / float(self.d_base)

    @property
    def depth_mult(self) -> float:
        return self.n_sq_layers / float(self.l_base)


PRESETS = {
    "tiny": dict(
        d_model=64,
        n_sq_layers=2,
        n_heads=2,
        d_ff=128,
        d_gab_sq=8,
        d_gab_basis=8,
        threat_layer_idx=0,
        d_move=32,
        n_move_heads=2,
        d_ff_move=64,
        policy_proj=32,
    ),
    "mini": dict(
        d_model=256,
        n_sq_layers=8,
        n_heads=8,
        d_ff=512,
        d_gab_sq=16,
        d_gab_basis=16,
        threat_layer_idx=4,
        d_move=128,
        n_move_heads=4,
        d_ff_move=256,
        policy_proj=128,
    ),
    "pro_v2": dict(
        d_model=512,
        n_sq_layers=10,
        n_heads=16,
        d_ff=1024,
        d_gab_sq=32,
        d_gab_basis=32,
        threat_layer_idx=5,
        d_move=256,
        n_move_heads=8,
        d_ff_move=512,
        policy_proj=128,
    ),
}


def make_config(preset: str = "mini", **flags) -> V5Config:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}, expected one of {tuple(PRESETS)}")
    merged = {**PRESETS[preset], **flags}
    return V5Config(**merged)
