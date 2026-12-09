from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Phase2Config:
    # --- Paths & Model ---
    phase1_ckpt: str = "./checkpoints_v3.1/ckpt_k6_final.pt"
    train_parquet: str = "./dataset_split/train_wm.parquet"
    val_parquet: str = "./dataset_split/val_wm.parquet"
    out_dir: str = "./checkpoints_phase2_v3.2"
    preset: str = "compact"
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    seed: int = 42

    # --- 1. Gumbel Latent MCTS (Static Tensor Arena on GPU) ---
    batch_games: int = 128          # Parallel root positions expanded simultaneously on GPU
    num_simulations: int = 32       # Simulations per root (Gumbel guarantees monotonic improvement at 16-64)
    gumbel_top_k: int = 16          # Top-m candidates for Sequential Halving at root
    max_depth: int = 18             # Max search depth (enabled by Periodic Snap-to-Manifold)
    c_visit: float = 50.0           # Gumbel MuZero sigma(Q) visit constant
    c_scale: float = 1.0            # Gumbel MuZero sigma(Q) scale
    c_puct_base: float = 1.25       # Base PUCT exploration constant
    legal_logit_thresh: float = 0.0 # Threshold on legal_logits (>0 => prob > 0.5)

    # --- 2. Distributional Uncertainty-Driven MCTS (HL-Gauss 64 bins) ---
    var_puct_scale: float = 2.0
    high_uncertainty_var_thresh: float = 0.045
    uncertainty_backup_eps: float = 0.01

    # --- 3. Periodic Snap-to-Manifold & History-Aware Zobrist DAG ---
    snap_interval: int = 6
    use_transposition_dag: bool = True
    enable_snap_to_manifold: bool = True

    # --- 4. Asymmetric Physics Freeze + KL Anchor + Surprise Weighting ---
    freeze_encoder: bool = True
    freeze_dynamics: bool = True
    unfreeze_last_dyn_layers: int = 0
    freeze_aux_heads: bool = True
    kl_beta: float = 0.05
    surprise_gamma: float = 2.0
    surprise_clip: Tuple[float, float] = (0.2, 5.0)
    phase1_replay_ratio: float = 0.5

    # --- 5. Async Selective Stockfish Grounding ---
    use_async_stockfish: bool = True
    stockfish_path: str = "/usr/games/stockfish"
    sf_workers: int = 4
    sf_depth: int = 14
    sf_query_ratio: float = 0.08    # Top 8% most uncertain or trap positions pushed async to CPU
    sf_mix_alpha: float = 0.5       # v_target = (1 - alpha) * v_mcts + alpha * w_sf

    # --- 6. Test-Time Latent Pondering & 7 [REG] Concept Bottleneck ---
    enable_pondering: bool = True
    ponder_steps: int = 2
    reg_ortho_weight: float = 0.05
    reg_concept_weight: float = 0.15

    # --- 7. Soft Tactical-Graph Delta Bias (v3.1+: Never Hard-Prune!) ---
    tactical_bias_weight: float = 0.12
    quiet_move_floor: float = 0.05

    # --- 8. Adversarial Blunder-Trap Mining (Illusion Traps) ---
    trap_p1_prob_thresh: float = 0.35
    trap_val_drop_thresh: float = 0.30
    trap_loss_boost: float = 2.0

    # --- 9. Homomorphic Symplectic Value Conservation ---
    symplectic_weight: float = 0.25

    # --- Training Hyperparameters ---
    max_steps: int = 10000
    train_batch_size: int = 256
    lr: float = 5e-5
    min_lr: float = 5e-6
    warmup_steps: int = 300
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    buffer_capacity: int = 100000
    min_buffer_size: int = 1024
    selfplay_every: int = 1
    log_every: int = 25
    save_every: int = 1000

    # --- Qwen / LLM Bridge (Model-Agnostic Skeleton) ---
    llm_model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    num_latent_bridge_tokens: int = 97  # 72 root + 16 PV horizon + 8 trap refutation + 1 meta

    # --- HL-Gauss Settings ---
    num_value_bins: int = 64
    hl_gauss_sigma_ratio: float = 0.75
