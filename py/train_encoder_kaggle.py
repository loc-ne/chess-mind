# ==============================================================================
# ChessMind Stage 1 — Chess Encoder (ViT Multitask) Training Script for Kaggle T4x2
# ==============================================================================
import os
import math
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# -------------------------
# 1. CONFIG
# -------------------------
DATA_PATH = "/kaggle/input/datasets/nguynquclc/chessmind-v3/chess_encoder_multitask.parquet"
SAVE_PATH = "/kaggle/working/chess_encoder_best.pt"

BATCH_SIZE = 1024       # T4x2 (32GB VRAM total) chạy rất mượt với FP16
EPOCHS = 10
LR = 3e-4
WEIGHT_DECAY = 1e-2
D_MODEL = 384
N_HEADS = 6
N_LAYERS = 8
NUM_ACTIONS = 1858
NUM_MOTIFS = 18

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_GPUS = torch.cuda.device_count()
print(f"Device: {DEVICE} | GPUs: {NUM_GPUS}")

# -------------------------
# 2. DATASET
# -------------------------
class ChessMultitaskDataset(Dataset):
    def __init__(self, table, split_name: str):
        mask = np.array(table["split"].to_pylist()) == split_name
        idx = np.nonzero(mask)[0]

        self.board = np.stack(table["board_tokens"].take(idx).to_numpy(zero_copy_only=False)).astype(np.int64)
        self.cep = table["castling_ep"].take(idx).to_numpy().astype(np.int64)

        self.has_wdl = table["has_wdl"].take(idx).to_numpy().astype(bool)
        self.wdl = np.stack(table["wdl"].take(idx).to_numpy(zero_copy_only=False)).astype(np.float32)

        self.has_policy = table["has_policy"].take(idx).to_numpy().astype(bool)
        self.policy_ids = table["policy_ids"].take(idx).to_pylist()
        self.policy_probs = table["policy_probs"].take(idx).to_pylist()

        self.has_motif = table["has_motif"].take(idx).to_numpy().astype(bool)
        self.motif_mask = table["motif_mask"].take(idx).to_numpy().astype(np.int64)

        print(f"[{split_name}] N = {len(self.board):,}")

    def __len__(self):
        return len(self.board)

    def __getitem__(self, i):
        # Pad policy to fixed length 5 for fast GPU batching
        pids = self.policy_ids[i]
        pprobs = self.policy_probs[i]
        pad_ids = np.zeros(5, dtype=np.int64)
        pad_probs = np.zeros(5, dtype=np.float32)
        k = min(len(pids), 5)
        if k > 0:
            pad_ids[:k] = pids[:k]
            pad_probs[:k] = pprobs[:k]

        # Decode 18-bit motif bitmask -> float32[18]
        m = self.motif_mask[i]
        motif_vec = np.array([(m >> b) & 1 for b in range(NUM_MOTIFS)], dtype=np.float32)

        return (
            torch.from_numpy(self.board[i]),
            torch.tensor(self.cep[i], dtype=torch.long),
            torch.from_numpy(self.wdl[i]),
            torch.tensor(self.has_wdl[i], dtype=torch.bool),
            torch.from_numpy(pad_ids),
            torch.from_numpy(pad_probs),
            torch.tensor(self.has_policy[i], dtype=torch.bool),
            torch.from_numpy(motif_vec),
            torch.tensor(self.has_motif[i], dtype=torch.bool),
        )

# -------------------------
# 3. CHESS ENCODER (ViT)
# -------------------------
class ChessEncoderViT(nn.Module):
    def __init__(self, d_model=384, n_heads=6, n_layers=8):
        super().__init__()
        self.piece_emb = nn.Embedding(13, d_model)      # 0..12
        self.square_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cep_emb = nn.Embedding(256, d_model)       # castling_ep uint8
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        self.value_head = nn.Linear(d_model, 3)            # W, D, L
        self.policy_head = nn.Linear(d_model, NUM_ACTIONS) # 1858
        self.motif_head = nn.Linear(d_model, NUM_MOTIFS)   # 18

    def forward(self, board, cep, return_tokens=False):
        B = board.size(0)
        x = self.piece_emb(board) + self.square_pos      # [B, 64, D]
        x = x + self.cep_emb(cep).unsqueeze(1)           # broadcast state
        cls = self.cls_token.expand(B, -1, -1)           # [B, 1, D]
        tokens = torch.cat([cls, x], dim=1)              # [B, 65, D]
        h = self.norm(self.transformer(tokens))
        cls_out = h[:, 0]

        if return_tokens:
            return h  # Dùng làm <BOARD_TOKENS> cho LLM Stage 1 & 2

        return (
            self.value_head(cls_out),
            self.policy_head(cls_out),
            self.motif_head(cls_out),
        )

# -------------------------
# 4. LOSS & TRAINING LOOP
# -------------------------
def compute_losses(v_logits, p_logits, m_logits, wdl, has_wdl, pids, pprobs, has_pol, motif, has_motif):
    loss_total = 0.0

    # Value Loss (KL / Cross-Entropy on soft WDL)
    if has_wdl.any():
        log_p_v = F.log_softmax(v_logits[has_wdl], dim=-1)
        loss_v = -(wdl[has_wdl] * log_p_v).sum(dim=-1).mean()
        loss_total = loss_total + 1.0 * loss_v
    else:
        loss_v = torch.tensor(0.0, device=v_logits.device)

    # Policy Loss (Soft Cross-Entropy on sparse <=5 targets)
    if has_pol.any():
        log_p_pol = F.log_softmax(p_logits[has_pol], dim=-1)
        gathered = log_p_pol.gather(1, pids[has_pol])
        loss_p = -(pprobs[has_pol] * gathered).sum(dim=-1).mean()
        loss_total = loss_total + 1.0 * loss_p
    else:
        loss_p = torch.tensor(0.0, device=v_logits.device)

    # Motif Loss (BCEWithLogits)
    if has_motif.any():
        loss_m = F.binary_cross_entropy_with_logits(m_logits[has_motif], motif[has_motif])
        loss_total = loss_total + 0.5 * loss_m
    else:
        loss_m = torch.tensor(0.0, device=v_logits.device)

    return loss_total, loss_v, loss_p, loss_m

def main():
    print("Loading Parquet:", DATA_PATH)
    table = pq.read_table(DATA_PATH)
    train_ds = ChessMultitaskDataset(table, "train")
    val_ds = ChessMultitaskDataset(table, "val")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = ChessEncoderViT(D_MODEL, N_HEADS, N_LAYERS).to(DEVICE)
    if NUM_GPUS > 1:
        model = nn.DataParallel(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        tr_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            board, cep, wdl, h_wdl, pids, pprobs, h_pol, motif, h_mot = [b.to(DEVICE, non_blocking=True) for b in batch]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                v_log, p_log, m_log = model(board, cep)
                loss, lv, lp, lm = compute_losses(v_log, p_log, m_log, wdl, h_wdl, pids, pprobs, h_pol, motif, h_mot)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss += loss.item()

            if step % 300 == 0:
                print(f"Epoch {epoch} [{step}/{len(train_loader)}] loss={tr_loss/step:.4f} (V={lv.item():.3f} P={lp.item():.3f} M={lm.item():.3f})")

        # Validation
        model.eval()
        val_loss = 0.0
        pol_top1, pol_cnt = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                board, cep, wdl, h_wdl, pids, pprobs, h_pol, motif, h_mot = [b.to(DEVICE, non_blocking=True) for b in batch]
                with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                    v_log, p_log, m_log = model(board, cep)
                    loss, _, _, _ = compute_losses(v_log, p_log, m_log, wdl, h_wdl, pids, pprobs, h_pol, motif, h_mot)
                val_loss += loss.item()
                if h_pol.any():
                    pred = p_log[h_pol].argmax(dim=-1)
                    pol_top1 += (pred == pids[h_pol][:, 0]).sum().item()
                    pol_cnt += h_pol.sum().item()

        val_loss /= len(val_loader)
        top1_acc = 100.0 * pol_top1 / max(1, pol_cnt)
        print(f"--> Epoch {epoch} done in {time.time()-t0:.1f}s | val_loss={val_loss:.4f} | val_policy_top1={top1_acc:.2f}%")

        if val_loss < best_val:
            best_val = val_loss
            raw_model = model.module if hasattr(model, "module") else model
            torch.save(raw_model.state_dict(), SAVE_PATH)
            print(f"    Saved best checkpoint -> {SAVE_PATH}")

if __name__ == "__main__":
    main()
