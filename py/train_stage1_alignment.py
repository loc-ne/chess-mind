"""
ChessMind Stage 1 Alignment Training Script (Kaggle T4x2 — Qwen/Qwen3-8B)
=========================================================================
- Auto-detects ChessEncoderViT dimensions from checkpoint (`chess_encoder_best_v2.pt`)
- Freezes 100% ChessEncoderViT + 100% Qwen/Qwen3-8B (device_map="auto" across 2x T4)
- Trains ONLY the MLP Projector (float32):
    LayerNorm(d_enc) -> Linear(d_enc, hidden_qwen) -> GELU -> Linear(hidden_qwen, hidden_qwen)
- Wraps 65 encoder tokens ([CLS] + 64 squares) with <board> and </board>
- 1 Epoch, lr=1e-3, 4% warmup + Cosine decay
"""
import json
import time
import chess
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

B1_PATH = "/kaggle/input/datasets/nguynquclc/chessmind-v3/llm_stage1_alignment.jsonl"
ENCODER_CKPT = "/kaggle/input/datasets/nguynquclc/best-chessmind/chess_encoder_best_v2.pt"
QWEN_MODEL_ID = "Qwen/Qwen3-8B"
SAVE_PROJ_PATH = "/kaggle/working/chessmind_projector_stage1.pt"

BATCH_SIZE = 4
GRAD_ACCUM = 16         # Effective batch size = 64
EPOCHS = 1
LR = 1e-3
WARMUP_RATIO = 0.04
MAX_LEN = 280
ENC_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


class ChessEncoderViT(nn.Module):
    def __init__(self, d_model=384, n_heads=6, n_layers=8):
        super().__init__()
        self.piece_emb = nn.Embedding(13, d_model)
        self.square_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cep_emb = nn.Embedding(256, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.value_head = nn.Linear(d_model, 3)
        self.policy_head = nn.Linear(d_model, 1858)
        self.motif_head = nn.Linear(d_model, 18)

    @torch.no_grad()
    def encode_tokens(self, board, cep):
        B = board.size(0)
        x = self.piece_emb(board) + self.square_pos + self.cep_emb(cep).unsqueeze(1)
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        return self.norm(self.transformer(tokens))


class ChessProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def fen_to_tensors(fen_canonical: str):
    board = chess.Board(fen_canonical)
    tokens = [0] * 64
    role_map = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3, chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6}
    for sq, piece in board.piece_map().items():
        base = role_map[piece.piece_type]
        tokens[sq] = base if piece.color == chess.WHITE else base + 6
    cep = 0
    if board.has_kingside_castling_rights(chess.WHITE): cep |= 1 << 0
    if board.has_queenside_castling_rights(chess.WHITE): cep |= 1 << 1
    if board.has_kingside_castling_rights(chess.BLACK): cep |= 1 << 2
    if board.has_queenside_castling_rights(chess.BLACK): cep |= 1 << 3
    if board.ep_square is not None:
        cep |= (1 << 4) | ((chess.square_file(board.ep_square) & 0x07) << 5)
    return tokens, cep


class B1AlignmentDataset(Dataset):
    def __init__(self, path: str):
        self.rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
        print(f"Loaded {len(self.rows):,} Stage 1 Alignment samples.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        tokens, cep = fen_to_tensors(r["fen_canonical"])
        return tokens, cep, r["prompt"], r["response"]


def main():
    # 1. Load & auto-detect ChessEncoderViT dimensions
    sd = torch.load(ENCODER_CKPT, map_location=ENC_DEVICE)
    d_enc = sd["piece_emb.weight"].shape[1]
    n_layers = sum(1 for k in sd if k.endswith(".self_attn.in_proj_weight"))
    n_heads = max(1, d_enc // 64)
    print(f"Encoder detected: d_model={d_enc}, n_heads={n_heads}, n_layers={n_layers}")

    encoder = ChessEncoderViT(d_enc, n_heads, n_layers).to(ENC_DEVICE)
    encoder.load_state_dict(sd)
    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()

    # 2. Load Qwen3-8B across T4x2
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_ID, trust_remote_code=True)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<board>", "</board>", "<BOARD_TOKENS>"]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    board_start_id = tokenizer.convert_tokens_to_ids("<board>")
    board_end_id = tokenizer.convert_tokens_to_ids("</board>")

    qwen = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL_ID, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    qwen.resize_token_embeddings(len(tokenizer))
    for p in qwen.parameters():
        p.requires_grad = False
    qwen.eval()

    qwen_dim = qwen.config.hidden_size
    embed_layer = qwen.get_input_embeddings()
    proj_device = embed_layer.weight.device
    projector = ChessProjector(d_enc, qwen_dim).to(proj_device, dtype=torch.float32)

    ds = B1AlignmentDataset(B1_PATH)
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
        collate_fn=lambda b: (
            torch.tensor([x[0] for x in b], dtype=torch.long),
            torch.tensor([x[1] for x in b], dtype=torch.long),
            [x[2] for x in b],
            [x[3] for x in b],
        )
    )

    total_steps = (len(loader) // GRAD_ACCUM) * EPOCHS
    optimizer = torch.optim.AdamW(projector.parameters(), lr=LR, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * WARMUP_RATIO), num_training_steps=total_steps
    )

    t0 = time.time()
    step_global = 0
    acc_loss = 0.0
    projector.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(EPOCHS):
        for idx, (b_toks, ceps, prompts, responses) in enumerate(loader, 1):
            with torch.no_grad():
                enc_feats = encoder.encode_tokens(b_toks.to(ENC_DEVICE), ceps.to(ENC_DEVICE))

            proj_feats = projector(enc_feats.to(proj_device, dtype=torch.float32)).to(qwen.dtype)

            input_embeds_list, labels_list = [], []
            max_seq = 0
            for i in range(len(prompts)):
                p_text = prompts[i].replace("<board><BOARD_TOKENS></board>", "<BOARD_TOKENS>")
                pre, post = (p_text.split("<BOARD_TOKENS>", 1) + [""])[:2]
                pre_ids = tokenizer.encode(pre, add_special_tokens=False)
                post_ids = tokenizer.encode(f"{post}\nAssistant: ", add_special_tokens=False)
                ans_ids = tokenizer.encode(f"{responses[i]}{tokenizer.eos_token}", add_special_tokens=False)

                seq_ids_pre = torch.tensor(pre_ids + [board_start_id], dtype=torch.long, device=proj_device)
                seq_ids_post = torch.tensor([board_end_id] + post_ids + ans_ids, dtype=torch.long, device=proj_device)

                emb_pre = embed_layer(seq_ids_pre)
                emb_post = embed_layer(seq_ids_post)
                full_emb = torch.cat([emb_pre, proj_feats[i], emb_post], dim=0)[:MAX_LEN]

                ignore_len = len(seq_ids_pre) + 65 + 1 + len(post_ids)
                lbl = torch.full((full_emb.size(0),), -100, dtype=torch.long, device=proj_device)
                if ignore_len < full_emb.size(0):
                    ans_slice = seq_ids_post[1 + len(post_ids) : 1 + len(post_ids) + (full_emb.size(0) - ignore_len)]
                    lbl[ignore_len:] = ans_slice

                input_embeds_list.append(full_emb)
                labels_list.append(lbl)
                max_seq = max(max_seq, full_emb.size(0))

            B = len(input_embeds_list)
            padded_emb = torch.zeros((B, max_seq, qwen_dim), dtype=qwen.dtype, device=proj_device)
            padded_lbl = torch.full((B, max_seq), -100, dtype=torch.long, device=proj_device)
            attn_mask = torch.zeros((B, max_seq), dtype=torch.long, device=proj_device)
            for i, (e, l) in enumerate(zip(input_embeds_list, labels_list)):
                padded_emb[i, : e.size(0)] = e
                padded_lbl[i, : l.size(0)] = l
                attn_mask[i, : e.size(0)] = 1

            out = qwen(inputs_embeds=padded_emb, attention_mask=attn_mask, labels=padded_lbl)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            acc_loss += out.loss.item()

            if idx % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(projector.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step_global += 1
                if step_global % 50 == 0:
                    print(f"[Stage 1] Step {step_global}/{total_steps} ({time.time()-t0:.0f}s) | loss={acc_loss/GRAD_ACCUM:.4f}")
                acc_loss = 0.0

    torch.save(projector.state_dict(), SAVE_PROJ_PATH)
    print(f"Saved Stage 1 Projector -> {SAVE_PROJ_PATH}")


if __name__ == "__main__":
    main()
