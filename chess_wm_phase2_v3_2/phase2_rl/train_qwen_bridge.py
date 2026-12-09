"""
Model-Agnostic 2-Stage LLM Alignment Skeleton (`train_qwen_bridge.py`).
Supports ANY HuggingFace CausalLM (Qwen2.5-3B/7B/14B, Qwen3, Llama-3, etc.) via `--llm-model`.

Pipeline:
  - Stage A (`--stage adapter`): Freeze ChessWorldModel & Freeze LLM; train ONLY `QwenLatentAdapter`
    to map the 97-Token Search-Augmented Latent Pack into the LLM's input embedding space.
  - Stage B (`--stage lora`): Unfreeze Adapter + attach PEFT LoRA to LLM attention/MLP layers,
    jointly training on grounded chess explanations conditioned on (97 Latent Prefix + Symbolic JSON).

Expected JSONL dataset format (one example per line):
  {
    "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "question": "Tại sao Bb5 lại mạnh ở thế cờ này?",
    "answer": "Nước Bb5 tạo sức ép lên Mã c6 đang bảo vệ tốt e5..."
  }
"""
from __future__ import annotations
import argparse
import json
import os
from typing import Dict, List
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import chess
except ImportError:
    chess = None

from .config import Phase2Config
from .utils import load_phase1_checkpoint, ActionCodec, BoardFeatureEncoder, GPUZobristHasher
from .mcts_arena import StaticTensorGumbelMCTS
from .qwen_bridge import SearchEvidenceExtractor, QwenLatentAdapter


SYSTEM_PROMPT = (
    "You are ChessMind, a Grandmaster AI Chess Coach. "
    "You receive a 97-token neural search prefix from the Chess World Model AND a verified JSON evidence packet. "
    "Explain clearly using ONLY moves, squares, and variations grounded in the verified evidence. "
    "Never invent illegal moves or unverified lines."
)


class GroundedChessQADataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.rows: List[Dict[str, str]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.rows[idx]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="2-Stage LLM Bridge Alignment Skeleton (Model-Agnostic)")
    p.add_argument("--wm-ckpt", type=str, required=True, help="Phase 2 (or Phase 1) World Model checkpoint .pt")
    p.add_argument("--preset", type=str, default="compact")
    p.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                   help="Any HuggingFace CausalLM (e.g. Qwen/Qwen2.5-3B-Instruct, Qwen/Qwen2.5-7B-Instruct)")
    p.add_argument("--train-jsonl", type=str, required=True)
    p.add_argument("--stage", type=str, default="adapter", choices=["adapter", "lora"])
    p.add_argument("--adapter-ckpt", type=str, default=None, help="Load Stage-A adapter weights for Stage B")
    p.add_argument("--out-dir", type=str, default="./checkpoints_llm_bridge")
    p.add_argument("--mcts-sims", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--log-every", type=int, default=20)
    return p.parse_args()


def build_prompt_and_target(question: str, evidence_json: str, answer: str) -> tuple[str, str]:
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n[VERIFIED_CHESS_EVIDENCE]\n{evidence_json}\n\n"
        f"Question: {question}\n<|assistant|>\n"
    )
    return prompt, answer


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Lazy import HF libraries so Phase 2 RL works without transformers/peft installed
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1. Load frozen Chess World Model + Evidence Extractor
    wm_model, wm_cfg, _ = load_phase1_checkpoint(args.wm_ckpt, device, preset_override=args.preset)
    wm_model.eval()
    for p in wm_model.parameters():
        p.requires_grad = False

    p2_cfg = Phase2Config(num_simulations=args.mcts_sims)
    feat_enc = BoardFeatureEncoder(wm_cfg.in_square_dim, wm_cfg.in_rule_dim)
    codec = ActionCodec()
    zobrist = GPUZobristHasher().to(device)
    mcts = StaticTensorGumbelMCTS(wm_model, p2_cfg, feat_enc, zobrist)
    extractor = SearchEvidenceExtractor(wm_model, mcts, feat_enc, codec, device)

    # 2. Load chosen LLM (auto-detects hidden size)
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        args.llm_model,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
    )
    d_llm = int(llm.config.hidden_size)

    # 3. Build 97-Token Latent Adapter
    adapter = QwenLatentAdapter(d_wm=wm_cfg.d_model, d_llm=d_llm, num_tokens=97).to(
        device=device, dtype=llm.dtype
    )
    if args.adapter_ckpt and os.path.exists(args.adapter_ckpt):
        adapter.load_state_dict(torch.load(args.adapter_ckpt, map_location=device))
        print(f"Loaded Stage-A adapter from {args.adapter_ckpt}")

    # 4. Configure Stage A (Adapter-only) vs Stage B (Adapter + LoRA)
    if args.stage == "adapter":
        for p in llm.parameters():
            p.requires_grad = False
        trainable_params = list(adapter.parameters())
    else:
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        llm = get_peft_model(llm, lora_cfg)
        trainable_params = list(adapter.parameters()) + [p for p in llm.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    ds = GroundedChessQADataset(args.train_jsonl)
    loader = DataLoader(ds, batch_size=1, shuffle=True)

    print(f"=== LLM Bridge Alignment | Stage={args.stage} | LLM={args.llm_model} (d={d_llm}) | Samples={len(ds)} ===")
    embed_tokens = llm.get_input_embeddings()

    global_step = 0
    for epoch in range(args.epochs):
        for row in loader:
            fen = row["fen"][0]
            question = row["question"][0]
            answer = row["answer"][0]

            board = chess.Board(fen)
            with torch.no_grad():
                latent_pack, packet = extractor.extract(board)  # (1, 97, D_wm)

            prompt_str, ans_str = build_prompt_and_target(question, packet.to_prompt_json(), answer)
            prompt_ids = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            ans_ids = tokenizer(ans_str + tokenizer.eos_token, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            full_ids = torch.cat([prompt_ids, ans_ids], dim=1)[:, :args.max_seq_len]

            # Build multimodal sequence: [97 Latent Prefix Embeddings] + [Text Token Embeddings]
            prefix_embeds = adapter(latent_pack.to(dtype=llm.dtype))  # (1, 97, d_llm)
            text_embeds = embed_tokens(full_ids)                      # (1, L, d_llm)
            inputs_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)

            # Mask loss on 97 prefix tokens AND prompt tokens; compute CE loss ONLY on answer tokens
            n_prefix = prefix_embeds.shape[1]
            n_prompt = min(prompt_ids.shape[1], full_ids.shape[1])
            labels = torch.full((1, n_prefix + full_ids.shape[1]), -100, device=device, dtype=torch.long)
            labels[:, n_prefix + n_prompt:] = full_ids[:, n_prompt:]

            attention_mask = torch.ones((1, inputs_embeds.shape[1]), device=device, dtype=torch.long)
            outputs = llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            global_step += 1

            if global_step % args.log_every == 0:
                print(f"[Bridge-{args.stage} | Ep {epoch} | Step {global_step}] loss={loss.item():.4f}", flush=True)

    # Save Adapter (+ LoRA if Stage B)
    adapter_out = os.path.join(args.out_dir, f"adapter_{args.stage}.pt")
    torch.save(adapter.state_dict(), adapter_out)
    print(f"Saved adapter weights to {adapter_out}")
    if args.stage == "lora":
        lora_out = os.path.join(args.out_dir, "llm_lora")
        llm.save_pretrained(lora_out)
        print(f"Saved LoRA weights to {lora_out}")


if __name__ == "__main__":
    main()
