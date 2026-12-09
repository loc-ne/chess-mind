"""
Hybrid Neuro-Symbolic LLM Bridge (v3.2 Go-Live Ready, Model-Agnostic).
Combines 97-Token Search-Augmented Latent Pack + Structured Symbolic Evidence JSON +
Deterministic CitationGuard + Full PGN & What-If? ChessCoachEngine.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import io
import json
import re
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

try:
    import chess
    import chess.pgn
except ImportError:
    chess = None

from chess_wm import ChessWorldModelV3
from .mcts_arena import StaticTensorGumbelMCTS, MCTSOutput
from .utils import ActionCodec, BoardFeatureEncoder, win_prob_to_cp


@dataclass
class SymbolicEvidencePacket:
    fen: str
    side_to_move: str
    best_move_san: str
    best_move_uci: str
    pv_san: List[str]
    pv_uci: List[str]
    win_prob: float
    eval_cp: float
    eval_delta_cp: float
    uncertainty_var: float
    critical_squares: List[str]
    tactical_relations: Dict[str, List[str]]
    is_illusion_trap: bool
    trap_move_san: Optional[str]
    trap_val_drop_cp: Optional[float]
    refutation_line_san: List[str]
    evidence_confidence: float

    def to_prompt_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class QwenLatentAdapter(nn.Module):
    """
    Model-agnostic 97-Token Latent Projector (works with Qwen2.5-3B/7B/14B, Qwen3, Llama, etc.).
    Auto-matches any LLM hidden_size passed at init.
    """
    def __init__(self, d_wm: int, d_llm: int, num_tokens: int = 97):
        super().__init__()
        self.num_tokens = num_tokens
        self.in_norm = nn.LayerNorm(d_wm)
        self.type_emb = nn.Parameter(torch.randn(1, num_tokens, d_wm) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(d_wm, d_llm),
            nn.SiLU(),
            nn.Linear(d_llm, d_llm),
        )
        self.out_norm = nn.LayerNorm(d_llm)

    def forward(self, latent_pack: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(latent_pack) + self.type_emb
        return self.out_norm(self.proj(x))


class SearchEvidenceExtractor:
    def __init__(
        self,
        model: ChessWorldModelV3,
        mcts: StaticTensorGumbelMCTS,
        feat_enc: BoardFeatureEncoder,
        codec: ActionCodec,
        device: torch.device,
    ):
        self.model = model
        self.mcts = mcts
        self.feat_enc = feat_enc
        self.codec = codec
        self.device = device

    def _build_meta_token(self, mcts_out: MCTSOutput, d_model: int) -> torch.Tensor:
        B = mcts_out.v_mcts.shape[0]
        meta = torch.zeros((B, 1, d_model), device=self.device, dtype=mcts_out.pv_horizon_tokens.dtype)
        meta[:, 0, 0] = mcts_out.v_mcts
        meta[:, 0, 1] = mcts_out.root_var
        meta[:, 0, 2] = mcts_out.root_entropy
        meta[:, 0, 3] = mcts_out.trap_mask.float()
        meta[:, 0, 4] = mcts_out.trap_val_drop
        return meta

    @torch.no_grad()
    def extract(
        self,
        board: "chess.Board",
        prev_eval_cp: Optional[float] = None,
    ) -> Tuple[torch.Tensor, SymbolicEvidencePacket]:
        if chess is None:
            raise ImportError("python-chess is required for SearchEvidenceExtractor.")

        sq, ru = self.feat_enc.encode_python_board(board)
        sq = sq.unsqueeze(0).to(self.device)
        ru = ru.unsqueeze(0).to(self.device)

        legal_mask = torch.zeros((1, 1858), device=self.device, dtype=torch.bool)
        for aid in self.codec.legal_action_ids(board):
            legal_mask[0, aid] = True

        self.model.eval()
        z0 = self.model.encode(sq, ru)
        root_preds = self.model.predict(z0, include_policy_value=False, include_aux=True)
        mcts_out = self.mcts.search(z0, root_legal_mask_override=legal_mask, add_gumbel_noise=False)

        meta_tok = self._build_meta_token(mcts_out, z0.shape[-1])
        latent_pack = torch.cat(
            [z0, mcts_out.pv_horizon_tokens, mcts_out.trap_refute_tokens, meta_tok],
            dim=1,
        )  # (1, 97, D)

        pv_san: List[str] = []
        pv_uci: List[str] = []
        sim_board = board.copy()
        for aid_t in mcts_out.pv_actions[0].tolist():
            if aid_t < 0:
                break
            mv = self.codec.action_id_to_move(aid_t, sim_board)
            if mv not in sim_board.legal_moves:
                break
            pv_san.append(sim_board.san(mv))
            pv_uci.append(mv.uci())
            sim_board.push(mv)

        best_san = pv_san[0] if pv_san else ""
        best_uci = pv_uci[0] if pv_uci else ""

        tac = root_preds["tactical_preds"][0].float()
        turn_white = (board.turn == chess.WHITE)
        pins, hanging, hot_squares = [], [], []
        for can_sq in range(64):
            raw_sq = can_sq if turn_white else (can_sq ^ 56)
            sq_name = chess.square_name(raw_sq)
            if torch.sigmoid(tac[can_sq, 2]).item() > 0.6:
                pins.append(sq_name)
            if torch.sigmoid(tac[can_sq, 3]).item() > 0.6:
                hanging.append(sq_name)
            if (tac[can_sq, 0].item() + tac[can_sq, 1].item()) > 1.2:
                hot_squares.append(sq_name)

        is_trap = bool(mcts_out.trap_mask[0].item())
        trap_san = None
        trap_drop_cp = None
        refute_san: List[str] = []
        if is_trap:
            t_mv = self.codec.action_id_to_move(int(mcts_out.trap_action[0].item()), board)
            if t_mv in board.legal_moves:
                trap_san = board.san(t_mv)
                trap_drop_cp = round(float(mcts_out.trap_val_drop[0].item()) * 600.0, 1)
                tb = board.copy()
                tb.push(t_mv)
                tsq, tru = self.feat_enc.encode_python_board(tb)
                tz = self.model.encode(tsq.unsqueeze(0).to(self.device), tru.unsqueeze(0).to(self.device))
                tp = self.model.predict(tz, include_policy_value=True, include_aux=False)
                t_leg = torch.zeros((1, 1858), device=self.device, dtype=torch.bool)
                for aid in self.codec.legal_action_ids(tb):
                    t_leg[0, aid] = True
                if t_leg.any():
                    r_aid = int(tp["policy_logits"].float().masked_fill(~t_leg, -1e9).argmax(dim=-1).item())
                    r_mv = self.codec.action_id_to_move(r_aid, tb)
                    if r_mv in tb.legal_moves:
                        refute_san.append(tb.san(r_mv))

        win_p = float(mcts_out.v_mcts[0].item())
        eval_cp = round(win_prob_to_cp(win_p), 1)
        eval_delta = round(eval_cp - prev_eval_cp, 1) if prev_eval_cp is not None else 0.0
        var_val = float(mcts_out.root_var[0].item())
        conf = round(max(0.0, min(1.0, 1.0 - 4.0 * var_val)), 3)

        packet = SymbolicEvidencePacket(
            fen=board.fen(),
            side_to_move="White" if turn_white else "Black",
            best_move_san=best_san,
            best_move_uci=best_uci,
            pv_san=pv_san,
            pv_uci=pv_uci,
            win_prob=round(win_p, 4),
            eval_cp=eval_cp,
            eval_delta_cp=eval_delta,
            uncertainty_var=round(var_val, 5),
            critical_squares=hot_squares[:6],
            tactical_relations={"pinned": pins[:6], "hanging": hanging[:6]},
            is_illusion_trap=is_trap,
            trap_move_san=trap_san,
            trap_val_drop_cp=trap_drop_cp,
            refutation_line_san=refute_san,
            evidence_confidence=conf,
        )
        return latent_pack, packet


class CitationGuard:
    SAN_REGEX = re.compile(
        r"\b(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?|[a-h]x[a-h][1-8](?:=[QRBN])?[+#]?|[a-h][1-8](?:=[QRBN])?[+#]?)\b"
    )

    @classmethod
    def audit_response(cls, llm_text: str, packet: SymbolicEvidencePacket, board: "chess.Board") -> Dict[str, object]:
        allowed = set(packet.pv_san + packet.refutation_line_san)
        if packet.best_move_san:
            allowed.add(packet.best_move_san)
        if packet.trap_move_san:
            allowed.add(packet.trap_move_san)
        if chess is not None:
            for mv in board.legal_moves:
                allowed.add(board.san(mv))

        cited = cls.SAN_REGEX.findall(llm_text)
        ungrounded = [m for m in cited if m not in allowed]
        return {"passed": len(ungrounded) == 0, "cited_moves": cited, "ungrounded_moves": ungrounded}


class ChessCoachEngine:
    def __init__(self, extractor: SearchEvidenceExtractor):
        self.extractor = extractor

    def analyze_pgn(self, pgn_text: str) -> List[Dict[str, object]]:
        if chess is None:
            raise ImportError("python-chess is required for analyze_pgn.")
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            return []
        board = game.board()
        results = []
        prev_cp = 0.0
        for ply, move in enumerate(game.mainline_moves(), start=1):
            played_san = board.san(move)
            _, packet = self.extractor.extract(board, prev_eval_cp=prev_cp)
            board.push(move)
            _, after_pkt = self.extractor.extract(board, prev_eval_cp=packet.eval_cp)
            loss_cp = round(packet.eval_cp - (-after_pkt.eval_cp), 1)
            if played_san == packet.best_move_san or loss_cp <= 20:
                label = "Best"
            elif loss_cp <= 60:
                label = "Good"
            elif loss_cp <= 150:
                label = "Mistake"
            else:
                label = "Blunder"
            results.append({
                "ply": ply,
                "played_san": played_san,
                "label": label,
                "cp_loss": max(0.0, loss_cp),
                "evidence": asdict(packet),
            })
            prev_cp = -after_pkt.eval_cp
        return results

    def what_if(self, fen: str, user_move_uci: str) -> Dict[str, object]:
        if chess is None:
            raise ImportError("python-chess is required for what_if.")
        board = chess.Board(fen)
        _, base_pkt = self.extractor.extract(board)
        mv = chess.Move.from_uci(user_move_uci)
        if mv not in board.legal_moves:
            return {"error": f"Illegal move {user_move_uci} for FEN {fen}"}
        san = board.san(mv)
        board.push(mv)
        _, after_pkt = self.extractor.extract(board)
        cp_loss = round(base_pkt.eval_cp - (-after_pkt.eval_cp), 1)
        return {
            "user_move_san": san,
            "best_move_san": base_pkt.best_move_san,
            "cp_loss": cp_loss,
            "opponent_best_reply_san": after_pkt.best_move_san,
            "opponent_pv_san": after_pkt.pv_san,
            "base_evidence": asdict(base_pkt),
            "after_evidence": asdict(after_pkt),
        }
