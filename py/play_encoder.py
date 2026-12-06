import json
import os
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CKPT_PATH = os.path.join(ROOT, "chess_encoder_best.pt")
ACTIONS_PATH = os.path.join(ROOT, "chessmind", "vocab", "actions_1858.json")
MOTIFS_PATH = os.path.join(ROOT, "chessmind", "vocab", "motifs_18.json")
HTML_PATH = os.path.join(os.path.dirname(__file__), "board.html")
SF19_EXE = os.path.join(
    ROOT,
    "stockfish-windows-x86-64-universal",
    "stockfish",
    "stockfish-windows-x86-64-universal.exe",
)

NUM_ACTIONS = 1858
NUM_MOTIFS = 18
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ChessEncoderViT(nn.Module):
    def __init__(self, d_model=384, n_heads=6, n_layers=8):
        super().__init__()
        self.piece_emb = nn.Embedding(13, d_model)
        self.square_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.cep_emb = nn.Embedding(256, d_model)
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
        self.value_head = nn.Linear(d_model, 3)
        self.policy_head = nn.Linear(d_model, NUM_ACTIONS)
        self.motif_head = nn.Linear(d_model, NUM_MOTIFS)

    def forward(self, board, cep):
        B = board.size(0)
        x = self.piece_emb(board) + self.square_pos + self.cep_emb(cep).unsqueeze(1)
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        h = self.norm(self.transformer(tokens))
        cls_out = h[:, 0]
        return self.value_head(cls_out), self.policy_head(cls_out), self.motif_head(cls_out)


with open(ACTIONS_PATH, "r", encoding="utf-8") as f:
    ACTIONS = json.load(f)
ACTION_TO_ID = {a: i for i, a in enumerate(ACTIONS)}
with open(MOTIFS_PATH, "r", encoding="utf-8") as f:
    MOTIFS = json.load(f)

MODEL = ChessEncoderViT(384, 6, 8).to(DEVICE)
MODEL.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
MODEL.eval()
print(f"Loaded {CKPT_PATH} on {DEVICE}")


def encode_canonical(board: chess.Board):
    flipped = board.turn == chess.BLACK
    canon = board.mirror() if flipped else board

    tokens = [0] * 64
    role_map = {
        chess.PAWN: 1,
        chess.KNIGHT: 2,
        chess.BISHOP: 3,
        chess.ROOK: 4,
        chess.QUEEN: 5,
        chess.KING: 6,
    }
    for sq, piece in canon.piece_map().items():
        base = role_map[piece.piece_type]
        tokens[sq] = base if piece.color == chess.WHITE else base + 6

    cep = 0
    if canon.has_kingside_castling_rights(chess.WHITE):
        cep |= 1 << 0
    if canon.has_queenside_castling_rights(chess.WHITE):
        cep |= 1 << 1
    if canon.has_kingside_castling_rights(chess.BLACK):
        cep |= 1 << 2
    if canon.has_queenside_castling_rights(chess.BLACK):
        cep |= 1 << 3
    if canon.ep_square is not None:
        cep |= 1 << 4
        cep |= (chess.square_file(canon.ep_square) & 0x07) << 5

    return tokens, cep, flipped


def move_to_canon_action_id(mv: chess.Move, flipped: bool):
    f = mv.from_square ^ 56 if flipped else mv.from_square
    t = mv.to_square ^ 56 if flipped else mv.to_square
    uci = chess.square_name(f) + chess.square_name(t)
    if mv.promotion and mv.promotion != chess.QUEEN:
        uci += chess.piece_symbol(mv.promotion)
    return ACTION_TO_ID.get(uci)


@torch.no_grad()
def evaluate_board_raw(board: chess.Board):
    """0-ply single forward pass."""
    if board.is_game_over():
        res = board.result()
        wdl = [1.0, 0.0, 0.0] if res == "1-0" else ([0.0, 0.0, 1.0] if res == "0-1" else [0.0, 1.0, 0.0])
        return wdl, [], []

    tokens, cep, flipped = encode_canonical(board)
    b_t = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
    c_t = torch.tensor([cep], dtype=torch.long, device=DEVICE)
    v_log, p_log, m_log = MODEL(b_t, c_t)

    wdl_stm = F.softmax(v_log[0], dim=-1).cpu().tolist()
    wdl_white = [wdl_stm[2], wdl_stm[1], wdl_stm[0]] if flipped else wdl_stm

    p_logits = p_log[0].cpu()
    legal_moves = list(board.legal_moves)
    legal_scores = []
    for mv in legal_moves:
        aid = move_to_canon_action_id(mv, flipped)
        if aid is not None:
            legal_scores.append((mv, float(p_logits[aid])))

    if legal_scores:
        t_scores = torch.tensor([s for _, s in legal_scores])
        probs = F.softmax(t_scores, dim=-1).tolist()
        ranked = sorted(zip([m for m, _ in legal_scores], probs), key=lambda x: -x[1])
    else:
        ranked = []

    top_moves = [
        {"uci": mv.uci(), "san": board.san(mv), "prob": prob}
        for mv, prob in ranked[:5]
    ]

    m_probs = torch.sigmoid(m_log[0]).cpu().tolist()
    top_motifs = sorted(
        [{"name": MOTIFS[i], "prob": m_probs[i]} for i in range(NUM_MOTIFS)],
        key=lambda x: -x["prob"],
    )[:6]

    return wdl_white, top_moves, top_motifs


@torch.no_grad()
def pick_move_minimax2(board: chess.Board, k_top: int = 5):
    """2-ply Minimax using Policy top-k + Value head (expected score W + 0.5*D)."""
    # Instant checkmate-in-1 check
    for mv in board.legal_moves:
        board.push(mv)
        if board.is_checkmate():
            board.pop()
            return mv.uci()
        board.pop()

    _, top_moves, _ = evaluate_board_raw(board)
    if not top_moves:
        return None

    def stm_value(b: chess.Board) -> float:
        if b.is_checkmate():
            return -1.0
        if b.is_stalemate() or b.is_insufficient_material():
            return 0.0
        tokens, cep, _ = encode_canonical(b)
        b_t = torch.tensor([tokens], dtype=torch.long, device=DEVICE)
        c_t = torch.tensor([cep], dtype=torch.long, device=DEVICE)
        v_log, _, _ = MODEL(b_t, c_t)
        w, d, l = F.softmax(v_log[0], dim=-1).cpu().tolist()
        return w + 0.5 * d - 0.5  # in [-0.5, +0.5]

    best_uci = top_moves[0]["uci"]
    best_score = -999.0

    for m1 in top_moves[:k_top]:
        mv1 = chess.Move.from_uci(m1["uci"])
        board.push(mv1)
        if board.is_game_over():
            sc = 1.0 if board.is_checkmate() else 0.0
            board.pop()
            if sc > best_score:
                best_score, best_uci = sc, m1["uci"]
            continue

        # Opponent's top-k responses
        _, opp_moves, _ = evaluate_board_raw(board)
        worst_for_us = 999.0
        for m2 in opp_moves[:k_top]:
            mv2 = chess.Move.from_uci(m2["uci"])
            board.push(mv2)
            # Now it's our turn again -> stm_value is from our perspective
            val = stm_value(board)
            board.pop()
            if val < worst_for_us:
                worst_for_us = val
        board.pop()

        if worst_for_us > best_score:
            best_score = worst_for_us
            best_uci = m1["uci"]

    return best_uci


def evaluate_board(board: chess.Board):
    return evaluate_board_raw(board)


BOARD = chess.Board()


def get_state_payload():
    wdl, top_moves, top_motifs = evaluate_board(BOARD)
    piece_dict = {chess.square_name(sq): p.symbol() for sq, p in BOARD.piece_map().items()}
    status = ""
    if BOARD.is_checkmate():
        status = "Chiếu hết! " + ("Đen thắng" if BOARD.turn == chess.WHITE else "Trắng thắng")
    elif BOARD.is_stalemate() or BOARD.is_insufficient_material():
        status = "Hòa cờ!"
    elif BOARD.is_check():
        status = "Đang bị chiếu!"

    return {
        "fen": BOARD.fen(),
        "turn": "w" if BOARD.turn == chess.WHITE else "b",
        "board": piece_dict,
        "legal_ucis": [m.uci() for m in BOARD.legal_moves],
        "last_move": BOARD.peek().uci() if BOARD.move_stack else None,
        "game_over": BOARD.is_game_over(),
        "status": status,
        "wdl": wdl,
        "top_moves": top_moves,
        "top_motifs": top_motifs,
    }


def query_sf19(fen: str):
    proc = subprocess.Popen(
        [SF19_EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    cmds = f"uci\nsetoption name Threads value 1\nisready\nposition fen {fen}\ngo depth 16\n"
    proc.stdin.write(cmds)
    proc.stdin.flush()
    best_uci, eval_cp, pv_str = "", 0, ""
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        if line.startswith("info ") and " pv " in line:
            toks = line.split()
            if "cp" in toks:
                eval_cp = int(toks[toks.index("cp") + 1])
            elif "mate" in toks:
                m = int(toks[toks.index("mate") + 1])
                eval_cp = 10000 - m if m > 0 else -10000 - m
            pv_idx = toks.index("pv") + 1
            pv_str = " ".join(toks[pv_idx : pv_idx + 8])
        elif line.startswith("bestmove "):
            best_uci = line.split()[1]
            break
    proc.stdin.write("quit\n")
    proc.stdin.flush()
    proc.wait()

    b = chess.Board(fen)
    best_san = b.san(chess.Move.from_uci(best_uci)) if best_uci else ""
    if b.turn == chess.BLACK:
        eval_cp = -eval_cp
    return {"best_uci": best_uci, "best_san": best_san, "eval_cp": eval_cp, "pv": pv_str}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            with open(HTML_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/state":
            self._send_json(get_state_payload())
        elif self.path == "/api/sf19":
            self._send_json(query_sf19(BOARD.fen()))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        global BOARD
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")

        if self.path == "/api/move":
            mv = chess.Move.from_uci(body["uci"])
            if mv in BOARD.legal_moves:
                BOARD.push(mv)
                if body.get("auto_reply") and not BOARD.is_game_over():
                    best_u = pick_move_minimax2(BOARD, k_top=5)
                    if best_u:
                        BOARD.push(chess.Move.from_uci(best_u))
        elif self.path == "/api/encoder_move":
            if not BOARD.is_game_over():
                best_u = pick_move_minimax2(BOARD, k_top=5)
                if best_u:
                    BOARD.push(chess.Move.from_uci(best_u))
        elif self.path == "/api/undo":
            if BOARD.move_stack:
                BOARD.pop()
        elif self.path == "/api/reset":
            BOARD = chess.Board()
        elif self.path == "/api/fen":
            try:
                BOARD = chess.Board(body["fen"])
            except Exception:
                pass
        self._send_json(get_state_payload())


if __name__ == "__main__":
    print("ChessMind Test UI running at http://127.0.0.1:8765")
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
