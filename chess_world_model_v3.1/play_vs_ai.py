"""
Interactive Click-to-Move No-Search (0-search) Chess UI for Chess World Model v3.1 on Kaggle/Colab.
Run in a Kaggle notebook cell with:
    %run /kaggle/working/chess-mind/chess_world_model_v3.1/play_vs_ai.py
"""
import os
import sys
import torch
import chess
import ipywidgets as widgets
from IPython.display import display

# Ensure chess_world_model_v3.1 is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from chess_wm import ChessWorldModelV3, get_config
from chess_wm.dataset import extract_board_state_py
from chess_wm.action_space import uci_to_action_id

CKPT_PATH = "/kaggle/input/datasets/nguynquclc/testmindd/ckpt_k6_step_2000.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load checkpoint & model
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
cfg = get_config("compact")
if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
    for k, v in ckpt["cfg"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

model = ChessWorldModelV3(cfg).to(device)
model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
model.eval()
print(f"Loaded ChessWorldModelV3 from {CKPT_PATH} on {device} (step={ckpt.get('step', '?')})")


# 2. No-search AI inference (Policy + Value from root state z0)
@torch.no_grad()
def ai_think(board: chess.Board, top_k: int = 3):
    st = extract_board_state_py(board)
    sq_feats = torch.from_numpy(st["sq_feats"]).unsqueeze(0).to(device)      # (1, 64, 18)
    rule_feats = torch.from_numpy(st["rule_feats"]).unsqueeze(0).to(device)  # (1, 16)

    z0 = model.encode(sq_feats, rule_feats)
    preds = model.predict(z0, include_policy_value=True, include_aux=False)

    probs_v = torch.softmax(preds["value_logits"][0], dim=-1)
    bin_centers = torch.linspace(0.5 / 64, 1 - 0.5 / 64, 64, device=device)
    win_prob = (probs_v * bin_centers).sum().item()

    is_black = (board.turn == chess.BLACK)
    probs_p = torch.softmax(preds["policy_logits"][0], dim=-1)
    scored_moves = []
    for mv in board.legal_moves:
        uci = mv.uci()
        aid = uci_to_action_id(uci, is_black_turn=is_black)
        scored_moves.append((probs_p[aid].item(), uci))

    scored_moves.sort(reverse=True)
    return scored_moves[:top_k], win_prob


# 3. Click-to-Move 8x8 GridBox UI
PIECE_SYMBOLS = {
    (chess.PAWN, True): "♙", (chess.KNIGHT, True): "♘", (chess.BISHOP, True): "♗",
    (chess.ROOK, True): "♖", (chess.QUEEN, True): "♕", (chess.KING, True): "♔",
    (chess.PAWN, False): "♟", (chess.KNIGHT, False): "♞", (chess.BISHOP, False): "♝",
    (chess.ROOK, False): "♜", (chess.QUEEN, False): "♛", (chess.KING, False): "♚",
}

board = chess.Board()
selected_sq = None
last_move = None
buttons = {}

out_info = widgets.Output()
btn_reset = widgets.Button(description="Ván mới", button_style="warning")


def render_board():
    legal_targets = set()
    if selected_sq is not None:
        for mv in board.legal_moves:
            if mv.from_square == selected_sq:
                legal_targets.add(mv.to_square)

    for rank in range(7, -1, -1):
        for file in range(8):
            sq = chess.square(file, rank)
            btn = buttons[sq]
            piece = board.piece_at(sq)
            btn.description = PIECE_SYMBOLS[(piece.piece_type, piece.color)] if piece else " "

            is_light = (rank + file) % 2 == 1
            if sq == selected_sq:
                color = "#f6f669"  # selected square
            elif sq in legal_targets:
                color = "#a9d18e" if is_light else "#70ad47"  # legal destination
            elif last_move and (sq == last_move.from_square or sq == last_move.to_square):
                color = "#cdd26a" if is_light else "#aaa23a"  # last move
            else:
                color = "#f0d9b5" if is_light else "#b58863"
            btn.style.button_color = color


def update_info(ai_top=None, win_prob=None):
    with out_info:
        out_info.clear_output(wait=True)
        if board.is_game_over():
            print(f"KẾT THÚC VÁN ĐẤU: {board.result()}")
        elif ai_top:
            print(f"Đánh giá của AI (bên cầm cờ): Win Prob = {win_prob*100:.1f}%")
            print("Top-3 nước AI dự tính:", " | ".join([f"{u} ({p*100:.1f}%)" for p, u in ai_top]))
        else:
            print("Click chọn quân cờ của bạn để đi.")


def make_click_handler(sq):
    def on_click(_):
        global selected_sq, last_move
        if board.is_game_over():
            return

        if selected_sq is None:
            piece = board.piece_at(sq)
            if piece and piece.color == board.turn:
                selected_sq = sq
                render_board()
            return

        if sq == selected_sq:
            selected_sq = None
            render_board()
            return

        # Check if clicking another own piece -> switch selection
        piece = board.piece_at(sq)
        if piece and piece.color == board.turn:
            # Unless it's a castling move onto own rook? In standard chess king moves to g1/c1
            selected_sq = sq
            render_board()
            return

        # Try making move (auto-promote to Queen for fast click play)
        mv = chess.Move(selected_sq, sq)
        if mv not in board.legal_moves:
            mv_promo = chess.Move(selected_sq, sq, promotion=chess.QUEEN)
            if mv_promo in board.legal_moves:
                mv = mv_promo
            else:
                selected_sq = None
                render_board()
                return

        board.push(mv)
        last_move = mv
        selected_sq = None
        render_board()

        if board.is_game_over():
            update_info()
            return

        ai_top, win_prob = ai_think(board)
        ai_mv = chess.Move.from_uci(ai_top[0][1])
        board.push(ai_mv)
        last_move = ai_mv
        render_board()
        update_info(ai_top=ai_top, win_prob=win_prob)

    return on_click


grid_items = []
for rank in range(7, -1, -1):
    for file in range(8):
        sq = chess.square(file, rank)
        btn = widgets.Button(
            description=" ",
            layout=widgets.Layout(width="48px", height="48px", margin="0px", padding="0px"),
        )
        btn.style.font_size = "26px"
        btn.on_click(make_click_handler(sq))
        buttons[sq] = btn
        grid_items.append(btn)

board_grid = widgets.GridBox(
    grid_items,
    layout=widgets.Layout(
        grid_template_columns="repeat(8, 48px)",
        grid_gap="0px",
        border="2px solid #333",
        width="388px",
    ),
)


def on_reset_click(_):
    global selected_sq, last_move
    board.reset()
    selected_sq = None
    last_move = None
    render_board()
    update_info()


btn_reset.on_click(on_reset_click)
render_board()
update_info()
display(widgets.HBox([board_grid, widgets.VBox([btn_reset, out_info])]))
