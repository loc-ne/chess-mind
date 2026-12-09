"""
Interactive No-Search (0-search) Chess UI for Chess World Model v3.1 on Kaggle/Colab.
Run in a Kaggle notebook cell with:
    %run /kaggle/working/chess-mind/chess_world_model_v3.1/play_vs_ai.py
"""
import os
import sys
import torch
import chess
import chess.svg
import ipywidgets as widgets
from IPython.display import display, HTML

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

    # HL-Gauss 64 bins -> Win Probability (side-to-move)
    probs_v = torch.softmax(preds["value_logits"][0], dim=-1)
    bin_centers = torch.linspace(0.5 / 64, 1 - 0.5 / 64, 64, device=device)
    win_prob = (probs_v * bin_centers).sum().item()

    # Score all legal moves using canonical action IDs
    is_black = (board.turn == chess.BLACK)
    probs_p = torch.softmax(preds["policy_logits"][0], dim=-1)
    scored_moves = []
    for mv in board.legal_moves:
        uci = mv.uci()
        aid = uci_to_action_id(uci, is_black_turn=is_black)
        scored_moves.append((probs_p[aid].item(), uci))

    scored_moves.sort(reverse=True)
    return scored_moves[:top_k], win_prob


# 3. Interactive Kaggle/Jupyter Widget UI
board = chess.Board()
out_board = widgets.Output()
out_info = widgets.Output()
move_dropdown = widgets.Dropdown(description="Nước của bạn:")
btn_play = widgets.Button(description="Đi & AI đáp trả", button_style="primary")
btn_reset = widgets.Button(description="Ván mới")


def refresh_ui(last_move=None, ai_top=None, win_prob=None):
    move_dropdown.options = [m.uci() for m in board.legal_moves]
    with out_board:
        out_board.clear_output(wait=True)
        svg = chess.svg.board(board=board, lastmove=last_move, size=420)
        display(HTML(svg))
    with out_info:
        out_info.clear_output(wait=True)
        if board.is_game_over():
            print(f"KẾT THÚC VÁN ĐẤU: {board.result()}")
        elif ai_top:
            print(f"Đánh giá của AI (bên cầm cờ): Win Prob = {win_prob*100:.1f}%")
            print("Top-3 nước AI dự tính:", " | ".join([f"{u} ({p*100:.1f}%)" for p, u in ai_top]))


def on_play_click(_):
    if board.is_game_over() or not move_dropdown.value:
        return
    user_move = chess.Move.from_uci(move_dropdown.value)
    board.push(user_move)
    if board.is_game_over():
        refresh_ui(last_move=user_move)
        return

    ai_top, win_prob = ai_think(board)
    ai_move = chess.Move.from_uci(ai_top[0][1])
    board.push(ai_move)
    refresh_ui(last_move=ai_move, ai_top=ai_top, win_prob=win_prob)


def on_reset_click(_):
    board.reset()
    refresh_ui()


btn_play.on_click(on_play_click)
btn_reset.on_click(on_reset_click)

refresh_ui()
display(widgets.HBox([out_board, widgets.VBox([move_dropdown, widgets.HBox([btn_play, btn_reset]), out_info])]))
