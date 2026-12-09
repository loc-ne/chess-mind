"""
Web UI (drag-and-drop chessboard.js) for Chess World Model v3.1 (No-Search).
Run on Kaggle with cloudflared tunnel to get a public browser link:
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared
    !python3 /kaggle/working/chess-mind/chess_world_model_v3.1/web_play.py
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from chess_wm import ChessWorldModelV3, get_config
from chess_wm.action_space import uci_to_action_id
from chess_wm.dataset import extract_board_state_py

CKPT_PATH = os.environ.get(
    "CHESS_WM_CKPT",
    "/kaggle/input/datasets/nguynquclc/testmindd/ckpt_k6_step_2000.pt",
)
PORT = int(os.environ.get("PORT", "7860"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
cfg = get_config("compact")
if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
    for k, v in ckpt["cfg"].items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

model = ChessWorldModelV3(cfg).to(device)
model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
model.eval()
print(f"Loaded ChessWorldModelV3 from {CKPT_PATH} on {device} (step={ckpt.get('step', '?')})", flush=True)


@torch.no_grad()
def ai_think(board: chess.Board, top_k: int = 3):
    st = extract_board_state_py(board)
    sq_feats = torch.from_numpy(st["sq_feats"]).unsqueeze(0).to(device)
    rule_feats = torch.from_numpy(st["rule_feats"]).unsqueeze(0).to(device)

    z0 = model.encode(sq_feats, rule_feats)
    preds = model.predict(z0, include_policy_value=True, include_aux=False)

    probs_v = torch.softmax(preds["value_logits"][0], dim=-1)
    bin_centers = torch.linspace(0.5 / 64, 1 - 0.5 / 64, 64, device=device)
    win_prob = float((probs_v * bin_centers).sum().item())

    is_black = board.turn == chess.BLACK
    probs_p = torch.softmax(preds["policy_logits"][0], dim=-1)
    scored = []
    for mv in board.legal_moves:
        uci = mv.uci()
        aid = uci_to_action_id(uci, is_black_turn=is_black)
        scored.append((float(probs_p[aid].item()), uci))
    scored.sort(reverse=True)
    return scored[:top_k], win_prob


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chess World Model v3.1 — No-Search</title>
  <link rel="stylesheet" href="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.css" />
  <style>
    body { font-family: system-ui, sans-serif; background: #18181b; color: #f4f4f5; display: flex; justify-content: center; padding: 24px; margin: 0; }
    .wrap { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; max-width: 900px; }
    #board { width: 460px; max-width: 92vw; }
    .panel { width: 320px; background: #27272a; padding: 18px; border-radius: 12px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); }
    h2 { margin: 0 0 12px; font-size: 18px; }
    .btns { display: flex; gap: 8px; margin-bottom: 14px; }
    button { flex: 1; padding: 10px; border: none; border-radius: 8px; cursor: pointer; font-weight: 600; background: #3b82f6; color: white; }
    button.sec { background: #3f3f46; }
    .stat { font-size: 14px; line-height: 1.6; background: #18181b; padding: 12px; border-radius: 8px; }
    .bar-bg { height: 10px; background: #3f3f46; border-radius: 5px; overflow: hidden; margin: 8px 0; }
    .bar-fill { height: 100%; background: #22c55e; width: 50%; transition: width 0.25s; }
  </style>
</head>
<body>
  <div class="wrap">
    <div id="board"></div>
    <div class="panel">
      <h2>Chess World Model v3.1 (0-Search)</h2>
      <div class="btns">
        <button onclick="resetGame()">Ván mới</button>
        <button class="sec" onclick="board.flip()">Xoay bàn</button>
      </div>
      <div class="stat">
        <div>Trạng thái: <b id="status">Lượt của bạn (Trắng)</b></div>
        <div>AI Win Prob: <b id="winprob">50.0%</b></div>
        <div class="bar-bg"><div class="bar-fill" id="bar"></div></div>
        <div id="top3" style="margin-top:8px; color:#a1a1aa;">Kéo thả quân cờ để đi.</div>
      </div>
    </div>
  </div>

  <script src="https://code.jquery.com/jquery-3.7.1.min.js"></script>
  <script src="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/chess.js/0.10.3/chess.min.js"></script>
  <script>
    const game = new Chess();
    let thinking = false;

    function updateStatus(msg) {
      if (game.game_over()) {
        if (game.in_checkmate()) msg = "Chiếu hết! " + (game.turn() === 'w' ? "Đen thắng" : "Trắng thắng");
        else msg = "Hòa cờ!";
      }
      document.getElementById("status").innerText = msg;
    }

    function onDragStart(source, piece) {
      if (thinking || game.game_over()) return false;
      if ((game.turn() === 'w' && piece.search(/^b/) !== -1) ||
          (game.turn() === 'b' && piece.search(/^w/) !== -1)) return false;
    }

    async function onDrop(source, target) {
      const move = game.move({ from: source, to: target, promotion: 'q' });
      if (move === null) return 'snapback';

      board.position(game.fen());
      if (game.game_over()) { updateStatus(""); return; }

      thinking = true;
      updateStatus("AI đang tính...");
      try {
        const res = await fetch('/api/move', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fen: game.fen() })
        });
        const data = await res.json();
        if (data.move) {
          const from = data.move.slice(0, 2);
          const to = data.move.slice(2, 4);
          const promo = data.move.length > 4 ? data.move[4] : undefined;
          game.move({ from, to, promotion: promo });
          board.position(game.fen());
        }
        const wp = (data.win_prob * 100).toFixed(1);
        document.getElementById("winprob").innerText = wp + "%";
        document.getElementById("bar").style.width = wp + "%";
        document.getElementById("top3").innerHTML = "Top-3 AI:<br>" +
          data.top_k.map(x => `${x[1]} (${(x[0]*100).toFixed(1)}%)`).join(" | ");
        updateStatus("Lượt của bạn");
      } catch (e) {
        updateStatus("Lỗi kết nối server!");
      }
      thinking = false;
    }

    function onSnapEnd() { board.position(game.fen()); }

    function resetGame() {
      game.reset();
      board.start();
      document.getElementById("winprob").innerText = "50.0%";
      document.getElementById("bar").style.width = "50%";
      document.getElementById("top3").innerText = "Kéo thả quân cờ để đi.";
      updateStatus("Lượt của bạn (Trắng)");
    }

    const board = Chessboard('board', {
      draggable: true,
      position: 'start',
      pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png',
      onDragStart,
      onDrop,
      onSnapEnd
    });
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path != "/api/move":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        board = chess.Board(body["fen"])
        if board.is_game_over():
            resp = {"move": None, "top_k": [], "win_prob": 0.5}
        else:
            top_k, win_prob = ai_think(board)
            resp = {"move": top_k[0][1], "top_k": top_k, "win_prob": win_prob}
        data = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start_cloudflared(port: int):
    try:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://localhost:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in proc.stdout:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if m:
                print(f"\n>>> MỞ LINK NÀY TRÊN TRÌNH DUYỆT: {m.group(0)}\n", flush=True)
                break
    except FileNotFoundError:
        print(f"Server running at http://localhost:{port} (cài cloudflared để có link public).", flush=True)


if __name__ == "__main__":
    threading.Thread(target=start_cloudflared, args=(PORT,), daemon=True).start()
    print(f"Starting web server on port {PORT}...", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
