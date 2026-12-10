"""
Web UI (drag-and-drop chessboard.js) to play against Chess World Model v4.1 (or a v3.1 checkpoint).
Colab:
    !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared
    %cd /content/chess-mind/chess_world_model_v4.1_final
    !python web_play.py --mode voc
Options: --ckpt PATH (v3 or v4, auto-detected), --mode 0-search|voc|mcts, --sims 64, --port 7860
"""
from __future__ import annotations
import argparse
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from chess_wm import LatentMCTS, uci_to_action_id  # noqa: E402
from chess_wm.dataset import encode_board_v4  # noqa: E402
from eval_arena import DEFAULT_CKPT_V4, V3Player, load_player, select_move  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--ckpt", type=str, default=os.environ.get("CHESS_WM_CKPT", DEFAULT_CKPT_V4))
p.add_argument("--arch", type=str, default="auto", choices=["auto", "v3", "v4"])
p.add_argument("--mode", type=str, default="voc", choices=["0-search", "voc", "mcts"])
p.add_argument("--sims", type=int, default=64)
p.add_argument("--voc-config", type=str, default=None)
p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ARCH = load_player(args.ckpt, args.arch, device, voc_json=args.voc_config)
MODE = "0-search" if ARCH == "v3" else args.mode
mcts = LatentMCTS(model, num_simulations=args.sims) if MODE == "mcts" else None
LOCK = threading.Lock()
LABEL = f"{ARCH} · {os.path.basename(args.ckpt)} · {MODE}"
print(f"AI = {LABEL} on {device}", flush=True)


def rep_count_from_history(fens):
    """Times the current position (last FEN) appeared before, from the game's FEN history."""
    if not fens:
        return 0
    key = lambda f: " ".join(f.split()[:4])
    cur = key(fens[-1])
    return sum(1 for f in fens[:-1] if key(f) == cur)


@torch.no_grad()
def ai_think(board: chess.Board, rep: int, top_k: int = 3):
    is_black = board.turn == chess.BLACK
    if isinstance(model, V3Player):
        st = model.extract(board)
        sq = torch.from_numpy(st["sq_feats"]).unsqueeze(0).to(device)
        ru = torch.from_numpy(st["rule_feats"]).unsqueeze(0).to(device)
        preds = model.model.predict(model.model.encode(sq, ru), include_policy_value=True, include_aux=False)
        probs_v = torch.softmax(preds["value_logits"][0].float(), dim=-1)
        centers = torch.linspace(0.5 / probs_v.numel(), 1 - 0.5 / probs_v.numel(), probs_v.numel(), device=device)
        win_prob = float((probs_v * centers).sum())
        to_aid = lambda u: model.uci_to_aid(u, is_black_turn=is_black)
    else:
        res = encode_board_v4(board)
        sq = torch.from_numpy(res[0]).unsqueeze(0).to(device)
        ru = torch.from_numpy(res[1]).unsqueeze(0).to(device)
        preds = model.predict(model.encode(sq, ru), include_policy_value=True, include_voc=False, include_aux=False)
        v, _ = model.heads.value_head.value_stats(preds["value_logits"])
        win_prob = float(v.reshape(-1)[0])
        to_aid = lambda u: uci_to_action_id(u, is_black_turn=is_black)

    probs = torch.softmax(preds["policy_logits"][0].float(), dim=-1)
    scored = sorted(((float(probs[to_aid(mv.uci())]), mv.uci()) for mv in board.legal_moves), reverse=True)

    mv, depth = select_move(model, board, rep, MODE, device, mcts)
    return mv.uci(), scored[:top_k], win_prob, depth


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chess World Model</title>
  <link rel="stylesheet" href="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.css" />
  <style>
    body { font-family: system-ui, sans-serif; background: #18181b; color: #f4f4f5; display: flex; justify-content: center; padding: 24px; margin: 0; }
    .wrap { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; max-width: 960px; }
    #board { width: 480px; max-width: 92vw; }
    .panel { width: 340px; background: #27272a; padding: 18px; border-radius: 12px; }
    h2 { margin: 0 0 4px; font-size: 18px; }
    .sub { color: #a1a1aa; font-size: 13px; margin-bottom: 12px; }
    .btns { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
    button { flex: 1; padding: 9px; border: none; border-radius: 8px; cursor: pointer; font-weight: 600; background: #3b82f6; color: white; }
    button.sec { background: #3f3f46; }
    .stat { font-size: 14px; line-height: 1.6; background: #18181b; padding: 12px; border-radius: 8px; }
    .bar-bg { height: 10px; background: #3f3f46; border-radius: 5px; overflow: hidden; margin: 8px 0; }
    .bar-fill { height: 100%; background: #22c55e; width: 50%; transition: width 0.25s; }
    textarea { width: 100%; height: 90px; margin-top: 10px; background: #18181b; color: #e4e4e7; border: 1px solid #3f3f46; border-radius: 8px; font-size: 12px; box-sizing: border-box; }
  </style>
</head>
<body>
  <div class="wrap">
    <div id="board"></div>
    <div class="panel">
      <h2>Chess World Model</h2>
      <div class="sub">__LABEL__</div>
      <div class="btns">
        <button onclick="newGame('w')">Cầm Trắng</button>
        <button onclick="newGame('b')">Cầm Đen</button>
      </div>
      <div class="btns">
        <button class="sec" onclick="undo()">Đi lại</button>
        <button class="sec" onclick="board.flip()">Xoay bàn</button>
      </div>
      <div class="stat">
        <div>Trạng thái: <b id="status">Lượt của bạn (Trắng)</b></div>
        <div>AI thắng (góc nhìn AI): <b id="winprob">50.0%</b> <span id="depth" style="color:#a1a1aa"></span></div>
        <div class="bar-bg"><div class="bar-fill" id="bar"></div></div>
        <div id="top3" style="color:#a1a1aa;">Kéo thả quân cờ để đi.</div>
      </div>
      <textarea id="pgn" readonly placeholder="PGN (copy sang lichess.org/paste)"></textarea>
    </div>
  </div>

  <script src="https://code.jquery.com/jquery-3.7.1.min.js"></script>
  <script src="https://unpkg.com/@chrisoakman/chessboardjs@1.0.0/dist/chessboard-1.0.0.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/chess.js/0.10.3/chess.min.js"></script>
  <script>
    const game = new Chess();
    let thinking = false;
    let human = 'w';
    let fens = [game.fen()];

    function setStatus(msg) {
      if (game.game_over()) {
        if (game.in_checkmate()) msg = "Chiếu hết! " + (game.turn() === 'w' ? "Đen thắng" : "Trắng thắng");
        else msg = "Hòa cờ!";
      }
      document.getElementById("status").innerText = msg;
      document.getElementById("pgn").value = game.pgn();
    }

    function onDragStart(source, piece) {
      if (thinking || game.game_over() || game.turn() !== human) return false;
      if (piece[0] !== human) return false;
    }

    function onDrop(source, target) {
      const move = game.move({ from: source, to: target, promotion: 'q' });
      if (move === null) return 'snapback';
      fens.push(game.fen());
      setStatus("");
      if (!game.game_over()) aiMove();
    }

    async function aiMove() {
      thinking = true;
      setStatus("AI đang tính...");
      try {
        const res = await fetch('api/move', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fens: fens })
        });
        const data = await res.json();
        if (data.move) {
          game.move({ from: data.move.slice(0, 2), to: data.move.slice(2, 4), promotion: data.move[4] || 'q' });
          fens.push(game.fen());
          board.position(game.fen());
        }
        const wp = (data.win_prob * 100).toFixed(1);
        document.getElementById("winprob").innerText = wp + "%";
        document.getElementById("bar").style.width = wp + "%";
        document.getElementById("depth").innerText = data.depth ? `(depth ${data.depth})` : "";
        document.getElementById("top3").innerHTML = "AI đi: <b>" + data.move + "</b><br>Top-3 policy: " +
          data.top_k.map(x => `${x[1]} (${(x[0]*100).toFixed(1)}%)`).join(" | ");
        setStatus("Lượt của bạn");
      } catch (e) {
        setStatus("Lỗi kết nối server!");
      }
      thinking = false;
    }

    function onSnapEnd() { board.position(game.fen()); }

    function newGame(color) {
      if (thinking) return;
      human = color;
      game.reset();
      fens = [game.fen()];
      board.orientation(color === 'w' ? 'white' : 'black');
      board.start();
      document.getElementById("winprob").innerText = "50.0%";
      document.getElementById("bar").style.width = "50%";
      document.getElementById("depth").innerText = "";
      document.getElementById("top3").innerText = "Kéo thả quân cờ để đi.";
      setStatus(color === 'w' ? "Lượt của bạn (Trắng)" : "AI đi trước...");
      if (color === 'b') aiMove();
    }

    function undo() {
      if (thinking) return;
      game.undo(); fens.pop();
      if (game.turn() !== human) { game.undo(); fens.pop(); }
      board.position(game.fen());
      setStatus("Lượt của bạn");
    }

    const board = Chessboard('board', {
      draggable: true,
      position: 'start',
      pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png',
      onDragStart, onDrop, onSnapEnd
    });
  </script>
</body>
</html>
""".replace("__LABEL__", LABEL)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *a):
        pass

    def do_GET(self):
        data = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if not self.path.endswith("/api/move"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        fens = body.get("fens") or [body.get("fen")]
        board = chess.Board(fens[-1])
        if board.is_game_over():
            resp = {"move": None, "top_k": [], "win_prob": 0.5, "depth": 0}
        else:
            with LOCK:
                mv, top_k, win_prob, depth = ai_think(board, rep_count_from_history(fens))
            resp = {"move": mv, "top_k": top_k, "win_prob": win_prob, "depth": depth}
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
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for line in proc.stdout:
            m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
            if m:
                print(f"\n>>> MỞ LINK NÀY TRÊN TRÌNH DUYỆT: {m.group(0)}\n", flush=True)
                break
    except FileNotFoundError:
        print(f"Không thấy cloudflared — server chạy ở http://localhost:{port}", flush=True)


if __name__ == "__main__":
    threading.Thread(target=start_cloudflared, args=(args.port,), daemon=True).start()
    print(f"Starting web server on port {args.port}...", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()
