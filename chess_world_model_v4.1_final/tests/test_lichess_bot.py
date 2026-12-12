"""Thử lichess_bot.py với một Lichess GIẢ chạy trên máy (không gọi ra mạng):
  python tests/test_lichess_bot.py <ckpt.pt>
Máy chủ giả: 1 bot từ chối, 1 bot nhận; đối thủ đi ngẫu nhiên; có một lần đứt luồng giữa ván và một lần 429 khi thách đấu."""
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = {"events": queue.Queue(), "games": {}, "log": [], "challenges": 0, "cut": 0}


class Game:
    def __init__(self, gid, bot_white):
        self.gid, self.white, self.b, self.cv, self.status, self.winner = gid, bot_white, chess.Board(), threading.Condition(), "started", None
        if not bot_white:
            self.b.push(random.choice(list(self.b.legal_moves)))

    def state(self):
        d = {"type": "gameState", "moves": " ".join(m.uci() for m in self.b.move_stack), "wtime": 4000, "btime": 4000, "winc": 100,
             "binc": 100, "status": self.status}
        if self.winner:
            d["winner"] = self.winner
        return d

    def check(self):
        o = self.b.outcome(claim_draw=True)
        if o or self.b.ply() > 60:
            self.status = "mate" if o and o.winner is not None else "draw"
            self.winner = None if not o or o.winner is None else ("white" if o.winner else "black")

    def move(self, u):
        with self.cv:
            m = chess.Move.from_uci(u)
            if m not in self.b.legal_moves or (self.b.turn == chess.WHITE) != self.white:
                return False
            self.b.push(m)
            self.check()
            if self.status == "started":
                self.b.push(random.choice(list(self.b.legal_moves)))
                self.check()
            self.cv.notify_all()
            return True


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def out(self, obj, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def line(self, obj):
        self.wfile.write((json.dumps(obj) + "\n").encode() if obj else b"\n")
        self.wfile.flush()

    def do_GET(self):
        p = self.path
        if p == "/api/challenge":
            return self.out({"in": [], "out": [{"id": "stale"}]})
        if p == "/api/account":
            return self.out({"id": "me", "title": "BOT", "perfs": {"blitz": {"rating": 2000}}})
        self.send_response(200)
        self.end_headers()
        try:
            if p.startswith("/api/bot/online"):
                for n, r in (("me", 2000), ("Nope", 2050), ("Yes", 1950), ("TooStrong", 2900)):
                    self.line({"id": n.lower(), "username": n, "perfs": {"blitz": {"rating": r, "games": 99}}})
            elif p == "/api/stream/event":
                while True:
                    try:
                        self.line(S["events"].get(timeout=1))
                    except queue.Empty:
                        self.line(None)
            else:
                g = S["games"][p.rsplit("/", 1)[1]]
                full = {"type": "gameFull", "white": {"id": "me" if g.white else "yes", "name": "x", "rating": 1950},
                        "black": {"id": "yes" if g.white else "me", "name": "y", "rating": 1950}, "state": g.state()}
                self.line(full)
                seen = g.b.ply()
                while g.status == "started" or g.b.ply() != seen:
                    with g.cv:
                        g.cv.wait_for(lambda: g.b.ply() != seen, 1)
                    if g.b.ply() != seen:
                        seen = g.b.ply()
                        if S["cut"] == 0 and seen > 8:
                            S["cut"] = 1
                            return  # đứt luồng giữa ván: bot phải nối lại và đi tiếp
                        self.line(g.state())
        except (ConnectionError, OSError):
            pass

    def do_POST(self):
        p, n = self.path, int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n).decode()
        S["log"].append((p, body))
        q = p.split("/")
        if p.startswith("/api/bot/game/") and q[5] == "move":
            return self.out({"ok": True}) if S["games"][q[4]].move(q[6]) else self.out({"error": "illegal"}, 400)
        if p.startswith("/api/challenge/") and len(q) == 4:
            S["challenges"] += 1
            if S["challenges"] == 2:
                return self.out({"error": "x", "ratelimit": {"key": "k", "seconds": 1}}, 429)
            cid = f"c{S['challenges']}"
            self.out({"id": cid})
            time.sleep(0.2)
            if q[3] == "Nope":
                S["events"].put({"type": "challengeDeclined", "challenge": {"id": cid, "declineReason": "no"}})
            else:
                S["games"][cid] = Game(cid, len(S["games"]) % 2 == 0)
                S["events"].put({"type": "gameStart", "game": {"gameId": cid}})
                if len(S["games"]) == 1:  # ván thứ hai chen ngang: bot phải đánh được cả hai
                    S["games"]["extra"] = Game("extra", True)
                    S["events"].put({"type": "gameStart", "game": {"gameId": "extra"}})
                S["events"].put({"type": "challenge", "challenge": {  # bị thách khi đang bận: phải từ chối "later"
                    "id": "hum", "challenger": {"id": "h", "name": "H"}, "variant": {"key": "standard"},
                    "timeControl": {"type": "clock", "limit": 300, "increment": 3, "show": "5+3"}}})
            return
        self.out({"ok": True})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    p = subprocess.Popen([sys.executable, "-u", "lichess_bot.py", "--ckpt", sys.argv[1], "--api", f"http://127.0.0.1:{srv.server_port}",
                          "--max-games", "2", "--tc", "300+3,180+2", "--challenge-every", "1", "--range", "300"], cwd=CODE, text=True, encoding="utf-8",
                         env={**os.environ, "LICHESS_TOKEN": "test"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    threading.Timer(240, p.kill).start()
    lines = []
    for x in p.stdout:
        lines.append(x)
        print(x, end="", flush=True)
    rc, text = p.wait(), "".join(lines)
    posts = [p for p, _ in S["log"]]
    assert rc == 0 and len(S["games"]) >= 2 and all(g.status != "started" for g in S["games"].values())
    assert posts.count("/api/challenge/Nope") <= 2  # một lần có thể dính 429; bị từ chối rồi thì không thách lại
    assert S["cut"] == 1 and "LỖI gửi" not in text and " lỗi " not in text and "/api/challenge/stale/cancel" in posts
    assert "/api/challenge/TooStrong" not in posts and "/api/challenge/me" not in posts
    assert ("/api/challenge/hum/decline", "reason=later") in S["log"]
    assert any("rated=true" in b and ("clock.limit=300" in b or "clock.limit=180" in b) for _, b in S["log"])
    print("PASS", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
