"""
Bot Lichess cho v4.1 / G3: tự thách đấu các BOT khác (ván tính điểm) và nhận lời thách đấu, mỗi lúc một ván.

Chuẩn bị (một lần):
  1. Token tại https://lichess.org/account/oauth/token/create với 2 quyền: "Play games with the bot API" (bot:play)
     và "Create, accept, decline challenges" (challenge:write).
  2. Token để trong biến môi trường, KHÔNG ghi vào file hay gửi cho ai:
       PowerShell:  $env:LICHESS_TOKEN = Read-Host "Token" -MaskInput
       Colab:       import os, getpass; os.environ["LICHESS_TOKEN"] = getpass.getpass("Token: ")
  3. Nâng tài khoản lên BOT nếu chưa (không đảo ngược được):  python lichess_bot.py --upgrade

Chạy:  python lichess_bot.py --ckpt model.pt [--tc 300+3] [--syzygy DIR] [--rounds 2 --wdl-mix 0.5]
Ctrl+C một lần: chơi nốt ván đang dở rồi thoát. Hai lần: thoát ngay (ván dở sẽ thua vì hết giờ nếu không chạy lại).
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sys
import threading
import time

import chess
import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def speed_of(limit: int, inc: int) -> str:
    """Nhóm điểm của Lichess theo thời lượng ước tính (giây) = limit + 40 * inc."""
    t = limit + 40 * inc
    return "bullet" if t < 180 else "blitz" if t < 480 else "rapid" if t < 1500 else "classical"


OPP_CLOCK = {"t": None}   # đồng hồ đối thủ lúc mình đang tính (move() ghi vào)


def think_time(clock: float, inc: float, ply: int, max_think: float, lag: float = 0.3) -> float:
    """Số giây nghĩ cho một nước: chia đồng hồ cho số nước còn lại dự kiến, cộng phần lớn giây cộng thêm, chừa độ trễ mạng."""
    if inc < 1:  # không có giây cộng: mọi nước đều mất thêm độ trễ, phải để dành cho cả ván dài
        left = max(35.0, 65.0 - ply / 4.0)
        return max(0.03, min(clock / left - lag, max_think))
    left = max(18.0, 42.0 - ply / 4.0)
    t = clock / left + 0.75 * inc
    return max(0.05, min(t, max_think, 0.2 * clock, clock - 1.5))


class Lichess:
    """Gọi API. Bị 429 thì mọi lệnh cùng chờ, đúng quy định của Lichess."""

    def __init__(self, token: str, base: str):
        self.base, self.local = base.rstrip("/"), threading.local()
        self.headers = {"Authorization": f"Bearer {token}", "User-Agent": "chess-bot"}
        self.blocked_until = 0.0

    def _s(self):
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
            self.local.s.headers.update(self.headers)
        return self.local.s

    def call(self, method: str, path: str, data=None, tries: int = 4, wait: bool = True, timeout=15):
        """(status, dữ liệu JSON). status 0 = lỗi mạng sau mọi lần thử. wait=False: không chờ khi đang bị 429."""
        for k in range(tries):
            pause = self.blocked_until - time.time()
            if pause > 0:
                if not wait:
                    return 429, {}
                time.sleep(pause)
            try:
                r = self._s().request(method, self.base + path, data=data, timeout=timeout)
            except requests.RequestException:
                time.sleep(0.5 * 2 ** k)
                continue
            try:
                body = r.json()
            except ValueError:
                body = {}
            if r.status_code == 429:
                rl = body.get("ratelimit") if isinstance(body, dict) else None
                sec = max(60, int((rl or {}).get("seconds", 60)))
                if path.startswith("/api/challenge"):  # hạn mức riêng của việc thách đấu: không chặn việc đi quân
                    return 429, {"seconds": sec}
                self.blocked_until = time.time() + 60
                log("Lichess báo gọi quá nhanh, chờ 60 giây")
                continue
            if r.status_code >= 500:
                time.sleep(0.5 * 2 ** k)
                continue
            return r.status_code, body
        return 0, {}

    def stream(self, path: str):
        """Luồng ndjson. Dòng trống (Lichess gửi mỗi vài giây) => None. Quá 30 giây im lặng => lỗi để nối lại."""
        with requests.get(self.base + path, headers=self.headers, stream=True, timeout=(15, 30)) as r:
            if r.status_code == 429:
                self.blocked_until = time.time() + 60
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                yield json.loads(line) if line else None


class Engine:
    def __init__(self, args):
        import torch
        from chess_wm import ChessWorldModelV4, WorldModelConfig
        from chess_wm.grounded_search import GroundedPUCT
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
        model = ChessWorldModelV4(WorldModelConfig(**ck["cfg"]))
        model.load_state_dict(ck["model"])
        model.to(dev).eval()
        self.lock = threading.Lock()    # một bộ search, mỗi lúc chỉ một ván được dùng
        self.s = GroundedPUCT(model, dev, vl_batch=args.vl_batch, syzygy_path=args.syzygy, rounds=args.rounds, wdl_mix=args.wdl_mix,
                              rethink=args.rethink, c_puct=args.c_puct, fpu_reduction=args.fpu, policy_temp=args.policy_temp)
        msg = self.s.pick_precision()
        if msg:
            log(msg)
        self.search(chess.Board(), 1.0)  # làm nóng GPU
        r = self.search(chess.Board(), 1.0)
        log(f"Model sẵn sàng trên {dev} | search {'Rust' if self.s.pool is not None else 'Python'} | "
            f"{r.stats.nodes / max(r.stats.seconds, 1e-6):.0f} nodes/s")

    def search(self, board: chess.Board, seconds: float):
        """seconds tính cả lúc chờ ván khác dùng xong bộ search."""
        t = time.time()
        with self.lock:
            return self.s.search([board], movetime=max(0.03, seconds - (time.time() - t)))[0]


class Bot:
    def __init__(self, api: Lichess, engine, args):
        self.api, self.engine, self.args = api, engine, args
        self.tcs = [tuple(int(x) for x in tc.split("+")) for tc in args.tc.split(",")]
        self.pick_tc()
        self.me = ""
        self.lock = threading.Lock()
        self.games = {}                 # game_id -> thread
        self.avoid = {}                 # bot -> thời điểm được thách lại
        self.pending = None             # (challenge_id, tên, hạn chờ)
        self.declined = set()
        self.answered = set()           # lời thách đã thành ván / bị từ chối (sự kiện có thể tới trước phản hồi của lệnh thách)
        self.next_challenge = 0.0
        self.stop = False
        self.t0 = time.time()
        self.lag = 0.3                  # giây mất thêm mỗi nước (mạng), đo từ lệnh gửi nước
        self.score = [0, 0, 0]

    def pick_tc(self):
        self.limit, self.inc = random.choice(self.tcs)
        self.speed = speed_of(self.limit, self.inc)

    # ---------------------------------------------------------------- tài khoản
    def account(self) -> dict:
        code, me = self.api.call("GET", "/api/account")
        if code != 200:
            raise SystemExit(f"LỖI: không đăng nhập được (mã {code}). Token sai, đã bị thu hồi hoặc thiếu quyền.")
        return me

    def rating(self) -> int:
        return int(self.account().get("perfs", {}).get(self.speed, {}).get("rating", 1500))

    # ---------------------------------------------------------------- vòng chính
    def run(self):
        me = self.account()
        self.me = me["id"]
        if me.get("title") != "BOT":
            raise SystemExit(f"LỖI: {self.me} chưa phải tài khoản BOT. Chạy: python lichess_bot.py --upgrade")
        log(f"Đăng nhập: {self.me} | {self.speed} {self.args.tc} | điểm hiện tại {self.rating()}")
        # Lời thách còn treo từ lần chạy trước: hủy hết, kẻo được nhận muộn rồi phải đánh hai ván một lúc
        _, old = self.api.call("GET", "/api/challenge")
        for ch in old.get("out", []) if isinstance(old, dict) else []:
            self.api.call("POST", f"/api/challenge/{ch['id']}/cancel", tries=1)
        threading.Thread(target=self.events, daemon=True).start()
        while True:
            try:
                time.sleep(1)
                done = (self.args.max_games and sum(self.score) >= self.args.max_games) or \
                       (self.args.hours and time.time() - self.t0 > self.args.hours * 3600)
                with self.lock:
                    self.games = {g: t for g, t in self.games.items() if t.is_alive()}
                    busy = bool(self.games)
                if (self.stop or done) and not busy:
                    break
                if not busy and not self.stop and not done and not self.args.no_challenge:
                    self.matchmake()
            except KeyboardInterrupt:
                if self.stop:
                    raise SystemExit("Thoát ngay.")
                self.stop = True
                log("Sẽ thoát sau khi xong ván đang chơi (Ctrl+C lần nữa để thoát ngay)")
        self.cancel_pending()
        log(f"Nghỉ. Thắng {self.score[0]}, hòa {self.score[1]}, thua {self.score[2]}")

    def events(self):
        while True:
            try:
                for ev in self.api.stream("/api/stream/event"):
                    if ev:
                        self.on_event(ev)
            except (requests.RequestException, ValueError) as e:
                log(f"Mất luồng sự kiện ({type(e).__name__}), nối lại")
            time.sleep(max(3.0, self.api.blocked_until - time.time()))

    def on_event(self, ev: dict):
        kind = ev.get("type")
        if kind == "challenge":
            self.on_challenge(ev["challenge"])
        elif kind == "challengeDeclined":
            ch = ev["challenge"]
            self.declined.add(ch["id"])
            self.answered.add(ch["id"])
            if self.pending and ch["id"] == self.pending[0]:
                log(f"{self.pending[1]} từ chối: {ch.get('declineReason', '')}")
                self.avoid[self.pending[1].lower()] = time.time() + 6 * 3600
                self.pending = None
        elif kind == "gameStart":
            gid = ev["game"].get("gameId") or ev["game"]["id"]
            self.answered.add(gid)
            with self.lock:
                if gid not in self.games:
                    t = threading.Thread(target=self.play, args=(gid,), daemon=True)
                    self.games[gid] = t
                    t.start()
            if self.pending and self.pending[0] == gid:
                self.pending = None
            else:
                self.cancel_pending()  # vào ván khác rồi: rút lời thách đang treo

    # ---------------------------------------------------------------- thách đấu
    def on_challenge(self, ch: dict):
        who = ch.get("challenger") or {}
        if who.get("id") == self.me:
            return
        tc = ch.get("timeControl") or {}
        reason = None
        if ch["variant"]["key"] != "standard":
            reason = "standard"
        elif tc.get("type") != "clock":
            reason = "timeControl"
        elif tc["limit"] < 60:
            reason = "tooFast"
        elif tc["limit"] > 1800:
            reason = "tooSlow"
        elif who.get("title") != "BOT" and self.args.bots_only:
            reason = "onlyBot"
        elif self.games or self.stop:
            reason = "later"
        elif (self.args.decline_below is not None and isinstance(who.get("rating"), int)
              and who["rating"] < self.rating() - self.args.decline_below):
            reason = "generic"   # đối thủ yếu hơn quá nhiều: để dành lượt cho bot mạnh
        if reason:
            self.api.call("POST", f"/api/challenge/{ch['id']}/decline", {"reason": reason})
            return
        self.cancel_pending()
        log(f"Nhận lời {who.get('name')} ({who.get('rating')}) {tc.get('show')}")
        self.api.call("POST", f"/api/challenge/{ch['id']}/accept")

    def cancel_pending(self):
        p, self.pending = self.pending, None
        if p:
            self.api.call("POST", f"/api/challenge/{p[0]}/cancel", tries=1)

    def matchmake(self):
        now = time.time()
        if self.pending:
            if now > self.pending[2]:
                log(f"{self.pending[1]} không trả lời")
                self.avoid[self.pending[1].lower()] = now + 2 * 3600
                self.cancel_pending()
            return
        if now < self.next_challenge:
            return
        self.next_challenge = now + self.args.challenge_every
        self.pick_tc()
        mine = self.rating()
        bots = []
        try:
            for b in self.api.stream("/api/bot/online?nb=300"):
                if not b or b["id"] == self.me or b.get("tosViolation") or b.get("disabled"):
                    continue
                perf = b.get("perfs", {}).get(self.speed, {})
                r = perf.get("rating", 0)
                lo = mine - (self.args.range_down if self.args.range_down is not None else self.args.range)
                hi = mine + (self.args.range_up if self.args.range_up is not None else self.args.range)
                if perf.get("games", 0) >= 20 and lo <= r <= hi and self.avoid.get(b["id"], 0) < now:
                    bots.append((b["username"], r))
        except (requests.RequestException, ValueError) as e:
            log(f"Không lấy được danh sách bot ({type(e).__name__})")
            return
        if not bots:
            log(f"Không có bot nào trong khoảng điểm đặt quanh {mine} đang rảnh, thử lại sau 5 phút")
            self.next_challenge = now + 300
            return
        # --hunt: ưu tiên bot điểm CAO hơn mình (trọng số tăng theo chênh lệch), bot thấp hơn chỉ là dự phòng
        if self.args.hunt:
            wts = [max(0.05, 1.0 + (r - mine) / 100.0) if r >= mine else 0.05 for _, r in bots]
            name, r = random.choices(bots, weights=wts, k=1)[0]
        else:
            name, r = random.choice(bots)
        code, res = self.api.call("POST", f"/api/challenge/{name}", {
            "rated": "false" if self.args.casual else "true", "clock.limit": self.limit, "clock.increment": self.inc,
            "color": "random", "variant": "standard"}, tries=1)
        if code == 200:
            log(f"Thách đấu {name} ({r}) {self.speed} {self.limit}+{self.inc}; mình {mine}")
            self.pending = ((res.get("challenge") or res)["id"], name, time.time() + 15)
            if self.pending[0] in self.declined:
                self.avoid[name.lower()] = now + 6 * 3600
            if self.pending[0] in self.answered:
                self.pending = None
            elif self.games:  # vừa vào một ván khác trong lúc gửi lời thách
                self.cancel_pending()
        elif code == 429:
            self.next_challenge = now + res["seconds"]
            log(f"Hết lượt thách đấu tạm thời, chờ {res['seconds'] // 60} phút (vẫn nhận lời thách đấu)")
        else:
            self.avoid[name.lower()] = now + 24 * 3600
            log(f"Không thách được {name} (mã {code}): {str(res.get('error', ''))[:150]}")
            if code in (401, 403):
                raise SystemExit("LỖI: token thiếu quyền challenge:write. Tạo token mới có cả 2 quyền (xem đầu file).")

    # ---------------------------------------------------------------- chơi
    def play(self, gid: str):
        white, opp, finished, failed = True, "?", False, 0
        while not finished:
            try:
                for ev in self.api.stream(f"/api/bot/game/stream/{gid}"):
                    if not ev or ev["type"] not in ("gameFull", "gameState"):
                        continue
                    failed = 0
                    if ev["type"] == "gameFull":
                        white = ev["white"].get("id") == self.me
                        o = ev["black" if white else "white"]
                        if opp == "?":
                            opp = f"{o.get('name', o.get('aiLevel', '?'))} ({o.get('rating', '?')})"
                            log(f"[{gid}] {'Trắng' if white else 'Đen'} gặp {opp}  https://lichess.org/{gid}")
                        state = ev["state"]
                    else:
                        state = ev
                    if state["status"] not in ("created", "started"):
                        finished = True
                        self.finish(gid, opp, white, state)
                        break
                    try:
                        self.move(gid, white, state)
                    except requests.RequestException:
                        raise
                    except Exception as e:  # lỗi search: báo đúng tên, không nhầm với lỗi mạng
                        raise RuntimeError(f"khi đi quân: {type(e).__name__}: {e}") from e
            except (requests.RequestException, ValueError) as e:
                failed += 1
                log(f"[{gid}] mất kết nối ({type(e).__name__}), nối lại")
                if failed > 30:
                    log(f"[{gid}] bỏ ván sau 30 lần nối hỏng")
                    return
            except Exception as e:  # lỗi lạ trong search không được làm chết ván: nối lại sẽ nhận lại thế cờ
                failed += 1
                log(f"[{gid}] lỗi {type(e).__name__}: {e}")
                if failed > 5:
                    self.api.call("POST", f"/api/bot/game/{gid}/resign")
                    return
            if not finished:
                time.sleep(1)

    def move(self, gid: str, white: bool, state: dict):
        board = chess.Board()
        for u in state["moves"].split():
            board.push_uci(u)
        if (board.turn == chess.WHITE) != white or board.is_game_over():
            return
        ms = lambda k: state[k] / 1000.0
        me, inc = (ms("wtime"), ms("winc")) if white else (ms("btime"), ms("binc"))
        OPP_CLOCK["t"] = ms("btime") if white else ms("wtime")   # cho bot v5: dư giờ hơn đối thủ thì nghĩ lâu hơn
        t = think_time(me, inc, board.ply(), self.args.max_think, self.lag)
        r = self.engine.search(board, max(0.03, t / max(1, len(self.games))))  # lỡ có nhiều ván thì chia nhau thời gian
        if state.get("bdraw" if white else "wdraw") and r.root_q <= 0.5:
            code, _ = self.api.call("POST", f"/api/bot/game/{gid}/draw/yes", tries=1, wait=False)
            if code == 200:
                log(f"[{gid}] nhận hòa")
                return
        t = time.time()
        code, res = self.api.call("POST", f"/api/bot/game/{gid}/move/{r.move.uci()}", timeout=(4, 6))
        self.lag = 0.8 * self.lag + 0.2 * min(1.0, time.time() - t + 0.05)
        log(f"[{gid}] {board.fullmove_number}{'.' if white else '...'}{board.san(r.move)} | điểm {r.root_q:.2f} | "
            f"{r.stats.nodes} nodes | đồng hồ {me:.0f}s" + ("" if code == 200 else f" | LỖI gửi nước {code} {res}"))
        if code != 200:
            # Nước chưa chắc đã tới: vẫn là lượt mình thì Lichess không gửi sự kiện nào nữa, ngồi chờ là hết giờ.
            # Nối lại luồng để nhận thế cờ thật rồi đi tiếp (nước đã tới thì move() tự bỏ qua vì không còn lượt mình).
            raise requests.ConnectionError(f"gửi nước hỏng, mã {code}")

    def finish(self, gid: str, opp: str, white: bool, state: dict):
        w = state.get("winner")
        if state["status"] == "aborted":
            log(f"[{gid}] ván bị hủy")
        else:
            k = 1 if w is None else 0 if (w == "white") == white else 2
            self.score[k] += 1
            log(f"[{gid}] {('THẮNG', 'HÒA', 'THUA')[k]} {opp} ({state['status']}) | tổng {self.score[0]}-{self.score[1]}-{self.score[2]}")
        self.next_challenge = max(self.next_challenge, time.time() + 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--upgrade", action="store_true", help="Nâng tài khoản lên BOT (không đảo ngược được)")
    ap.add_argument("--tc", default="300+3", help="Đồng hồ khi đi thách đấu: giây+giây cộng; nhiều loại cách nhau dấu phẩy => bốc ngẫu nhiên")
    ap.add_argument("--range", type=int, default=250, help="Chỉ thách bot có điểm trong khoảng này quanh mình")
    ap.add_argument("--range-up", type=int, default=None, help="Thách bot điểm cao hơn mình tối đa ngần này (mặc định = --range)")
    ap.add_argument("--range-down", type=int, default=None, help="Thách bot điểm thấp hơn mình tối đa ngần này (mặc định = --range)")
    ap.add_argument("--decline-below", type=int, default=None, help="Từ chối lời thách từ đối thủ yếu hơn mình quá ngần này điểm")
    ap.add_argument("--hunt", action="store_true", help="Ưu tiên thách bot điểm cao hơn mình (thấp hơn chỉ khi không còn ai)")
    ap.add_argument("--challenge-every", type=float, default=20, help="Giây tối thiểu giữa hai lần thách đấu")
    ap.add_argument("--no-challenge", action="store_true", help="Chỉ ngồi chờ người khác thách")
    ap.add_argument("--bots-only", action="store_true", help="Từ chối người thật")
    ap.add_argument("--casual", action="store_true", help="Ván không tính điểm")
    ap.add_argument("--max-games", type=int, default=0, help="0 = chơi tới khi bấm Ctrl+C")
    ap.add_argument("--hours", type=float, default=0, help="Nghỉ sau ngần ấy giờ, đánh nốt ván đang dở (0 = không giới hạn)")
    ap.add_argument("--max-think", type=float, default=30.0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--wdl-mix", type=float, default=0.0)
    ap.add_argument("--c-puct", type=float, default=1.75)
    ap.add_argument("--fpu", type=float, default=0.15)
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--rethink", default="", help="G4: checkpoint module nghĩ lại sau khi tính")
    ap.add_argument("--vl-batch", type=int, default=32)
    ap.add_argument("--syzygy", default=None)
    ap.add_argument("--api", default="https://lichess.org", help=argparse.SUPPRESS)
    args = ap.parse_args()
    token = os.environ.get("LICHESS_TOKEN", "").strip()
    if not token:
        raise SystemExit("Thiếu biến môi trường LICHESS_TOKEN (xem hướng dẫn đầu file)")
    api = Lichess(token, args.api)
    if args.upgrade:
        print(*api.call("POST", "/api/bot/account/upgrade", tries=1))
        return
    if not args.ckpt:
        raise SystemExit("Cần --ckpt")
    Bot(api, Engine(args), args).run()


if __name__ == "__main__":
    main()
