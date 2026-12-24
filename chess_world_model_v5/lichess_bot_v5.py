"""
Bot Lichess cho v5: dùng lại nguyên phần Lichess API + Bot của v4.1 (`../chess_world_model_v4.1_final/lichess_bot.py`),
chỉ thay Engine bằng PUCTv5 (search theo WDL, Q khởi tạo từ q_wdl).

Quản lý thời gian:
  - Hạn mềm = think_time của v4.1 (đồng hồ / số nước còn lại dự kiến + phần lớn giây cộng). Dừng sớm nếu nước dẫn đầu
    không thể bị vượt; quá hạn mềm mà search chưa ổn định (nước nhiều lượt thăm nhất khác nước q cao nhất, hoặc điểm tụt
    so với nước trước) thì nghĩ tiếp tới hạn cứng (--hard-mult x hạn mềm, không quá --hard-frac đồng hồ).
  - Ponder: đi xong thì nghĩ tiếp trên thế đối thủ phải đi; đối thủ đi xong, cây (giữ lại) được dùng cho nước của mình.

Chuẩn bị token / nâng tài khoản BOT: xem đầu file lichess_bot.py của v4.1.
Cần module Rust chess_v5_rust đã build (README: maturin develop --release).

Chạy:  python lichess_bot_v5.py --ckpt ckpt_best_infer.pt [--tc 300+3] [--syzygy DIR] [--q-init 0.5] [--cuda-graphs] [--no-ponder]
"""
from __future__ import annotations
import os
import random
import sys
import threading
import time

import chess
import chess.polyglot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "chess_world_model_v4.1_final"))
import lichess_bot as lb  # noqa: E402  (v4.1: Lichess, Bot, main)
from search_v5 import PUCTv5, SearchResult  # noqa: E402

ENGINE, BOT_ID = [None], [None]   # cho hook đọc rating trong luồng ván
CLOCK = {"clock": None, "inc": 0.0, "lag": 0.3}   # đồng hồ của nước đang tính (think_time của v4.1 ghi vào)
_think_time_v41 = lb.think_time


def _think_time(clock: float, inc: float, ply: int, max_think: float, lag: float = 0.3) -> float:
    """Hạn mềm: đồng hồ / số nước còn lại thực tế (~40 giảm dần, tối thiểu 18) + phần lớn giây cộng, nhân hệ số theo
    giai đoạn: khai cuộc ít (model thuộc), trung cuộc nhiều (nơi có nước vi tế), tàn cuộc vừa. Hạn cứng (nghĩ thêm khi
    search chưa ổn định) tính ở EngineV5.search."""
    CLOCK.update(clock=clock, inc=inc, lag=lag)
    move_no = ply // 2 + 1
    # trước đây giả định ~40 nước còn lại (tối thiểu 18) và trần 12% đồng hồ: bullet cuối ván bot còn 40s, đối thủ 8s => phí giờ
    left = max(12.0, 30.0 - 0.35 * move_no)
    if inc < 0.5:  # không có giây cộng: ván dài 70-95 nước từng hết giờ khi đang thắng +9, nên chừa giờ cho nhiều nước hơn
        left = max(25.0, left)
    phase = 0.6 if move_no <= 6 else 0.9 if move_no <= 10 else 1.35 if move_no <= 35 else 1.0
    t = (clock / left + 0.8 * inc) * phase - lag
    # dư giờ hơn đối thủ: nghĩ lâu hơn (tối đa x2), vì đối thủ hết giờ trước thì giờ dư của mình vô ích
    opp = lb.OPP_CLOCK.get("t")
    if opp is not None and opp > 0 and clock > 1.2 * opp:
        t *= min(2.0, 1.0 + 0.5 * (clock / opp - 1.0))
    return max(0.05, min(t, max_think, 0.15 * clock, clock - 1.5 - 3 * lag))


class EngineV5:
    PONDER_SECONDS = 120.0    # chặn trên một lượt ponder (ván kết thúc / đối thủ bỏ đi mà không ai dừng)
    PONDER_NODES = 300_000    # chặn bộ nhớ cây khi ponder lâu

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.ponder_thread = None
        self.ponder_board = None
        self.ponder_nodes = 0
        self.last = None          # (ply, root_q) của nước trước, để thấy điểm tụt
        self.book = None
        self.book_rng = random.Random()
        if getattr(args, "book", None):
            if not os.path.exists(args.book):
                raise SystemExit(f"Không thấy sổ khai cuộc Polyglot: {args.book}")
            self.book = chess.polyglot.open_reader(args.book)
            lb.log(f"Sổ khai cuộc Polyglot: {args.book} (tới ply {args.book_depth}, top {args.book_top})")
        self.s = PUCTv5(args.ckpt, vl_batch=args.vl_batch, c_puct=args.c_puct, policy_temp=args.policy_temp,
                        q_init=args.q_init, fpu=args.fpu, syzygy_path=args.syzygy, compile_model=args.compile,
                        cuda_graphs=args.cuda_graphs, memory=args.memory, light=args.light, reflex=args.reflex, forget=args.forget,
                        anchor=args.anchor, root_c=args.root_c, fog=args.fog,
                        sweep=args.sweep, live=args.live, grow=args.grow, tilt=args.tilt, duel=args.duel, sharp=args.sharp, crowd=args.crowd, optim=args.optim)
        self.s.contempt = args.contempt
        self.s.keep = args.keep
        lb.log("Làm nóng model" + (" (compile + ghi CUDA graphs, vài phút)" if args.compile or args.cuda_graphs else ""))
        self.s.warmup(log=lb.log)
        self.s.search(chess.Board(), 1.0)
        import torch
        gpu = torch.cuda.get_device_name(self.s.dev) if self.s.dev.type == "cuda" else "cpu"
        lb.log(f"Model v5 sẵn sàng trên {gpu} ({self.s.amp}), vl_batch {self.s.vl_batch}, "
               f"ponder {'bật' if args.ponder else 'tắt'}, hạn cứng x{args.hard_mult}")

    def set_opponent(self, mine, opp) -> None:
        """Contempt theo chênh rating, KHÔNG BAO GIỜ dưới --contempt (chủ repo: với mọi đối thủ đều phải ép tới cùng).
        Đối thủ yếu hơn => ghét hòa hơn nữa, tối đa --contempt-max."""
        c = self.args.contempt
        if self.args.contempt_auto and isinstance(mine, int) and isinstance(opp, int):
            c = min(max(self.args.contempt_max, c), max(c, c + (mine - opp) / 2000.0))
        self.s.contempt = c
        lb.log(f"    contempt {c:.2f} (bot {mine}, đối thủ {opp})")

    # ------------------------------------------------------------ ponder
    def stop_ponder(self) -> None:
        t = self.ponder_thread
        if t is None:
            return
        self.s.stop.set()
        t.join()
        self.s.stop.clear()
        self.ponder_thread = None

    def _ponder(self, board: chess.Board) -> None:
        with self.lock:
            try:
                r = self.s.search(board, movetime=self.PONDER_SECONDS, nodes=self.PONDER_NODES, ponder=True)
                self.ponder_nodes = r.stats.nodes
            except Exception as e:  # ponder hỏng không được làm hỏng ván
                lb.log(f"    ponder lỗi: {type(e).__name__}: {e}")

    def start_ponder(self, board: chess.Board, move: chess.Move) -> None:
        b = board.copy()
        b.push(move)
        if b.is_game_over() or b.legal_moves.count() < 2:
            return
        self.s.stop.clear()
        self.ponder_board = b
        self.ponder_nodes = 0
        self.ponder_thread = threading.Thread(target=self._ponder, args=(b,), daemon=True)
        self.ponder_thread.start()

    def _probe_book(self, board: chess.Board):
        if self.book is None or board.ply() >= self.args.book_depth:
            return None
        legal = set(board.legal_moves)
        entries = [e for e in self.book.find_all(board) if e.move in legal]
        if not entries:
            return None
        entries.sort(key=lambda e: -e.weight)
        top = entries[:max(1, self.args.book_top)]
        chosen = self.book_rng.choices(top, weights=[max(1, e.weight) for e in top], k=1)[0]
        return chosen, len(entries)

    # ------------------------------------------------------------ nước đi
    def search(self, board: chess.Board, seconds: float):
        t = time.time()
        pondered = self.ponder_thread is not None
        self.stop_ponder()

        bk = self._probe_book(board)
        if bk is not None:
            chosen, n_cand = bk
            mv = chosen.move
            lb.log(f"    book: {board.san(mv)} (w={chosen.weight}, {n_cand} nước trong sổ)")
            self.last = None
            r = SearchResult(mv, 0.5, 0.5, {mv.uci(): 1}, [mv.uci()], source="book")
            if self.args.ponder:
                self.start_ponder(board, mv)
            return r

        soft = max(0.03, seconds - (time.time() - t))
        clock, lag = CLOCK["clock"], CLOCK["lag"]
        hard = None
        if clock is not None:
            hard = min(self.args.hard_mult * soft, self.args.hard_frac * clock, clock - 3 * lag - 1.0)
            hard = hard if hard > soft else None
        prev_q = self.last[1] if self.last is not None and board.ply() == self.last[0] + 2 else None
        with self.lock:
            # từ nước 8: không dừng sớm trước min_frac x hạn mềm (kể cả khi ponder đoán trúng) => cây sâu hơn, dùng hết giờ
            min_t = self.args.min_frac * soft if board.ply() >= 14 else 0.0
            r = self.s.search(board, movetime=soft, hard=hard, prev_q=prev_q, min_time=min_t)
        if r.source == "search":
            lb.log(f"    search: {r.stats.timing()} | {r.stats.seconds:.1f}s (mềm {soft:.1f}"
                   + (f", cứng {hard:.1f}" if hard else "") + ")"
                   + (f" | ponder trước đó {self.ponder_nodes} nodes" if pondered else ""))
        self.last = (board.ply(), r.root_q)  # điểm thô (có contempt), cùng thang với root_status
        # điểm có contempt thấp hơn thật ~contempt ở thế hòa: trả lại để bot v4.1 không nhận hòa khi đang nhỉnh hơn
        if r.source == "search" and self.s.contempt:
            r.root_q = min(1.0, r.root_q + self.s.contempt)
        if self.args.ponder and r.source != "tablebase":
            self.start_ponder(board, r.move)
        return r


if __name__ == "__main__":
    # Thêm tham số riêng của v5 vào parser của v4.1, rồi thay Engine, think_time (ghi đồng hồ) và finish (dừng ponder).
    _orig = lb.argparse.ArgumentParser.parse_args

    def _parse(self, *a, **k):
        self.add_argument("--q-init", type=float, default=0.5, help="Trọng số q_wdl cho nước chưa thăm (0 = FPU kiểu cũ)")
        self.add_argument("--memory", type=float, default=0.0,
                          help="Trí nhớ ảo tưởng: sửa điểm lá theo sai số search đã thấy ở cùng cấu trúc tốt + chất quân (0 = tắt, thử 0.4)")
        self.add_argument("--light", type=float, default=2.0,
                          help="Đèn soi góc chết: soi thêm nước cưỡng bức mà policy bỏ qua (0 = tắt)")
        self.add_argument("--reflex", type=float, default=5.0,
                          help="Phản xạ: search sửa prior của policy ngay trong ván (0 = tắt; CHƯA có Elo với v5)")
        self.add_argument("--forget", type=float, default=8.0,
                          help="Quên nước dở: bớt trọng số lượt thăm đã phí vào nước dở (0 = tắt; CHƯA có Elo với v5)")
        self.add_argument("--anchor", type=float, default=1.0,
                          help="Neo: điểm model tại nút nặng bằng mấy lá (1 = như cũ, thử 3; cần forget > 0; CHƯA có Elo với v5)")
        self.add_argument("--root-c", type=float, default=1.0,
                          help="Dồn gốc: nhân c_puct riêng ở gốc (1 = như cũ, thử 0.6; CHƯA có Elo với v5)")
        for name, text in (("fog", "Sương mù: lá mà value head mơ hồ thì tính nhẹ hơn, thử 1 (cần forget > 0)"),
                           ("sweep", "Tổng kiểm: nút >= sweep x số nước lượt thăm thì mọi nước được chấm ít nhất một lần"),
                           ("live", "1 = điểm nước chưa thăm tính theo điểm search hiện tại của nút (như lc0)"),
                           ("optim", "Optimistic policy: 1 = dùng hẳn, cần model train từ 24/12/2026"),
                           ("tilt", "Nghiêng: tăng prior của nước mà q_wdl của model chấm cao, thử 4"),
                           ("duel", "Đấu tay đôi: hai nước đầu ở gốc chênh nhau dưới mức này thì đọc đều rồi chọn theo điểm, thử 0.03"),
                           ("sharp", "Rát: contempt kiểu lc0, cộng điểm cho thế rối thay vì trừ theo tỉ lệ hòa, thử 0.1"),
                           ("crowd", "Giữ quân: ghét hòa thêm chừng này cho mỗi cặp quân đã đổi, nên bớt đổi quân ở thế cân, thử 0.02"),
                           ("grow", "c_puct tăng theo số lượt thăm; 1 = đường tăng của lc0")):
            self.add_argument(f"--{name}", type=float, default=0.0, help=text + " (0 = tắt; CHƯA có Elo với v5)")
        self.add_argument("--keep", type=float, default=1.0,
                          help="Trọng lượng của lượt thăm giữ lại từ nước trước, (0, 1]. 1 = như mới; 0.3 = dễ đổi ý khi nghĩ tiếp thấy khác")
        self.add_argument("--compile", action="store_true", help="torch.compile model (chậm lúc đầu, nhanh về sau)")
        self.add_argument("--cuda-graphs", action="store_true", help="torch.compile + CUDA graphs (nhanh nhất với batch nhỏ)")
        self.add_argument("--no-ponder", dest="ponder", action="store_false", help="Không nghĩ trong giờ của đối thủ")
        self.add_argument("--hard-mult", type=float, default=2.5, help="Hạn cứng = hệ số x hạn mềm (khi search chưa ổn định)")
        self.add_argument("--min-frac", type=float, default=0.7, help="Từ nước 8, không dừng sớm trước phần này của hạn mềm")
        self.add_argument("--contempt", type=float, default=0.1,
                          help="Hòa kém hơn bao nhiêu với bot (0.1: hòa = 0.4 thay vì 0.5; là mức SÀN với mọi đối thủ. 0.2+ làm bot thí quân ẩu) => tránh đổi quân hòa nhạt")
        self.add_argument("--no-contempt-auto", dest="contempt_auto", action="store_false",
                          help="Không chỉnh contempt theo rating (mặc định: + chênh rating / 2000 khi đối thủ yếu hơn, trong [--contempt, --contempt-max])")
        self.add_argument("--contempt-max", type=float, default=0.15)
        self.add_argument("--hard-frac", type=float, default=0.2, help="Hạn cứng không quá phần này của đồng hồ còn lại")
        self.add_argument("--book", default=None, help="Sổ khai cuộc Polyglot (.bin) để đánh khai cuộc phức tạp và tiết kiệm giờ")
        self.add_argument("--book-depth", type=int, default=16, help="Chỉ tra sổ khi ply < book_depth (mặc định 16 = 8 nước mỗi bên)")
        self.add_argument("--book-top", type=int, default=3, help="Chọn ngẫu nhiên theo trọng số trong top-K nước mạnh nhất của sổ (1 = luôn chọn nước #1)")
        self.add_argument("--no-accept", action="store_true", help="Từ chối mọi lời thách từ người/bot khác (kết hợp với --no-challenge để chỉ đánh khi bạn tự thách)")
        self.add_argument("--humans-only", action="store_true", help="Chỉ nhận lời thách từ người thật (từ chối mọi BOT)")
        self.add_argument("--only-from", default="", help="Chỉ nhận lời thách từ danh sách username cách nhau dấu phẩy (vd: locne123)")
        return _orig(self, *a, **k)

    _finish = lb.Bot.finish

    def _finish_and_stop_ponder(self, *a, **k):
        if isinstance(self.engine, EngineV5):
            self.engine.stop_ponder()
        return _finish(self, *a, **k)

    # Lấy rating hai bên từ sự kiện gameFull (luồng ván) => contempt theo đối thủ
    _stream = lb.Lichess.stream

    def _stream_with_ratings(self, path, *a, **k):
        for ev in _stream(self, path, *a, **k):
            if ev and ev.get("type") == "gameFull" and isinstance(ENGINE[0], EngineV5) and BOT_ID[0]:
                white = ev.get("white", {}).get("id") == BOT_ID[0]
                me, o = ev.get("white" if white else "black", {}), ev.get("black" if white else "white", {})
                ENGINE[0].set_opponent(me.get("rating"), o.get("rating"))
            yield ev

    _play = lb.Bot.play

    def _play_track(self, *a, **k):
        ENGINE[0], BOT_ID[0] = self.engine, self.me
        return _play(self, *a, **k)

    _on_challenge = lb.Bot.on_challenge

    def _on_challenge_filtered(self, ch: dict):
        who = ch.get("challenger") or {}
        if who.get("id") != self.me:
            if getattr(self.args, "no_accept", False):
                lb.log(f"Từ chối lời thách từ {who.get('name')} ({who.get('rating')}) [--no-accept]")
                self.api.call("POST", f"/api/challenge/{ch['id']}/decline", {"reason": "later"})
                return
            allow = {u.strip().lower() for u in getattr(self.args, "only_from", "").split(",") if u.strip()}
            if allow and (who.get("id", "").lower() not in allow and who.get("name", "").lower() not in allow):
                lb.log(f"Từ chối lời thách từ {who.get('name')} ({who.get('rating')}) [--only-from]")
                self.api.call("POST", f"/api/challenge/{ch['id']}/decline", {"reason": "generic"})
                return
            if getattr(self.args, "humans_only", False) and who.get("title") == "BOT":
                lb.log(f"Từ chối lời thách từ BOT {who.get('name')} ({who.get('rating')}) [--humans-only]")
                self.api.call("POST", f"/api/challenge/{ch['id']}/decline", {"reason": "later"})
                return
        return _on_challenge(self, ch)

    lb.Lichess.stream = _stream_with_ratings
    lb.Bot.play = _play_track
    lb.Bot.on_challenge = _on_challenge_filtered
    lb.argparse.ArgumentParser.parse_args = _parse
    lb.think_time = _think_time
    lb.Bot.finish = _finish_and_stop_ponder
    lb.Engine = EngineV5
    lb.main()
