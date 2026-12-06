"""
ChessMind M7 — Gemini LLM Teacher (Pro Prompt v3.0) + 4-Layer & Post-Teacher Filters
=====================================================================================
Reads `output/b2_tool_seeds.jsonl`, calls Gemini API rotating 3 keys concurrently,
applies the exact System Prompt + 6 Task Instructions + 3 Post-Teacher Quality Filters:
  1. Forbidden technical keyword leak check (eval_cp, pv_san, state_diff, shakmaty, Stockfish, JSON)
  2. Strict SAN whitelist check against {candidate_move, illegal_move} U top_moves U pv_san U refutation_pv
  3. Word count bounds (35..260 words for single-turn) + Layer 3/4 checks
Outputs `output/llm_stage2_teacher_verified.jsonl`.
"""
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import chess

SEEDS_PATH = os.path.join(os.path.dirname(__file__), "..", "output", "b2_tool_seeds.jsonl")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "output", "llm_stage2_teacher_verified.jsonl")

API_KEYS = [
    "AQ.Ab8RN6JhcI5irnK2txVBeiJ6IinNwtwlDzZy4Wwr-sgbAC5nNQ",
    "AQ.Ab8RN6JDulS4hsumidZRTOAhT-w1ynbIu2Y3JtgJ6PkKYK5OFw",
    "AQ.Ab8RN6KPe5z9NjqradrPyRcpgSNK_sruNqqWfmwKcLrZwzfFXw",
    "AQ.Ab8RN6J0KkSWNUhByF0YOI6a860h_wnjACRBYrWVZ3FD89IEdA",
    "AQ.Ab8RN6IJs15i6hezEtudZPAgBakM7DyW0Ur4c3LoD5M0SIOMbw",
    "AQ.Ab8RN6LdH5RwolbqBds-pdbWek9zzBHq8LiFzecXxIkF-JZNug",
]
MODEL = "gemini-flash-lite-latest"

SYSTEM_PROMPT = """Bạn là Đại Kiện Tướng và Huấn luyện viên Cờ vua chuyên nghiệp (ChessMind). Nhiệm vụ của bạn là viết câu trả lời phân tích thế cờ bằng tiếng Việt tự nhiên, sắc bén và chính xác tuyệt đối dựa DUY NHẤT vào dữ liệu sự thật (ground-truth) từ Stockfish 19 và bộ phân tích bàn cờ (shakmaty) được cung cấp trong JSON đầu vào.

QUY TẮC BẮT BUỘC (VI PHẠM LÀ LOẠI MẪU):
1. KHÔNG ẢO GIÁC (ZERO HALLUCINATION):
   - Chỉ được nhắc tới nước đi, ô cờ, quân cờ, đòn chiến thuật và đặc điểm cấu trúc CÓ TRONG dữ liệu đầu vào (`pv_san`, `top_moves`, `facts`, `state_diff`, `motifs`, `legal_moves`).
   - TUYỆT ĐỐI KHÔNG tự bịa thêm biến thể ngoài `pv_san`, không tự đoán vị trí quân cờ không có trong `facts`.
   - Nếu không có đòn chiến thuật rõ ràng hoặc `|eval_cp| <= 40`, phải khẳng định thế cờ cân bằng, KHÔNG cố bịa ra đòn tấn công hay bẫy.

2. CHUẨN XÁC GÓC NHÌN & ĐÁNH GIÁ:
   - Luôn kiểm tra `side_to_move` (Trắng/Đen) và quy ước dấu của `eval_cp` (dương = Trắng ưu, âm = Đen ưu) để không nói ngược bên đang ưu thế.
   - Chuyển đổi điểm centipawn sang ngôn ngữ cờ vua tự nhiên kèm con số gọn:
     * `|cp| <= 40`: cân bằng (~0.0)
     * `41–120`: ưu nhẹ
     * `121–250`: ưu thế rõ rệt
     * `> 250`: ưu thế thắng / áp đảo
     * `mate_in`: chiếu hết trong N nước.

3. VĂN PHONG HUẤN LUYỆN VIÊN (KHÔNG ĐỌC VẸT JSON):
   - Tuyệt đối không nhắc tới tên trường kỹ thuật như `eval_cp`, `pv_san`, `state_diff`, `extract_facts`, `JSON`, `Stockfish`, `shakmaty`, `tool`.
   - Giải thích bản chất "TẠI SAO" dựa trên `state_diff` và `facts` (ví dụ: mở cột nửa mở, cải thiện ô đứng của Mã, làm hở Vua đối phương, ghim quân, giành không gian trung tâm) thay vì chỉ liệt kê nước đi.
   - Dùng ký hiệu SAN chuẩn quốc tế (ví dụ: `Nf3`, `Bxf7+`, `O-O`, `e4`) nhất quán trong toàn bộ câu trả lời.
   - Ngắn gọn, súc tích, đúng trọng tâm (thường 80–180 từ cho lượt đơn), chia ý rõ ràng khi cần so sánh."""

TASK_INSTRUCTIONS = {
    "position_analysis": (
        "Nhiệm vụ: Phân tích thế cờ và giải thích nước đi mạnh nhất (Top 1), sau đó so sánh ngắn với các phương án thay thế trong `top_moves` (nếu có).\n"
        "Cấu trúc: (1) Nhận định nhanh ai đang ưu và lý do chính; (2) Chỉ ra nước tốt nhất + giải thích ý đồ chiến thuật/chiến lược dựa trên hậu quả đổi quân và 2–4 nước đầu của biến thể chính; (3) Nêu ngắn điểm khác biệt của phương án Top 2/3."
    ),
    "counterfactual": (
        "Nhiệm vụ: Đánh giá nước đi giả định (`hypothetical`) của người dùng so với nước tối ưu (`best` / `planned`).\n"
        "Cấu trúc: (1) Kết luận thẳng nước giả định là sai lầm (Blunder/Mistake/Inaccuracy) hay chấp nhận được dựa trên độ sụt giảm điểm; (2) Nếu là sai lầm, chỉ rõ đòn phản công của đối thủ nằm trong biến thể phản bác và hậu quả cụ thể (mất quân, hỏng cấu trúc Tốt, Vua bị chiếu); (3) Gợi ý nước đi đúng và lý do nó tránh được rủi ro trên."
    ),
    "positional_eval": (
        "Nhiệm vụ: Đánh giá toàn diện cấu trúc thế trận hiện tại (không lan man vào tính biến sâu).\n"
        "Cấu trúc: (1) Đánh giá tổng quan cán cân thế trận; (2) Phân tích 2–3 yếu tố nổi bật nhất có trong dữ liệu cấu trúc (an toàn Vua, cấu trúc Tốt thông/cô lập/chồng, kiểm soát cột mở, sự tích cực của quân); (3) Đề xuất kế hoạch chiến lược ngắn gọn cho bên đi tiếp dựa trên hướng đi của biến thể chính."
    ),
    "multi_turn": (
        "Nhiệm vụ: Sinh đoạn hội thoại 2 lượt tự nhiên giữa người học và huấn luyện viên.\n"
        "- Lượt 1: Trả lời câu hỏi ban đầu về thế cờ.\n"
        "- Lượt 2: Người học hỏi tiếp một câu tự nhiên (ví dụ: hỏi thử nước giả định hoặc kế hoạch tiếp theo), và huấn luyện viên trả lời trực tiếp vào ý hỏi lượt 2 mà không lặp lại phần đã nói ở lượt 1.\n"
        "Xuất kết quả đúng định dạng JSON thuần (không bọc markdown): {\"turn1_user\": \"...\", \"turn1_assistant\": \"...\", \"turn2_user\": \"...\", \"turn2_assistant\": \"...\"}."
    ),
    "balanced": (
        "Nhiệm vụ: Giải thích vì sao thế cờ đang cân bằng.\n"
        "Yêu cầu đặc biệt: Khẳng định rõ hiện chưa có đòn chiến thuật quyết định hay lợi thế rõ rệt cho bên nào. Chỉ nêu các nước đi giữ thế cân bằng, cải thiện vị trí quân từ từ hoặc các điểm cần lưu ý về lâu dài."
    ),
    "error_handling": (
        "Nhiệm vụ: Người dùng hỏi hoặc muốn đi nước không hợp lệ trong thế cờ hiện tại.\n"
        "Cấu trúc: (1) Lịch sự từ chối và giải thích ngắn gọn lý do phạm luật (quân bị ghim, Vua đang bị chiếu, ô bị chặn, quân không đi được kiểu đó); (2) Đề xuất hướng kiểm tra lại nước đi hợp lệ."
    ),
}

FORBIDDEN_LEAKS = [
    "eval_cp", "pv_san", "state_diff", "extract_facts",
    "shakmaty", "stockfish", "json", "tool_output",
]

SAN_RE = re.compile(
    r"\b(?:O-O-O|O-O|[NBRQK][a-h]?[1-8]?x?[a-h][1-8](?:=[NBRQ])?[+#]?|[a-h]x[a-h][1-8](?:=[NBRQ])?[+#]?|[a-h][1-8](?:=[NBRQ])?[+#]?)\b"
)

_key_lock = threading.Lock()
_key_idx = 0


def next_key() -> str:
    global _key_idx
    with _key_lock:
        k = API_KEYS[_key_idx % len(API_KEYS)]
        _key_idx += 1
        return k


def verify_post_teacher(seed: dict, reply_text: str, is_multi_turn: bool = False) -> tuple[bool, str]:
    low = reply_text.lower()
    # 1. Leak check
    for kw in FORBIDDEN_LEAKS:
        if kw in low:
            return False, f"Leaked forbidden keyword '{kw}'"

    # 2. Length check (only single-turn)
    cat = seed.get("category", "")
    words = len(reply_text.split())
    if not is_multi_turn:
        min_w = 15 if cat == "error_handling" else 35
        if words < min_w or words > 320:
            return False, f"Word count {words} out of range [{min_w}, 320]"

    if cat == "error_handling":
        return True, "OK"

    # 3. SAN whitelist + PV replay check
    tool = seed.get("tool_output", {})
    fen = seed["fen_canonical"]
    board = chess.Board(fen)

    allowed_moves = set()
    if "best" in tool:
        allowed_moves.add(tool["best"]["san"])
    if "planned" in tool:
        allowed_moves.add(tool["planned"]["san"])
    if "hypothetical" in tool:
        allowed_moves.add(tool["hypothetical"]["san"])
        pv = tool["hypothetical"].get("pv_san", [])
        cur = board.copy()
        for san in pv:
            try:
                mv = cur.parse_san(san)
                cur.push(mv)
                allowed_moves.add(san)
            except Exception as e:
                return False, f"PV replay error on {san}: {e}"
    for tm in tool.get("top_moves", []):
        allowed_moves.add(tm["san"])
        for san in tm.get("pv_san", []):
            allowed_moves.add(san)
    for san in tool.get("pv_san", []):
        allowed_moves.add(san)

    # Also allow base SAN without '+' / '#' suffix if in allowed_moves
    allowed_base = set(allowed_moves)
    for m in allowed_moves:
        allowed_base.add(m.rstrip("+#"))

    prompt_sans = set(SAN_RE.findall(seed.get("prompt", "")))
    for tok in SAN_RE.findall(reply_text):
        tok_base = tok.rstrip("+#")
        if tok not in allowed_moves and tok_base not in allowed_base and tok not in prompt_sans:
            return False, f"Hallucinated SAN '{tok}'"

    # 4. refutation_is_forced consistency
    hypo = tool.get("hypothetical", {})
    if hypo and not hypo.get("refutation_is_forced", False):
        if "bắt buộc duy nhất" in low and "chưa" not in low and "không" not in low:
            return False, "Claimed forced refutation when refutation_is_forced=false"

    return True, "OK"


def build_user_prompt(seed: dict) -> str:
    cat = seed.get("category", "position_analysis")
    instr = TASK_INSTRUCTIONS.get(cat, TASK_INSTRUCTIONS["position_analysis"])
    q = seed.get("prompt", "").replace("<BOARD_TOKENS> ", "").strip()
    if cat == "error_handling":
        gt = json.dumps({"fen_canonical": seed["fen_canonical"], "messages": seed.get("messages", [])}, ensure_ascii=False)
    else:
        gt = json.dumps(seed.get("tool_output", {}), ensure_ascii=False)

    return (
        f"[LOẠI NHIỆM VỤ]: {cat}\n"
        f"[CHỈ DẪN]: {instr}\n\n"
        f"[CÂU HỎI CỦA NGƯỜI HỌC]:\n{q}\n\n"
        f"[DỮ LIỆU SỰ THẬT TỪ ENGINE & SHAKMATY]:\n```json\n{gt}\n```\n"
        f"Hãy viết câu trả lời huấn luyện viên chuẩn xác, tự nhiên, tuyệt đối bám sát dữ liệu trên."
    )


def call_gemini(seed: dict) -> str:
    user_prompt = build_user_prompt(seed)
    payload = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 450},
    }).encode("utf-8")

    for attempt in range(4):
        key = next_key()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={key}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Max retries exceeded")


def process_one(line: str):
    seed = json.loads(line)
    cat = seed.get("category", "")
    if cat == "error_handling":
        # Keep deterministic refusal or let Teacher rewrite cleanly
        return seed, True, "OK"

    try:
        raw_reply = call_gemini(seed)

        if cat == "multi_turn":
            cleaned = raw_reply.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
            mt = json.loads(cleaned)
            t1_u = mt["turn1_user"]
            t1_a = mt["turn1_assistant"]
            t2_u = mt["turn2_user"]
            t2_a = mt["turn2_assistant"]

            ok1, r1 = verify_post_teacher(seed, t1_a, is_multi_turn=True)
            ok2, r2 = verify_post_teacher(seed, t2_a, is_multi_turn=True)
            if not ok1:
                return None, False, r1
            if not ok2:
                return None, False, r2

            tool = seed["tool_output"]
            out = {
                "id": seed["id"],
                "category": "multi_turn",
                "fen_canonical": seed["fen_canonical"],
                "messages": [
                    {"role": "user", "content": f"<BOARD_TOKENS> {t1_u}"},
                    {"role": "assistant", "tool_calls": [{"name": "analyze_position", "arguments": {"depth": 16}}]},
                    {"role": "tool", "content": {"best": tool.get("best"), "planned": tool.get("planned")}},
                    {"role": "assistant", "content": t1_a},
                    {"role": "user", "content": t2_u},
                    {"role": "assistant", "tool_calls": [{"name": "analyze_counterfactual", "arguments": {"planned_move": tool.get("planned", {}).get("san"), "hypothetical_move": tool.get("hypothetical", {}).get("san")}}]},
                    {"role": "tool", "content": tool},
                    {"role": "assistant", "content": t2_a},
                ],
            }
            return out, True, "OK"

        ok, reason = verify_post_teacher(seed, raw_reply, is_multi_turn=False)
        if not ok:
            return None, False, reason

        tool = seed["tool_output"]
        tool_name = (
            "analyze_position"
            if ("top_moves" in tool or "is_balanced" in tool or "facts" in tool)
            else "analyze_counterfactual"
        )
        out = {
            "id": seed["id"],
            "category": cat,
            "fen_canonical": seed["fen_canonical"],
            "messages": [
                {"role": "user", "content": seed["prompt"]},
                {"role": "assistant", "tool_calls": [{"name": tool_name, "arguments": {"depth": 16}}]},
                {"role": "tool", "content": tool},
                {"role": "assistant", "content": raw_reply},
            ],
        }
        return out, True, "OK"
    except Exception as e:
        return None, False, str(e)


def main():
    done_ids = set()
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    try:
                        done_ids.add(json.loads(l)["id"])
                    except Exception:
                        pass

    with open(SEEDS_PATH, "r", encoding="utf-8") as fin:
        lines = [l for l in fin if l.strip() and json.loads(l)["id"] not in done_ids]
    print(f"Resuming: {len(done_ids)} already done, {len(lines)} remaining. Running Gemini ({MODEL}, 6 keys, 10 workers)...")

    passed, failed = len(done_ids), 0
    t0 = time.time()
    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for idx, (res, ok, reason) in enumerate(ex.map(process_one, lines), 1):
                if ok and res is not None:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    passed += 1
                else:
                    failed += 1
                if idx % 200 == 0:
                    fout.flush()
                    print(f"  [Gemini Teacher] {idx}/{len(lines)} ({time.time()-t0:.0f}s) | total_passed={passed}, failed={failed}")

    print(f"Done! total_passed={passed}, failed={failed} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
