import json, re
from collections import Counter

INPUT_PATH = "/home/locnq/Documents/game nộp/chess-mind/output/llm_stage2_teacher_verified.jsonl"
CLEAN_PATH = "/home/locnq/Documents/game nộp/chess-mind/output/llm_stage2_clean_v2.jsonl"
QUARANTINE_PATH = "/home/locnq/Documents/game nộp/chess-mind/output/llm_stage2_quarantine_v2.jsonl"

# 1. Regex gỡ câu chào rập khuôn trọn vẹn (không cắt cụt giữa cụm từ)
GREETING_PATTERNS = [
    re.compile(
        r"^(?:Chào bạn[!.,\s]*)?"
        r"(?:tôi là ChessMind\.?\s*)?"
        r"(?:(?:với tư cách(?: là)?|dưới góc nhìn(?: của)?|dưới góc độ(?: của)?|với góc nhìn(?: từ| của)?|dưới lăng kính(?: của)?)\s*(?:một\s*)?[Hh]uấn luyện viên(?:\s*(?:của bạn|cờ vua))?[,\s]*)?"
        r"(?:tôi xin\s*(?:phân tích|đánh giá|đưa ra đánh giá|trả lời)[^:\n]{0,140}|[Dd]ưới đây là phân tích[^:\n]{0,100}|[Đđ]ây là (?:phân tích|góc nhìn)[^:\n]{0,120})"
        r"(?:\s*như sau)?[:\.]\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^Chào bạn[!.,\s]*"
        r"(?:(?:với tư cách(?: là)?|dưới góc nhìn(?: của)?|dưới góc độ(?: của)?|với góc nhìn(?: từ| của)?|dưới lăng kính(?: của)?)\s*(?:một\s*)?[Hh]uấn luyện viên(?:\s*(?:của bạn|cờ vua))?[,\s]*)?"
        r"(?:tôi xin\s*(?:khẳng định(?:\s*ngay)?(?:\s*rằng)?|trả lời(?:\s*(?:trực trọng tâm|trực tiếp|ngắn gọn|ngay|ngay lập tức))?(?:\s*câu hỏi(?:\s*(?:của bạn|về thế cờ hiện tại|này))?)?(?:\s*ngay lập tức)?|đưa ra đánh giá thẳng thắn)?[:,\s]*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:Dưới góc độ|Với góc nhìn|Dưới góc nhìn|Với tư cách)\s*(?:là\s*|của\s*|một\s*)?[Hh]uấn luyện viên(?:\s*(?:của bạn|cờ vua))?[,\s]*(?:tôi xin\s*(?:khẳng định(?:\s*ngay)?(?:\s*rằng)?)?[:,\s]*)?|Tôi là ChessMind\.?\s*)",
        re.IGNORECASE,
    ),
]

LEFTOVER_HEAD_RE = re.compile(
    r"^(?:Ngay lập tức[:\s]+|Hai (?:nước đi|phương án)[^\.:\n]{0,90}[\.:]\s*|Đưa ra đánh giá[^\.:\n]{0,90}[\.:]\s*)",
    re.IGNORECASE,
)

# 2. Thay thế raw JSON keys & sửa typo (KHÔNG dùng \s{2,} để giữ nguyên \n\n!)
TEXT_REPLACEMENTS = [
    (re.compile(r"chiếu hết\s*\(\s*`?mate_in`?\s*\)", re.IGNORECASE), "chiếu hết"),
    (re.compile(r"`?refutation_gap_cp`?", re.IGNORECASE), "chênh lệch điểm phản bác"),
    (re.compile(r"`?material_delta_pawns`?(?:\s*:\s*-?\d+)?`?", re.IGNORECASE), "chênh lệch vật chất"),
    (re.compile(r"`?mate_in`?", re.IGNORECASE), "chiếu hết"),
    (re.compile(r"\bTrang thái\b"), "Trạng thái"),
    (re.compile(r"\bkhốnốn\b"), "khốn đốn"),
    (re.compile(r"\bnướcốt\b"), "nước tốt"),
    (re.compile(r"\bvớian\b"), "với an"),
    (re.compile(r"\bcácθ\b"), "các"),
    (re.compile(r"\bcácân quân\b"), "các quân"),
    (re.compile(r"\bnghêng nhẹ\b"), "nghiêng nhẹ"),
    (re.compile(r"\bchiến tàn\b"), "chiến thuật"),
    (re.compile(r"\btốt điểm\b"), "điểm"),
    (re.compile(r"\btức thủ\b"), "tức thì"),
    (re.compile(r"\bcân bằng mảnh liệt\b"), "cân bằng chặt chẽ"),
    (re.compile(r"\bTrương lực\b"), "Áp lực"),
    (re.compile(r"\bTheo,\s*biến thể\b"), "Theo biến thể"),
    (re.compile(r"\btrả lời trực trọng tâm\b"), "trả lời trực tiếp"),
    (re.compile(r"\(\s*tương ứng với san:\s*[A-Za-z0-9+=#-]+\s*trong phân tích giả định\s*\)"), ""),
    (re.compile(r"[ \t]{2,}"), " "),
    (re.compile(r"[ \t]+\n"), "\n"),
    (re.compile(r"\n{3,}"), "\n\n"),
]

# 3. Dấu hiệu nhầm phe nghiêm trọng khi side_to_move == "White"
SIDE_CONFUSION_PATTERNS = [
    re.compile(r"lượt đi thuộc về Đen", re.IGNORECASE),
    re.compile(r"giả định bên Đen đang tìm nước đi", re.IGNORECASE),
    re.compile(r"giúp Đen duy trì và gia tăng sức ép", re.IGNORECASE),
    re.compile(r"cho phép Đen duy trì áp lực tương tự", re.IGNORECASE),
    re.compile(r"Trắng sẽ đáp trả bằng", re.IGNORECASE),
    re.compile(r"giữ được ưu thế áp đảo cho Đen", re.IGNORECASE),
]


def strip_robotic_greeting(text: str) -> str:
    s = text.strip()
    orig = s
    for pat in GREETING_PATTERNS:
        m = pat.match(s)
        if m and m.end() > 0:
            candidate = s[m.end():].lstrip(" ,:.-")
            if len(candidate) >= 40:
                s = candidate
                break
    m2 = LEFTOVER_HEAD_RE.match(s)
    if m2 and len(s[m2.end():].strip()) >= 40:
        s = s[m2.end():].lstrip(" ,:.-")

    if s and s != orig:
        for i, ch in enumerate(s):
            if ch.isalpha():
                s = s[:i] + ch.upper() + s[i + 1:]
                break
            elif ch not in ("*", "`", "\"", "'", "("):
                break
    return s


def collect_eval_cps(messages):
    cps = set()
    for m in messages:
        if m.get("role") == "tool" and isinstance(m.get("content"), dict):
            c = m["content"]
            for k in ("best", "hypothetical", "planned"):
                if isinstance(c.get(k), dict) and isinstance(c[k].get("eval_cp"), (int, float)):
                    cps.add(int(c[k]["eval_cp"]))
            for tm in c.get("top_moves", []):
                if isinstance(tm, dict) and isinstance(tm.get("eval_cp"), (int, float)):
                    cps.add(int(tm["eval_cp"]))
    return cps


def fix_cp_scale_errors(text: str, eval_cps: set) -> tuple[str, int]:
    fixes = 0
    abs_set = {abs(x) for x in eval_cps}
    for cp in eval_cps:
        a = abs(cp)
        if 1 <= a <= 9 and (a * 10 not in abs_set):
            pat_cp = re.compile(rf"([+-]?)0\.{a}(`?\s*centipawn\b)", re.IGNORECASE)
            text, n1 = pat_cp.subn(rf"\g<1>{a}\2", text)
            fixes += n1

            pat_pawn = re.compile(rf"([+-])0\.{a}(?=`?(?:\s*(?:tốt|điểm|cho\b|\)|,)|$))")
            text, n2 = pat_pawn.subn(rf"\g<1>0.0{a}", text)
            fixes += n2
    return text, fixes


def fix_multi_turn_leakage(row: dict) -> tuple[dict, bool]:
    msgs = row.get("messages", [])
    if row.get("category") != "multi_turn" or len(msgs) != 8:
        return row, False
    if (
        msgs[1].get("role") == "assistant"
        and msgs[2].get("role") == "tool"
        and msgs[5].get("role") == "assistant"
        and msgs[6].get("role") == "tool"
    ):
        tc1 = msgs[1].get("tool_calls", [])
        tc2 = msgs[5].get("tool_calls", [])
        if tc1 and tc2 and tc1[0].get("name") == "analyze_position" and tc2[0].get("name") == "analyze_counterfactual":
            row = dict(row)
            row["messages"] = [msgs[0], msgs[5], msgs[6], msgs[3], msgs[4], msgs[7]]
            return row, True
    return row, False


def main():
    stats = Counter()
    clean_rows, quarantine_rows = [], []

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            stats["total"] += 1

            row, mt_fixed = fix_multi_turn_leakage(row)
            if mt_fixed:
                stats["multi_turn_fixed"] += 1

            eval_cps = collect_eval_cps(row.get("messages", []))
            side_to_move = "White"
            for m in row.get("messages", []):
                if m.get("role") == "tool" and isinstance(m.get("content"), dict):
                    side_to_move = m["content"].get("side_to_move", side_to_move)

            is_bad = False
            for m in row.get("messages", []):
                if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                    txt = m["content"]

                    if side_to_move == "White" and any(p.search(txt) for p in SIDE_CONFUSION_PATTERNS):
                        is_bad = True
                        stats["quarantine_side_confusion"] += 1
                        break

                    new_txt = strip_robotic_greeting(txt)
                    if new_txt != txt:
                        stats["greeting_stripped"] += 1
                        txt = new_txt

                    for pat, rep in TEXT_REPLACEMENTS:
                        txt, n = pat.subn(rep, txt)
                        if n > 0:
                            stats["json_or_typo_fixed"] += n

                    txt, cp_n = fix_cp_scale_errors(txt, eval_cps)
                    stats["cp_scale_fixed"] += cp_n

                    m["content"] = txt.strip()

            if is_bad:
                quarantine_rows.append(row)
            else:
                clean_rows.append(row)

    with open(CLEAN_PATH, "w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(QUARANTINE_PATH, "w", encoding="utf-8") as f:
        for r in quarantine_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=" * 60)
    print("STAGE 2 DATASET CLEANING REPORT (v2)")
    print("=" * 60)
    print(f"Total input samples          : {stats['total']:,}")
    print(f"Clean output samples         : {len(clean_rows):,} -> {CLEAN_PATH}")
    print(f"Quarantined (side confusion) : {len(quarantine_rows):,} -> {QUARANTINE_PATH}")
    print(f"Robotic greetings stripped   : {stats['greeting_stripped']:,}")
    print(f"Multi-turn leakage fixed     : {stats['multi_turn_fixed']:,}")
    print(f"Raw JSON keys / typos fixed  : {stats['json_or_typo_fixed']:,}")
    print(f"Centipawn 10x scale fixed    : {stats['cp_scale_fixed']:,}")


if __name__ == "__main__":
    main()
