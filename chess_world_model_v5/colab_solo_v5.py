# Colab cell: SOLO full combo search mới (A) vs search gốc (B), cùng model v5_main, cùng số nodes, mỗi khai cuộc 2 ván đổi màu.
#   %run -i /content/chess-mind/chess_world_model_v5/colab_solo_v5.py
# Đổi được trước khi %run:  MINUTES, NODES, GAMES = 120, 400, 60
#   GOC = "combo_cu" : so với light 2 + forget + reflex ở c_puct 0.5 (bộ đang mặc định)
#   GOC = "c05"      : so với gốc nhưng c_puct 0.5 => thấy riêng phần công thức, không tính phần c_puct
#   GOC = "combo_moi", THEM = ["fog=0.5"] : thêm "sương mù" vào combo mới, đấu với chính combo mới
# Cần trước: GPU, nối Drive, clone repo vào /content/chess-mind, dừng bot (cùng GPU).
import os

MINUTES, NODES, GAMES = globals().get("MINUTES", 120), globals().get("NODES", 400), globals().get("GAMES", 60)
GOC = globals().get("GOC", "goc")
THEM = globals().get("THEM", [])  # tham số cộng thêm cho bên A
AB = ["c_puct=0.5", "light=3.5", "forget=8", "reflex=5", "anchor=3", "root_c=0.6", "memory=0"]
COMBO = list(AB)
AB = AB + list(THEM)
OFF = ["light=0", "forget=0", "reflex=0", "anchor=1", "root_c=1", "memory=0"]
BASE_B = {"goc": ["c_puct=1.75", *OFF], "c05": ["c_puct=0.5", *OFF],
          "combo_cu": ["c_puct=0.5", "light=2", "forget=8", "reflex=5", "anchor=1", "root_c=1", "memory=0"],
          "combo_moi": COMBO}[GOC]
TACTICS = []
print(f"A (combo mới): {AB}\nB ({GOC}): {BASE_B}\n{NODES} nodes/nước, {GAMES} ván/trận, tối đa {MINUTES} phút", flush=True)
_f = "/content/chess-mind/chess_world_model_v5/colab_tune_v5.py"
exec(compile(open(_f, encoding="utf-8").read(), _f, "exec"))
