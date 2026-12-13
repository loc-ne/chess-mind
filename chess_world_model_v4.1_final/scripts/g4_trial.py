"""Bảng so các bản loss của lượt thi nhanh: python scripts/g4_trial.py DIR (DIR/<bản>/train_log.jsonl)"""
import glob
import json
import os
import sys

rows = {}
for p in sorted(glob.glob(f"{sys.argv[1]}/*/train_log.jsonl")):
    with open(p, encoding="utf-8") as f:
        for r in map(json.loads, f):
            rows.setdefault(r["set"], {}).setdefault(os.path.basename(os.path.dirname(p)), []).append(r)
if not rows:
    raise SystemExit("LỖI: không bản nào chạy xong")
for tag, by in rows.items():
    g3 = next(iter(by.values()))[0]
    print(f"\n=== {tag}, {g3['n']} thế | regret càng thấp càng tốt ===\n  {'bản':<8}{'SO NƯỚC':>9}{'so với G3':>18}{'xếp đúng':>10}{'policy':>9}{'sai số value':>14}")
    for k, r in [("G3", g3)] + [(k, v[-1]) for k, v in by.items() if len(v) > 1]:
        d = "" if k == "G3" else f"{r['diff'] / g3['regret_v']:+.1%} ±{r['ci'] / g3['regret_v']:.1%}"
        print(f"  {k:<8}{r['regret_v']:>9.4f}{d:>18}{r['pair']:>10.2%}{r['regret_p']:>9.4f}{r['mae']:>14.4f}")
