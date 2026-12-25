"""So dòng VAL của lượt đang train với lượt trước, ở đoạn LR cao, rồi khuyên chạy tiếp hay dừng. Chỉ đọc log, không đụng GPU.

  python3 so_val.py                                       # trên máy AMD: v5_b4 so với v5_b3
  python3 so_val.py --moi <nen.log> --cu <nen.log>        # chỗ khác (vd log chép từ Drive)

Mốc = trung bình VAL của lượt cũ ở 100.000-115.000 bước, ngay trước đoạn giảm LR. Lượt mới lấy trung bình 2 lần chấm cuối, từ bước 15.000.
Nhiễu một lần chấm của b3: ce_policy ~0.0009, top1 ~0.10 điểm; cả 100.000 bước giữa lượt chỉ giảm ~0.0087 ce_policy.
"""
import argparse
import os
import re

R = os.path.expanduser("~/v5work/runs")
ap = argparse.ArgumentParser()
ap.add_argument("--moi", default=f"{R}/v5_b4/nen.log")
ap.add_argument("--cu", default=f"{R}/v5_b3/nen.log")
a = ap.parse_args()


def doc(p):
    s = open(p, encoding="utf-8", errors="replace").read()
    v = {int(n): (float(x), float(y), 100 * float(z)) for n, x, y, z in re.findall(r"VAL(?: final)? @ (\d+): ce_policy ([\d.]+) \| ce_wdl ([\d.]+) \| top1 ([\d.]+)", s)}
    return s, sorted(v.items())


def tb(v):
    return tuple(sum(x[k] for _, x in v) / len(v) for k in range(3))


sm, moi = doc(a.moi)
_, cu = doc(a.cu)
moc = tb([x for x in cu if 100_000 <= x[0] <= 115_000])
print("%-28s ce_policy %.4f | ce_wdl %.4f | top1 %.2f" % ("Mốc (lượt cũ, 100-115k)", *moc))
for n, x in moi[-6:]:
    print("%-28s ce_policy %.4f | ce_wdl %.4f | top1 %.2f" % (f"Lượt mới @ {n:,}", *x))
loi = [d for d in sm.splitlines() if "!!!" in d or re.search(r"\bnan\b", d)]
if loi:
    print("CÓ LỖI trong log:", *loi[-3:], sep="\n  ")
if "VAL final" in sm:
    f, g = moi[-1][1], cu[-1][1]
    print("XONG. Lượt mới trừ lượt cũ: ce_policy %+.4f | ce_wdl %+.4f | top1 %+.2f. Đấu Elo rồi mới kết luận." % tuple(p - q for p, q in zip(f, g)))
else:
    on = [x for x in moi if 15_000 <= x[0] <= 117_000]
    if len(on) < 2:
        print("CHƯA ĐỦ: cần lần chấm ở bước 15.000 và 20.000.")
    elif moi[-1][0] > 117_000:
        print("Đang ở đoạn giảm LR, đừng dừng nữa: đợi VAL final.")
    else:
        n, d = on[-1][0], tb(on[-2:])[0] - moc[0]
        print("Trung bình 2 lần cuối hơn / kém mốc: ce_policy %+.4f (âm = tốt hơn)" % d)
        if n < 60_000:
            print("=> CHẠY TIẾP" if d <= 0.0004 else "=> CHƯA RÕ, xem lại sau 10.000 bước" if d <= 0.0044 else "=> NÊN DỪNG: bị lắc mất phần đã học")
        else:
            print("=> CHẠY TIẾP tới xong" if d <= -0.0013 else "=> NÊN DỪNG: 60.000 bước mà chưa hơn mốc")
