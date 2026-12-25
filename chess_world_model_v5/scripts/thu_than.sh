#!/bin/bash
# Thử thân mới, có đối chứng, cùng data / cùng LR / cùng số thế, đều học tiếp từ v5_b3. Chạy: bash scripts/thu_than.sh "goc cahai" 4000000
# nhánh: goc | mat (mắt mở từng tầng) | ydinh (đồ thị ý định) | cahai
set -u
cd "$(dirname "$0")/.."
W=${WORK:-$HOME/v5work}; N=${2:-4000000}
for t in ${1:-goc cahai}; do
  F=""
  case $t in mat|cahai) F="$F --flag use_bias_refresh=1";; esac
  case $t in ydinh|cahai) F="$F --flag use_intent=1";; esac
  "$W/venv/bin/python" -u train_v5.py --t80 "$W/data" --val-npy "$W/val.npy" --val-rows 100000 --limit "$N" --in-ram-gb 20 --preset pro_v2 --batch-size 2048 \
    --lr-muon 0.001 --lr-adam 0.0001 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name "than_$t" --ab-dir "$W/runs_than" \
    --init-from "$W/runs/v5_b3/ckpt_latest.pt" --flag use_moves_left=1 --flag use_soft_policy=1 $F --compile --val-every 1000 --save-every 100000 2>&1 | tee "$W/than_$t.log"
done
grep -H "VAL final" "$W"/than_*.log
