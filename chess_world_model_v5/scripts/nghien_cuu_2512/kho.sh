cd ~/thu_than/chess_world_model_v5; P=~/v5work/venv/bin/python; W=~/v5work
$P -u $W/hs3/kho.py chon || exit 1
for t in deu kho; do
$P -u train_v5.py --t80 $W/data_$t --val-npy $W/val.npy --val-rows 20000 --limit 1600000 --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_$t --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_$t.log 2>&1
grep "VAL final" $W/hs3/kho_$t.log || { tail -5 $W/hs3/kho_$t.log; echo Error; }
done
$P -u $W/hs3/kho.py cham b3 deu kho
