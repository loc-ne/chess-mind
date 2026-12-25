W=~/v5work; P=$W/venv/bin/python; cd $W/hs3; $P -u thay.py gan BT4 > thay_gan.log 2>&1; grep -q "ghi xong" thay_gan.log || { tail -5 thay_gan.log; echo Error; exit; }
cd ~/thu_nhan/chess_world_model_v5; grep -q "p_min_am=0.0, tau_pi_am=1.0" train_v5.py || { echo Error; exit; }
t1(){ $P -u train_v5.py --t80 $W/data_$1 --val-npy $W/val.npy --val-rows 20000 --limit 1600000 --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_$1 --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_$1.log 2>&1; }
t1 thay & sleep 8; t1 tron & wait
cd $W/hs3; $P -u kho.py cham b3 nhan thay tron 2>&1 | grep -v Warn | grep -v "KHO tru"
echo XONG
