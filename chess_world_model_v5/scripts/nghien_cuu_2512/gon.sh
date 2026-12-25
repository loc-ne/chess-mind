W=~/v5work; P=$W/venv/bin/python
r(){ [ -d ~/thu_$1 ] || cp -r ~/thu_nhan ~/thu_$1; cd ~/thu_$1/chess_world_model_v5; sed -i "s/V5LossSuite(p_min_am=0.0, tau_pi_am=1.0)/V5LossSuite(p_min_am=0.0, tau_pi_am=1.0, $2)/" train_v5.py; grep -c "tau_pi_am=1.0, w_" train_v5.py
$P -u train_v5.py --t80 $W/data_deu --val-npy $W/val.npy --val-rows 20000 --limit 1600000 --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_$1 --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_$1.log 2>&1; }
r gon "w_soft=0.0, w_q_nxt=0.0, w_e=0.0, w_z=0.0, w_f=0.0, w_mlh=0.0, w_c_max=0.0, w_al=0.0, w_aj=0.0" & sleep 6
r pol "w_soft=0.0, w_q_nxt=0.0, w_e=0.0, w_z=0.0, w_f=0.0, w_mlh=0.0, w_c_max=0.0, w_al=0.0, w_aj=0.0, w_val=0.25" & wait
cd $W/hs3; $P -u kho.py cham b3 nhan gon pol 2>&1 | grep -v Warn | head -20; echo XONG
