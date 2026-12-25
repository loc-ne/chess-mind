W=~/v5work; P=$W/venv/bin/python; [ -d ~/thu_nhan ] || cp -r ~/thu_than ~/thu_nhan; cd ~/thu_nhan/chess_world_model_v5
sed -i 's/criterion = V5LossSuite().to(dev)/criterion = V5LossSuite(p_min_am=0.0, tau_pi_am=1.0).to(dev)/' train_v5.py; grep -c "p_min_am=0.0, tau_pi_am=1.0" train_v5.py
$P -u train_v5.py --t80 $W/data_deu --val-npy $W/val.npy --val-rows 20000 --limit 1600000 --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_nhan --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_nhan.log 2>&1
grep "VAL final" $W/hs3/kho_nhan.log || { tail -5 $W/hs3/kho_nhan.log; echo Error; exit; }
cd ~/v5work/hs3/chess_world_model_v5; C=""; for x in c_puct=0.5 light=3.5 forget=8 reflex=5 anchor=3 root_c=0.6; do C="$C --ab $x --base $x"; done
export PYTHONPATH=$W/hs3/py RAYON_NUM_THREADS=8 OMP_NUM_THREADS=1
$P -u tune_v5.py --no-compile --ckpt $W/runs_than/kho_nhan/ckpt_infer.pt --ckpt-b $W/runs_than/kho_deu/ckpt_infer.pt --nodes 400 --games 200 --minutes 14 $C --out $W/rs/ab_nhan.json > $W/rs/ab_nhan.log 2>&1
echo XONG
