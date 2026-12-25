cd ~/v5work/hs3/chess_world_model_v5; C=""; for x in c_puct=0.5 light=3.5 forget=8 reflex=5 anchor=3 root_c=0.6; do C="$C --ab $x --base $x"; done
export PYTHONPATH=$HOME/v5work/hs3/py RAYON_NUM_THREADS=5 OMP_NUM_THREADS=1
nohup ~/v5work/venv/bin/python -u tune_v5.py --no-compile --ckpt ~/v5work/runs/v5_b3/ckpt_infer.pt --nodes 400 --games 200 --minutes 30 $C --ab policy_temp=1.2 --out ~/v5work/rs/ab_ptemp.json > ~/v5work/rs/ab_ptemp.log 2>&1 < /dev/null &
