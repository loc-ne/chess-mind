cd ~/v5work/hs3; P=~/v5work/venv/bin/python; export PYTHONPATH=$HOME/v5work/hs4/py OMP_NUM_THREADS=1
for v in 1 0.1; do RAYON_NUM_THREADS=4 $P nghi4.py 1024 1000 8 $v > n5_1024_8_$v.log 2>&1 & RAYON_NUM_THREADS=4 $P nghi4.py 4096 500 64 $v > n5_4096_64_$v.log 2>&1 & done
cd ~/v5work/hs4/chess_world_model_v5; C=""; for x in c_puct=0.5 light=3.5 forget=8 reflex=5 anchor=3 root_c=0.6; do C="$C --ab $x --base $x"; done
RAYON_NUM_THREADS=6 $P -u tune_v5.py --no-compile --ckpt ~/v5work/runs/v5_b3/ckpt_infer.pt --nodes 400 --games 200 --minutes 22 $C --ab vloss=0.1 --out ~/v5work/rs/ab_vloss.json > ~/v5work/rs/ab_vloss.log 2>&1 &
wait; echo XONG
