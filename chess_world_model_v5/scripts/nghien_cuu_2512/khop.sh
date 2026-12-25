cd ~/v5work/hs3; export PYTHONPATH=py RAYON_NUM_THREADS=4
nohup ~/v5work/venv/bin/python -u khop.py ~/v5work/runs/v5_b3/ckpt_infer.pt b3 > khop_b3.log 2>&1 < /dev/null &
nohup ~/v5work/venv/bin/python -u khop.py ~/v5work/rs/m/v5_b2_infer.pt b2 > khop_b2.log 2>&1 < /dev/null &
