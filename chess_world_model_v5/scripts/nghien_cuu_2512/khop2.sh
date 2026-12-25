cd ~/v5work/hs3; export PYTHONPATH=py RAYON_NUM_THREADS=4
nohup ~/v5work/venv/bin/python -u khop.py ~/v5work/rs/m/best_infer_cu.pt main > khop_main.log 2>&1 < /dev/null &
