cd ~/v5work/hs3; export PYTHONPATH=py RAYON_NUM_THREADS=9 OMP_NUM_THREADS=1
nohup ~/v5work/venv/bin/python -u bocay.py a 800 50 300 0751 > bocay_a.log 2>&1 < /dev/null &
nohup ~/v5work/venv/bin/python -u bocay.py b 800 50 350 0751 > bocay_b.log 2>&1 < /dev/null &
