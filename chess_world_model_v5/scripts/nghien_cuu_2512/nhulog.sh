cd ~/v5work/hs3; export PYTHONPATH=py RAYON_NUM_THREADS=4; rm -f nl_*.log
nohup ~/v5work/venv/bin/python -u nhulog.py log 1 32 > nl_1.log 2>&1 < /dev/null &
nohup ~/v5work/venv/bin/python -u nhulog.py log 0.3 32 > nl_2.log 2>&1 < /dev/null &
nohup ~/v5work/venv/bin/python -u nhulog.py moi 1 32 > nl_3.log 2>&1 < /dev/null &
