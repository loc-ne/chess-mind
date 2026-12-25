cd ~/v5work/hs3; export PYTHONPATH=py RAYON_NUM_THREADS=4
nohup ~/v5work/venv/bin/python -u ct.py moi > ct_moi.log 2>&1 < /dev/null &
nohup ~/v5work/venv/bin/python -u ct.py bot > ct_bot.log 2>&1 < /dev/null &
