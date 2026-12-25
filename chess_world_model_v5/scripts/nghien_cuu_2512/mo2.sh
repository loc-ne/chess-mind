cd ~/v5work/hs3; export PYTHONPATH=py OMP_NUM_THREADS=1 RAYON_NUM_THREADS=6
r(){ n=$1; shift; nohup ~/v5work/venv/bin/python -u dau_sf.py $n 400 60000 110 0731 170 "$@" > ~/v5work/rs/sf_$n.log 2>&1 < /dev/null & }
r mgoc; r mct1 contempt=0.1
nohup ~/v5work/venv/bin/python -u ct.py > ct.log 2>&1 < /dev/null &
