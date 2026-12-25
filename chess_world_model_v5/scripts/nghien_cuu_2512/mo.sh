for p in $(pgrep -f "python -u (dut2|dau_sf).py"); do kill $p; done; sleep 1
cp ~/v5work/hs2/dau_sf.py ~/v5work/hs3/; cd ~/v5work/hs3
sed -i "s#v5work/hs2/#v5work/hs3/#; s#^import tune_v5 as U#import torch; torch.cuda.set_per_process_memory_fraction(0.17)\nimport tune_v5 as U#; s#ThreadPoolExecutor(6)#ThreadPoolExecutor(4)#" dau_sf.py
export PYTHONPATH=py OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
r(){ n=$1; shift; nohup ~/v5work/venv/bin/python -u dau_sf.py $n 400 15000 120 0730 40 "$@" > ~/v5work/rs/sf_$n.log 2>&1 < /dev/null & }
r goc; r haste haste=3 haste_q=0.3; r trap trap=0.2; r scl scl=30; r cont contempt=0.05
