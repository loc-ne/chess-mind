W=~/v5work; P=$W/venv/bin/python; cd $W/hs3; $P -u loc.py 2>&1 | grep -v Warn || exit; [ -f $W/data_van/train_0000.npy ] || { echo Error; exit; }
cd ~/chessmind/chess_world_model_v5
t(){ n=$1; d=$2; l=$3; e=$4; $P -u train_v5.py --t80 $W/data_$d --val-npy $W/val.npy --val-rows 20000 --limit $l --epochs $e --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_$n --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=0 --flag use_future_head=0 --flag use_multimove_head=0 --flag use_concepts_head=0 --w-mirror-cons 0 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_$n.log 2>&1; }
t b4deu deu 1600000 1; echo deu xong; t b4va va 1600000 1 & t b4van van 400000 4 & wait
cd $W/hs3; $P -u loccham.py 2>&1 | grep -v Warn; echo XONG
