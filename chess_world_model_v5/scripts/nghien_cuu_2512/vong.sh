W=~/v5work; P=$W/venv/bin/python; [ -d ~/thu_vong ] || { cp -r ~/thu_nhan ~/thu_vong; $P $W/hs3/va.py || { echo Error; exit; }; }; cd ~/thu_vong/chess_world_model_v5
$P - <<'X' || { echo Error; exit; }
import torch; from chess_v5.config import make_config; from chess_v5.model import ChessModelV5
for l,v in ((4,1),(4,3),(12,1)):
    c=make_config("mini",n_sq_layers=l,n_loops=v,threat_layer_idx=2); m=ChessModelV5(c); o=m(torch.randn(2,64,19),torch.randn(2,18),torch.randn(2,64,92)); print(l,v,round(sum(p.numel() for p in m.blocks.parameters())/1e6,2),"M than |",round(sum(p.numel() for p in m.parameters())/1e6,2),"M tong | res",round(m.blocks[0].res_scale,3),tuple(o["wdl_logits"].shape))
X
for i in $(seq 60); do [ $(grep -l "VAL final" $W/hs3/kho_thay.log $W/hs3/kho_tron.log | wc -l) = 2 ] && break; sleep 5; done
t(){ $P -u train_v5.py --t80 $W/data --val-npy $W/val.npy --val-rows 20000 --limit 4000000 --in-ram-gb 20 --preset mini --flag n_sq_layers=$2 --flag n_loops=$3 --flag threat_layer_idx=2 --batch-size 2048 --lr-muon 0.005 --lr-adam 0.0005 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.5:0.01 --name vong_$1 --ab-dir $W/runs_than --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/vong_$1.log 2>&1; }
t 4x1 4 1 & sleep 5; t 4x3 4 3 & sleep 5; t 12x1 12 1 & wait
for x in 4x1 4x3 12x1; do echo $x; grep "VAL final" $W/hs3/vong_$x.log || { tail -4 $W/hs3/vong_$x.log; echo Error; }; done; echo XONG
