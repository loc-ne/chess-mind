W=~/v5work; P=$W/venv/bin/python; [ -d ~/thu_vong3 ] || { cp -r ~/thu_vong ~/thu_vong3; $P $W/hs3/v3.py || { echo Error; exit; }; }; cd ~/thu_vong3/chess_world_model_v5
$P - <<'X' 2>&1 | grep -v Warn
import torch; from chess_v5.config import make_config; from chess_v5.model import ChessModelV5
torch.manual_seed(0); m=ChessModelV5(make_config("mini",n_sq_layers=4,n_loops=3,threat_layer_idx=2)).cuda().eval(); torch.nn.init.normal_(m.loop_emb,std=.1); f=torch.compile(m,dynamic=True); x=(torch.randn(8,64,19).cuda(),torch.randn(8,18).cuda(),torch.randn(8,64,92).cuda()); R={}
with torch.no_grad():
    for k in (1,3,1,3): m.n_run=k; a,b=m(*x)["wdl_logits"],f(*x)["wdl_logits"]; R[k]=a; print("vong",k,"lech compile",(a-b).abs().max().item())
print("1 khac 3:",(R[1]-R[3]).abs().max().item())
X
$P -c "print('ti le buoc 1 vong',sum((s*2654435761>>7)%2 for s in range(1953))/1953)"
$P $W/hs3/v3cham.py 4x1:1 4x3:3 4x3:1 2>&1 | grep -v Warn
for i in $(seq 120); do [ -f $W/runs_than/kho_v2/ckpt_infer.pt ] && break; sleep 5; done
$P -u train_v5.py --t80 $W/data --val-npy $W/val.npy --val-rows 20000 --limit 4000000 --in-ram-gb 20 --preset mini --flag n_sq_layers=4 --flag n_loops=3 --flag threat_layer_idx=2 --batch-size 2048 --lr-muon 0.005 --lr-adam 0.0005 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.5:0.01 --name vong_hai --ab-dir $W/runs_than --flag use_moves_left=1 --flag use_soft_policy=1 --compile --val-every 100000 --save-every 100000 > $W/hs3/vong_hai.log 2>&1
$P $W/hs3/v3cham.py 4x1:1 4x3:3 hai:1 hai:3 2>&1 | grep -v Warn; echo XONG
