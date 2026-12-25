W=~/v5work; P=$W/venv/bin/python; [ -d ~/thu_vong2 ] || { cp -r ~/thu_nhan ~/thu_vong2; $P $W/hs3/v2.py || { echo Error; exit; }; }; cd ~/thu_vong2/chess_world_model_v5; grep -c "p_min_am=0.0, tau_pi_am=1.0" train_v5.py
sed 's#~/thu_than/chess_world_model_v5#~/thu_vong2/chess_world_model_v5#; s#all(k.startswith("aux_heads.") for k in r.missing_keys)#all(k.startswith(("aux_heads.","loop_")) for k in r.missing_keys)#' $W/hs3/kho.py > $W/hs3/kho_v.py
$P - <<'X' 2>&1 | grep -v Warn || { echo Error; exit; }
import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho_v.py").read().split('if sys.argv[1]=="chon"')[0])
import dataclasses; c=torch.load(W+"runs/v5_b3/ckpt_infer.pt",map_location="cpu",weights_only=False); a,ca=nap(W+"runs/v5_b3/ckpt_infer.pt"); cb=dataclasses.replace(ca,loop_from=3); b=ChessModelV5(cb); r=b.load_state_dict(c["model"],strict=False); print("thieu",[k for k in r.missing_keys if not k.startswith("aux")]); b.to(dev).eval()
v=np.load(W+"val.npy",mmap_mode="r")[:512]; v=np.asarray(v).view(np.uint8).reshape(512,-1).copy(); x,y=chay(a,ca,v,True),chay(b,cb,v,True); print("lech so voi b3 luc dau:",np.abs(x-y).max())
X
$P -u train_v5.py --t80 $W/data_deu --val-npy $W/val.npy --val-rows 20000 --limit 1600000 --in-ram-gb 20 --preset pro_v2 --batch-size 2048 --lr-muon 0.0003 --lr-adam 0.00003 --q-mix 0.9 --val-q-mix 0.7 --lr-decay sqrt:0.6:0.01 --name kho_v2 --ab-dir $W/runs_than --init-from $W/runs/v5_b3/ckpt_latest.pt --flag use_moves_left=1 --flag use_soft_policy=1 --flag loop_from=3 --compile --val-every 100000 --save-every 100000 > $W/hs3/kho_v2.log 2>&1
cd $W/hs3; $P -u kho_v.py cham b3 nhan v2 2>&1 | grep -v Warn | head -12; $P -c "
import torch,os; m=torch.load(os.path.expanduser('~/v5work/runs_than/kho_v2/ckpt_infer.pt'),map_location='cpu',weights_only=False)['model']; g=torch.tanh(100*m['loop_gate']); print('cong vong 2: |g| tb %.3f max %.3f'%(g.abs().mean(),g.abs().max()))"; echo XONG
