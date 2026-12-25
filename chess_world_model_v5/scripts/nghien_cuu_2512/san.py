import sys,numpy as np,torch; S=sys.argv[1]; sys.path.insert(0,S+"/amdcode/chess_world_model_v5")
from chess_v5.losses import prune_leela_policy; from chess_v5.t80 import unpack_ctx
v=np.load(S+"/vald/val_t91d.npy"); b=unpack_ctx(torch.from_numpy(v.view(np.uint8).reshape(len(v),-1).copy()),q_mix=.9); h=lambda p:-(p*p.clamp(min=1e-9).log()).sum(-1).mean().item(); p=b["pi"]; print("entropy nhan goc %.4f"%h(p))
r=prune_leela_policy(p,p_min=0.015,tau_pi=0.9); r=r[0] if isinstance(r,tuple) else r; print("entropy nhan luc train %.4f"%h(r)); w=b["wdl"]; print("entropy nhan wdl %.4f"%h(w))
