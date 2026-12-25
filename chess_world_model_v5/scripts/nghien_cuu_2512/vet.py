import sys,time,numpy as np,torch,torch.nn.functional as F,os; S=sys.argv[1]; N=int(sys.argv[2]); sys.path.insert(0,S+"/amdcode/chess_world_model_v5")
from chess_v5.config import V5Config; from chess_v5.model import ChessModelV5; from chess_v5.t80 import unpack_ctx; from train_v5 import attach_rust_features,forward_model_from_batch
torch.set_num_threads(6); c=torch.load(os.path.expanduser("~/Downloads/v5_b3_infer.pt"),map_location="cpu",weights_only=False); cfg=V5Config(**c["cfg"]); m=ChessModelV5(cfg); r=m.load_state_dict(c["model"],strict=False); assert not r.unexpected_keys; m.eval()
v=np.load(S+"/vald/val_t91d.npy",mmap_mode="r"); print(len(v),v.dtype.itemsize,flush=True); j=np.sort(np.random.default_rng(1).choice(len(v),N,replace=False)); R=np.asarray(v[j]).view(np.uint8).reshape(N,-1).copy(); R=R[np.random.default_rng(2).permutation(N)]; o=[]; t=time.time()
with torch.inference_mode():
    for i in range(0,N,256):
        b=attach_rust_features(unpack_ctx(torch.from_numpy(R[i:i+256]),q_mix=1.0),cfg); g=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)["policy_logits"].float().argmax(-1); a,p=b["aids"],b["pi"]; o.append(torch.stack([(g==a[:,0]).float(),((p*(a==g[:,None])).sum(1)<.5*p[:,0]).float()],1).numpy())
        if i//256%10==9: z=100*np.concatenate(o); print(f"{len(z)} | top1 {z[:,0].mean():.2f} ±{196*(z[:,0]/100).std()/len(z)**.5:.2f} | sai that {z[:,1].mean():.2f} ±{196*(z[:,1]/100).std()/len(z)**.5:.2f} | {len(z)/(time.time()-t):.0f} the/s",flush=True)
print("XONG")
