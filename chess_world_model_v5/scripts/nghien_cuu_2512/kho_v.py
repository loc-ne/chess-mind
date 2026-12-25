"""kho.py chon | cham : chon the b3 cham sai nang; cham cac ckpt theo nhom tren val"""
import sys,os,glob,time,numpy as np,torch,torch.nn.functional as F
W=os.path.expanduser("~/v5work/"); sys.path.insert(0,os.path.expanduser("~/thu_vong2/chess_world_model_v5"))
from chess_v5.config import V5Config
from chess_v5.model import ChessModelV5
from chess_v5.t80 import unpack_ctx
from train_v5 import attach_rust_features,forward_model_from_batch
torch.cuda.set_per_process_memory_fraction(.25); dev=torch.device("cuda"); t0=time.time(); log=lambda *a:print(f"[{time.time()-t0:.0f}s]",*a,flush=True)
def nap(p):
    c=torch.load(p,map_location="cpu",weights_only=False); cfg=V5Config(**c["cfg"]); m=ChessModelV5(cfg); r=m.load_state_dict(c["model"],strict=False); assert not r.unexpected_keys and all(k.startswith(("aux_heads.","loop_")) for k in r.missing_keys),(r.missing_keys[:3],r.unexpected_keys[:3]); return m.to(dev).eval(),cfg
@torch.no_grad()
def chay(m,cfg,raw,full=False,bs=2048):
    o=[]
    for i in range(0,len(raw),bs):
        x=torch.from_numpy(raw[i:i+bs]).to(dev); b=attach_rust_features(unpack_ctx(x,q_mix=1.0),cfg)
        with torch.autocast("cuda",torch.bfloat16): out=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
        p=F.softmax(out["wdl_logits"].float(),-1); s=p[:,0]+.5*p[:,1]; q=b["wdl"][:,0]+.5*b["wdl"][:,1]; r=[s,q]
        if full:
            y=unpack_ctx(x,q_mix=0.7); lp=F.log_softmax(out["policy_logits"].float(),-1); a=y["aids"]; r+=[-(y["wdl"]*p.clamp_min(1e-9).log()).sum(-1),-(y["pi"]*lp.gather(1,a.clamp(min=0))*(a>=0)).sum(-1),(lp.argmax(-1)==a[:,0]).float()]
        o.append(torch.stack(r,1).cpu().numpy())
    return np.concatenate(o)
if sys.argv[1]=="chon":
    m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); fs=sorted(glob.glob(W+"data/train_*.npy")); r=np.random.default_rng(3); L=[]
    for k in r.permutation(len(fs)):
        x=np.load(fs[k],mmap_mode="r"); w=x.dtype.itemsize; j=np.sort(r.choice(len(x),min(len(x),100000),replace=False)); L.append(np.asarray(x[j]).view(np.uint8).reshape(-1,w))
        if sum(map(len,L))>=3200000: break
    R=np.concatenate(L)[:3200000]; dt=x.dtype; log("doc",R.shape,len(L),"shard"); 
    o=chay(m,cfg,R); d=np.abs(o[:,0]-o[:,1]); log("cham xong; |v-q| tb",d.mean().round(4),"nguong 25%",np.quantile(d,.75).round(4),"12.5%",np.quantile(d,.875).round(4))
    pm=r.permutation(len(R)); half=len(R)//2; pool=pm[:half]; pool2=pm[half:]; U=pool; kh=np.argsort(-d); kh=kh[:800000]; r.shuffle(kh)
    e=pool[:800000]
    for t,ix in (("deu",pool[:1600000]),("kho",np.concatenate([e,kh]))):
        ix=r.permutation(ix); os.makedirs(W+"data_"+t,exist_ok=True); np.save(W+f"data_{t}/train_0000.npy",R[ix].reshape(-1).view(dt)); log(t,len(ix),"|v-q| tb",d[ix].mean().round(4))
else:
    v=np.load(W+"val.npy"); raw=v.view(np.uint8).reshape(len(v),-1); Z={}
    for t in sys.argv[2:]:
        p=W+"runs/v5_b3/ckpt_infer.pt" if t=="b3" else W+f"runs_than/kho_{t}/ckpt_infer.pt"; m,cfg=nap(p); Z[t]=chay(m,cfg,raw,True)
        log(t,"ce_wdl %.4f ce_pol %.4f top1 %.4f"%tuple(Z[t][:,2:].mean(0)))
    s,q=Z["b3"][:,0],Z["b3"][:,1]; G={"tat ca":s>-1,"b3 sai nang |v-q|>.15":np.abs(s-q)>.15,"tuong thang ma hoa":(s>=.72)&(q<=.6),"thang that":(s>=.72)&(q>=.8)}
    for g,i in G.items():
        for t in Z: z=Z[t][i]; print(f"  {g:24s} n {i.sum():6d} {t:4s} ce_wdl {z[:,2].mean():.4f} |v-q| {np.abs(z[:,0]-z[:,1]).mean():.4f} v tb {z[:,0].mean():.3f} (q {z[:,1].mean():.3f})")
        if "deu" in Z and "kho" in Z: d=Z["kho"][i]-Z["deu"][i]; e=np.abs(Z["kho"][i,0]-q[i])-np.abs(Z["deu"][i,0]-q[i]); print("     KHO tru DEU: ce_wdl %+.4f ±%.4f | |v-q| %+.4f ±%.4f | top1 %+.4f"%(d[:,2].mean(),1.96*d[:,2].std()/len(d)**.5,e.mean(),1.96*e.std()/len(e)**.5,d[:,4].mean()))
log("HET")
