"""Head HOI Y tren b3 dong bang: moi nuoc la mot token (diem policy, q cua nuoc, SEE..., o di, o den), cac nuoc chu y lan nhau -> sua policy va WDL. Khoi tao = dung b3."""
import sys,os,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); Z={}; m.mlh_head.register_forward_pre_hook(lambda _,a:Z.__setitem__("z",a[0]))
class HoiY(nn.Module):
    def __init__(s,nf,D=512,d=192,L=2,so=True):
        super().__init__(); s.so=so; s.f=nn.Linear(nf,d); s.a=nn.Linear(D,d); s.b=nn.Linear(D,d); s.g=nn.Linear(D,d); s.n=nn.LayerNorm(D)
        s.enc=nn.ModuleList([nn.TransformerEncoderLayer(d,6,2*d,0.,F.gelu,batch_first=True,norm_first=True) for _ in range(L)]) if so else nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d),nn.GELU(),nn.Linear(3*d,d)) for _ in range(L)])
        s.p=nn.Linear(d,1); s.w=nn.Linear(d,3); [nn.init.zeros_(x) for l in (s.p,s.w) for x in l.parameters()]
    def forward(s,x,z,src,dst,mask):
        z=s.n(z.float()); g=lambda i:z.gather(1,i.clamp(0,63).long()[...,None].expand(-1,-1,z.shape[-1])); h=torch.cat([s.g(z[:,64:65]),s.f(x)+s.a(g(src))+s.b(g(dst))],1); pad=torch.cat([torch.zeros_like(mask[:,:1]),~mask],1)
        for l in s.enc: h=l(h,src_key_padding_mask=pad) if s.so else h+l(h)
        return s.p(h[:,1:])[...,0].masked_fill(~mask,0.),s.w(h[:,0])
@torch.no_grad()
def nen(raw,qm):
    x=torch.from_numpy(raw).to(dev); b=attach_rust_features(unpack_ctx(x,q_mix=qm),cfg)
    with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
    k=b["move_mask"].bool(); M=max(1,int(k.any(0).nonzero().max())+1); k=k[:,:M]; aid=b["move_aid"][:,:M].long().clamp(0,1857); lg=o["policy_logits"].float(); lp=F.log_softmax(lg,-1).gather(1,aid); q=F.softmax(o["q_wdl"][:,:M].float(),-1); w=F.softmax(o["wdl_logits"].float(),-1)[:,None].expand(-1,M,-1); qs=q[...,0]+.5*q[...,1]; best=qs.masked_fill(~k,-1).amax(1,keepdim=True)
    f=torch.cat([lp.clamp(min=-15)[...,None]/5,lp.exp()[...,None],q,w,(qs-w[...,0]-.5*w[...,1])[...,None]*5,(qs-best)[...,None]*5,b["move_feats"][:,:M].float()],-1).masked_fill(~k[...,None],0.)
    return b,lg,o["wdl_logits"].float(),f,Z["z"].float(),b["move_src"][:,:M],b["move_dst"][:,:M],k,aid
def loss(b,lg,wl):
    lp=F.log_softmax(lg,-1); a=b["aids"]; return -(b["pi"]*lp.gather(1,a.clamp(min=0))*(a>=0)).sum(-1),-(b["wdl"]*F.log_softmax(wl,-1)).sum(-1),(lp.argmax(-1)==a[:,0]).float()
fs=sorted(glob.glob(W+"data/train_*.npy")); rg=np.random.default_rng(77); L=[]
for k in rg.permutation(len(fs))[:40]: x=np.load(fs[k],mmap_mode="r"); j=np.sort(rg.choice(len(x),min(len(x),40000),replace=False)); L.append(np.asarray(x[j]).view(np.uint8).reshape(-1,x.dtype.itemsize))
tr=np.concatenate(L); tr=tr[rg.permutation(len(tr))]; va=np.load(W+"val.npy",mmap_mode="r")[:60000]; va=np.asarray(va).view(np.uint8).reshape(len(va),-1)
nf=nen(tr[:8],.9)[3].shape[-1]; torch.manual_seed(0); H={"hoi y (nuoc so nhau)":HoiY(nf),"rieng tung nuoc":HoiY(nf,so=False)}; H={k:h.to(dev) for k,h in H.items()}
for k,h in H.items(): log(k,round(sum(p.numel() for p in h.parameters())/1e6,2),"M tham so")
opt={k:torch.optim.AdamW(h.parameters(),1e-3,weight_decay=.01) for k,h in H.items()}; BS=2048; T=len(tr)//BS; END=float(os.environ.get("GIAY","420")); t1=time.time()
def cham(t):
    R={k:[] for k in ["b3",*H]}
    with torch.no_grad():
        for i in range(0,len(va),BS):
            b,lg,wl,f,z,s,d,k_,aid=nen(va[i:i+BS],.7); R["b3"].append(torch.stack(loss(b,lg,wl),1).cpu())
            for k,h in H.items():
                with torch.autocast("cuda",torch.bfloat16): dp,dw=h(f,z,s,d,k_)
                R[k].append(torch.stack(loss(b,lg.scatter_add(1,aid,dp.float()),wl+dw.float()),1).cpu())
    R={k:torch.cat(x) for k,x in R.items()}
    for k,x in R.items():
        e=x-R["b3"]; log(f"{t} {k:22s} ce_policy {x[:,0].mean():.4f} ({e[:,0].mean():+.4f} ±{1.96*e[:,0].std()/len(e)**.5:.4f}) ce_wdl {x[:,1].mean():.4f} ({e[:,1].mean():+.4f} ±{1.96*e[:,1].std()/len(e)**.5:.4f}) top1 {x[:,2].mean():.4f} ({e[:,2].mean():+.4f} ±{1.96*e[:,2].std()/len(e)**.5:.4f})")
n=0
for j in range(T):
    fr=max((time.time()-t1)/END,j/T)
    if fr>=1: break
    b,lg,wl,f,z,s,d,k_,aid=nen(tr[j*BS:(j+1)*BS],.9); n+=BS
    for k,h in H.items():
        with torch.autocast("cuda",torch.bfloat16): dp,dw=h(f,z,s,d,k_)
        a,c,_=loss(b,lg.scatter_add(1,aid,dp.float()),wl+dw.float()); opt[k].param_groups[0]["lr"]=1e-3*min(1,(j+1)/50)*(1-fr)**.5; opt[k].zero_grad(); (a+c).mean().backward(); nn.utils.clip_grad_norm_(h.parameters(),1.); opt[k].step()
    if j in (150,): log("buoc",j,"the",n); cham("giua")
log("hoc xong",n,"the"); cham("CUOI"); log("HET")
