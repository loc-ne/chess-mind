"""Head 'NHIN THE SAU': moi nuoc di duoc xem ban co that sau nuoc do + don dap tra cua dich (luat co tinh, khong chay mang). b3 dong bang."""
import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
import torch.nn as nn; from chess_v5.chess_ops import step_batch_positions,extract_legal_move_feats,extract_attack_bitmasks
torch.cuda.set_per_process_memory_fraction(.25); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); m.requires_grad_(False); G={}; m.move_head.delta_policy.register_forward_pre_hook(lambda _,a:G.__setitem__("h",a[0])); m.mlh_head.register_forward_pre_hook(lambda _,a:G.__setitem__("z",a[0]))
SH=torch.arange(8,device=dev,dtype=torch.uint8)
@torch.no_grad()
def con(b,k,aid):
    r,c=k.nonzero(as_tuple=True); st=step_batch_positions(b["board"][r],b["flags"][r],b["ep"][r],b["hist_boards"][r],b["rep_byte"][r],b["nhist"][r],aid[r,c]); n=len(r); bd=st["board"].to(dev).long(); tf=st["term_flag"].to(dev)
    A=extract_attack_bitmasks(st["board"],st["flags"],st["ep"],device=dev)[:,:4].contiguous().view(torch.uint8).view(n,4,64,8); ind=((A[...,None]>>SH)&1).sum(2,dtype=torch.uint8).view(n,256).float()/3
    f=extract_legal_move_feats(st["board"],st["flags"],st["ep"],max_moves=80); mk=f["move_mask"].to(dev); mf=f["move_feats"][:,:,[17,30]].to(dev); see=mf[...,1].masked_fill(~mk,0.).clamp(min=0); mp=torch.zeros(n,64,device=dev).scatter_reduce_(1,f["move_dst"].to(dev).clamp(0,63),see,"amax")
    x=torch.cat([F.one_hot(bd.clamp(0,12),13).view(n,-1).float(),ind,mp*2,see.amax(1,keepdim=True)*3,(mf[...,0]*mk).sum(1,keepdim=True)/3,mk.sum(1,keepdim=True).float()/30,F.one_hot(tf.long().clamp(0,2),3).float()],1); return r,c,x
class H(nn.Module):
    def __init__(s,co,nx=0,d=256,dm=cfg.d_move):
        super().__init__(); s.co=co; s.n=nn.LayerNorm(dm); s.a=nn.Linear(dm,d); s.g=nn.Linear(cfg.d_model,d); s.gn=nn.LayerNorm(cfg.d_model); s.e=nn.TransformerEncoderLayer(d,8,2*d,0.,F.gelu,batch_first=True,norm_first=True); s.p=nn.Linear(d,1); s.w=nn.Linear(d,3); [nn.init.zeros_(x) for l in (s.p,s.w) for x in l.parameters()]
        s.c=nn.Sequential(nn.Linear(nx,2*d),nn.GELU(),nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,d)) if co else None
    def forward(s,h,z,k,ch):
        e=s.a(s.n(h.float()))
        if s.co: r,c,x=ch; t=s.c(x); e=e+torch.zeros(*k.shape,t.shape[-1],device=dev,dtype=t.dtype).index_put((r,c),t)
        q=s.e(torch.cat([s.g(s.gn(z[:,64].float()))[:,None],e],1),src_key_padding_mask=torch.cat([torch.zeros_like(k[:,:1]),~k],1)); return s.p(q[:,1:])[...,0].masked_fill(~k,0.),s.w(q[:,0])
@torch.no_grad()
def nen(raw,qm):
    b=attach_rust_features(unpack_ctx(torch.from_numpy(raw).to(dev),q_mix=qm),cfg)
    with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
    k=b["move_mask"].bool(); M=int(k.any(0).nonzero().max())+1; k=k[:,:M]; aid=b["move_aid"][:,:M].long().clamp(0,1857); return b,o["policy_logits"].float(),o["wdl_logits"].float(),G["h"][:,:M],G["z"],k,aid,con(b,k,aid)
def loss(b,lg,wl):
    lp=F.log_softmax(lg,-1); a=b["aids"]; return -(b["pi"]*lp.gather(1,a.clamp(min=0))*(a>=0)).sum(-1),-(b["wdl"]*F.log_softmax(wl,-1)).sum(-1),(lp.argmax(-1)==a[:,0]).float()
fs=sorted(glob.glob(W+"data/train_*.npy")); rg=np.random.default_rng(123); L=[]
for k in rg.permutation(len(fs))[:40]: x=np.load(fs[k],mmap_mode="r"); j=np.sort(rg.choice(len(x),min(len(x),30000),replace=False)); L.append(np.asarray(x[j]).view(np.uint8).reshape(-1,x.dtype.itemsize))
tr=np.concatenate(L); tr=tr[rg.permutation(len(tr))]; va=np.load(W+"val.npy",mmap_mode="r")[:40000]; va=np.asarray(va).view(np.uint8).reshape(len(va),-1); nx=nen(tr[:8],.9)[7][2].shape[1]; torch.manual_seed(0); HS={"KHONG nhin the sau (moc)":H(False),"NHIN THE SAU":H(True,nx)}; HS={k:h.to(dev) for k,h in HS.items()}; log("dau vao the con",nx,{k:round(sum(p.numel() for p in h.parameters())/1e6,2) for k,h in HS.items()})
opt={k:torch.optim.AdamW(h.parameters(),1e-3,weight_decay=.01) for k,h in HS.items()}; BS=1024; T=len(tr)//BS; END=float(os.environ.get("GIAY","300")); t1=time.time()
def cham(t):
    R={k:[] for k in ["b3",*HS]}
    with torch.no_grad():
        for i in range(0,len(va),1000):
            b,lg,wl,h_,z,k_,aid,ch=nen(va[i:i+1000],.7); R["b3"].append(torch.stack(loss(b,lg,wl),1).cpu())
            for k,h in HS.items():
                with torch.autocast("cuda",torch.bfloat16): dp,dw=h(h_,z,k_,ch)
                R[k].append(torch.stack(loss(b,lg.scatter_add(1,aid,dp.float()),wl+dw.float()),1).cpu())
    R={k:torch.cat(x) for k,x in R.items()}; M=R["KHONG nhin the sau (moc)"]
    for k,x in R.items(): e=x-M; c=1.96*e.std(0)/len(e)**.5; log(f"{t} {k:26s} pol {x[:,0].mean():.4f} ({e[:,0].mean():+.4f} ±{c[0]:.4f}) wdl {x[:,1].mean():.4f} ({e[:,1].mean():+.4f} ±{c[1]:.4f}) top1 {100*x[:,2].mean():.2f} ({100*e[:,2].mean():+.2f} ±{100*c[2]:.2f})")
n=0
for j in range(T):
    fr=max((time.time()-t1)/END,j/T)
    if fr>=1: break
    b,lg,wl,h_,z,k_,aid,ch=nen(tr[j*BS:(j+1)*BS],.9); n+=BS
    for k,h in HS.items():
        with torch.autocast("cuda",torch.bfloat16): dp,dw=h(h_,z,k_,ch)
        a,c,_=loss(b,lg.scatter_add(1,aid,dp.float()),wl+dw.float()); opt[k].param_groups[0]["lr"]=1e-3*min(1,(j+1)/50)*(1-fr)**.5; opt[k].zero_grad(); (a+c).mean().backward(); nn.utils.clip_grad_norm_(h.parameters(),1.); opt[k].step()
    if j==5: log("6 buoc",len(ch[0]),"the con/batch")
    if j==60: log("61 buoc, the",n); cham("giua")
log("hoc xong",n); cham("CUOI"); log("HET")
