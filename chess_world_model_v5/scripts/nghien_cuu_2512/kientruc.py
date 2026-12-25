"""b3 DONG BANG, chi hoc phan moi. Moi ung vien co ban sao head rieng (hoc nhu nhau) => hieu so voi 'chi head' la loi cua KIEN TRUC."""
import sys,os,copy; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
import torch.nn as nn
from chess_v5.layers import V5CoreBlock,RMSNorm
torch.cuda.set_per_process_memory_fraction(.3); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); m.requires_grad_(False); D=cfg.d_model; NL=cfg.n_sq_layers; C={}
for i,bl in enumerate(m.blocks): bl.register_forward_hook(lambda _,a,o,i=i:C.__setitem__(i,(o[0],a[1],o[1])))
class UV(nn.Module):
    def __init__(s,kind,k=0):
        super().__init__(); s.kind,s.k=kind,k; s.norm=copy.deepcopy(m.out_norm); s.ph=copy.deepcopy(m.policy_head); s.wh=copy.deepcopy(m.wdl_head); s.mh=copy.deepcopy(m.move_head); [q.requires_grad_(True) for q in s.parameters()]; s.new=nn.ModuleList()
        if kind=="lens": l=nn.Linear(D,D); nn.init.eye_(l.weight); nn.init.zeros_(l.bias); s.new.append(l)
        if kind=="tang":
            for _ in range(k):
                b=V5CoreBlock(D,cfg.n_heads,cfg.d_ff,cfg.use_gated_attn,False,1.); nn.init.zeros_(b.w_o.weight); nn.init.zeros_(b.ffn.w_down.weight); s.new.append(b)
        if kind=="lap": s.new.append(RMSNorm(D)); a=nn.Linear(D,D,bias=False); s.new.append(a); nn.init.normal_(a.weight,std=.01); o=nn.Linear(D,D,bias=False); nn.init.zeros_(o.weight); s.new.append(RMSNorm(D)); s.new.append(o)
    def forward(s,b):
        z,bi,v1=C[NL-1]
        if s.kind=="lens": z=s.new[0](C[s.k][0])
        if s.kind=="tang":
            for n in s.new: z,_=n(z,bi,v1)
        if s.kind=="lap":                                   # nghi lai: ket luan tang cuoi bom nguoc vao giua than, chay lai cac tang k..cuoi cua b3
            h=C[s.k-1][0]+s.new[1](s.new[0](z))
            for i in range(s.k,NL): h,_=blk[i](h,C[i][1],v1)
            z=z+s.new[3](s.new[2](h))
        z=s.norm(z); o=s.mh(z_out=z,base_logits=s.ph(z[:,:64]),move_aid=b["move_aid"],move_src=b["move_src"],move_dst=b["move_dst"],move_mask=b["move_mask"],move_feats=b["move_feats"]); return o["policy_logits"].float(),s.wh(z).float()
blk=[copy.deepcopy(x) for x in m.blocks]
for x in blk: x._forward_hooks.clear()
def loss(b,lg,wl):
    lp=F.log_softmax(lg,-1); a=b["aids"]; return -(b["pi"]*lp.gather(1,a.clamp(min=0))*(a>=0)).sum(-1),-(b["wdl"]*F.log_softmax(wl,-1)).sum(-1),(lp.argmax(-1)==a[:,0]).float()
def nen(raw,qm):
    b=attach_rust_features(unpack_ctx(torch.from_numpy(raw).to(dev),q_mix=qm),cfg); M=max(1,int(b["move_mask"].any(0).nonzero().max())+1)
    for k in ("move_aid","move_src","move_dst","move_mask","move_feats"): b[k]=b[k][:,:M]
    with torch.no_grad(),torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
    return b,o
torch.manual_seed(0); H={"chi head (moc)":UV("head"),"doc tu tang 4":UV("lens",3),"doc tu tang 6":UV("lens",5),"doc tu tang 8":UV("lens",7),"doc tu tang 9":UV("lens",8),"+2 tang moi":UV("tang",2),"nghi lai tang 6-10":UV("lap",5)}; H={k:h.to(dev) for k,h in H.items()}
opt={k:torch.optim.AdamW([{"params":[p for n,p in h.named_parameters() if n.startswith("new")],"b":6e-4},{"params":[p for n,p in h.named_parameters() if not n.startswith("new")],"b":1e-4}],1e-4,weight_decay=.01) for k,h in H.items()}
fs=sorted(glob.glob(W+"data/train_*.npy")); rg=np.random.default_rng(99); L=[]
for k in rg.permutation(len(fs))[:40]: x=np.load(fs[k],mmap_mode="r"); j=np.sort(rg.choice(len(x),min(len(x),30000),replace=False)); L.append(np.asarray(x[j]).view(np.uint8).reshape(-1,x.dtype.itemsize))
tr=np.concatenate(L); tr=tr[rg.permutation(len(tr))]; va=np.load(W+"val.npy",mmap_mode="r")[:50000]; va=np.asarray(va).view(np.uint8).reshape(len(va),-1); BS=1536; T=len(tr)//BS; END=float(os.environ.get("GIAY","300")); t1=time.time(); log("data",len(tr),{k:round(sum(p.numel() for p in h.new.parameters())/1e6,2) for k,h in H.items()})
def cham(t):
    R={k:[] for k in ["b3",*H]}
    with torch.no_grad():
        for i in range(0,len(va),2500):
            b,o=nen(va[i:i+2500],.7); R["b3"].append(torch.stack(loss(b,o["policy_logits"].float(),o["wdl_logits"].float()),1).cpu())
            for k,h in H.items():
                with torch.autocast("cuda",torch.bfloat16): r=h(b)
                R[k].append(torch.stack(loss(b,*r),1).cpu())
    R={k:torch.cat(x) for k,x in R.items()}; M=R["chi head (moc)"]
    for k,x in R.items(): e=x-M; c=1.96*e.std(0)/len(e)**.5; log(f"{t} {k:20s} pol {x[:,0].mean():.4f} ({e[:,0].mean():+.4f} ±{c[0]:.4f}) wdl {x[:,1].mean():.4f} ({e[:,1].mean():+.4f} ±{c[1]:.4f}) top1 {100*x[:,2].mean():.2f} ({100*e[:,2].mean():+.2f} ±{100*c[2]:.2f})")
n=0
for j in range(T):
    fr=max((time.time()-t1)/END,j/T)
    if fr>=1: break
    b,_=nen(tr[j*BS:(j+1)*BS],.9); n+=BS
    for k,h in H.items():
        with torch.autocast("cuda",torch.bfloat16): r=h(b)
        a,c,_=loss(b,*r); 
        for g in opt[k].param_groups: g["lr"]=g["b"]*min(1,(j+1)/40)*(1-fr)**.5
        opt[k].zero_grad(); (a+c).mean().backward(); nn.utils.clip_grad_norm_(h.parameters(),1.); opt[k].step()
    if j==5: log("6 buoc xong"); 
    if j==100: log("101 buoc, the",n); cham("giua")
log("hoc xong",n,"the"); cham("CUOI"); log("HET")
