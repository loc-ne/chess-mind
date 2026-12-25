"""bo head phu co lam ngu khong: kho_deu (du head) vs kho_b4deu (bo head), cung data, cung so buoc. Them: chat luong q tung nuoc (search dung) va ti le sai that."""
import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
v=np.load(W+"val.npy",mmap_mode="r"); N=100000; raw=np.asarray(v[-N:]).view(np.uint8).reshape(N,-1).copy(); Z={}
@torch.no_grad()
def do(m,cfg):
    o=[]
    for i in range(0,N,2048):
        b=attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i+2048]).to(dev),q_mix=.7),cfg)
        with torch.autocast("cuda",torch.bfloat16): out=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
        a,p=b["aids"],b["pi"]; lp=F.log_softmax(out["policy_logits"].float(),-1); g=lp.argmax(-1); t1=(g==a[:,0]).float(); sai=((p*(a==g[:,None])).sum(1)<.5*p[:,0]).float()
        j=((b["move_aid"]==a[:,:1])&b["move_mask"].bool()).float().argmax(1); J=torch.arange(len(a),device=dev); q=-(b["wdl"]*F.log_softmax(out["q_wdl"][J,j].float(),-1)).sum(-1); w=-(b["wdl"]*F.log_softmax(out["wdl_logits"].float(),-1)).sum(-1); pc=-(p*lp.gather(1,a.clamp(min=0))*(a>=0)).sum(-1)
        o.append(torch.stack([t1*100,sai*100,pc,w,q],1).cpu().numpy())
    return np.concatenate(o)
for t in ("b3","deu","b4deu","b4va","b4van"):
    p=W+("runs/v5_b3/ckpt_infer.pt" if t=="b3" else f"runs_than/kho_{t}/ckpt_infer.pt")
    if os.path.exists(p): m,c=nap(p); Z[t]=do(m,c); print(f"{t:6s} top1 %.2f | sai that %.2f | pol %.4f | wdl %.4f | q %.4f"%tuple(Z[t].mean(0)),flush=True)
def ss(a,b): d=Z[a]-Z[b]; print(a,"tru",b,"| "+" | ".join(f"{n} {d[:,k].mean():+.4f} ±{1.96*d[:,k].std()/N**.5:.4f}" for k,n in enumerate(("top1","sai that","pol","wdl","q"))))
ss("b4deu","deu"); [ss(x,"b4deu") for x in ("b4va","b4van") if x in Z]
