import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
import torch.nn as nn
torch.cuda.set_per_process_memory_fraction(.12); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); v=np.load(W+"val.npy"); r5=v["r50"].astype(np.float32); raw=v.view(np.uint8).reshape(len(v),-1); X=[];Y=[]
with torch.no_grad():
    for i in range(0,len(raw),2048):
        b=attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i+2048]).to(dev),q_mix=.7),cfg)
        with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
        X.append(torch.cat([F.log_softmax(o["wdl_logits"].float(),-1),o["moves_left"].float()[:,None],b["rule_feats"][:,14:16] if "rule_feats" in b else torch.zeros(len(b["wdl"]),2,device=dev)],1)); Y.append(b["wdl"])
X=torch.cat(X);Y=torch.cat(Y);R=torch.from_numpy(r5).to(dev); p=X[:,:3].exp(); s=p[:,0]+.5*p[:,1]; q=Y[:,0]+.5*Y[:,1]; ce=-(Y*X[:,:3]).sum(-1); log("ce goc",ce.mean().item())
for a,z in ((0,1),(1,8),(8,16),(16,30),(30,50),(50,70),(70,101)):
    i=(R>=a)&(R<z); w=i&(s>.75); print(f" r50 {a:3d}-{z-1:3d}: {i.float().mean()*100:5.1f}% the | ce_wdl {ce[i].mean():.4f} | hoa doan {p[i,1].mean():.3f} that {Y[i,1].mean():.3f} | khi b3 >0.75: n {int(w.sum())} doan {s[w].mean():.3f} that {q[w].mean():.3f}")
N=len(X); pm=torch.randperm(N,device=dev,generator=torch.Generator(dev).manual_seed(0)); A,B=pm[:N//2],pm[N//2:]; r=torch.stack([R/100,(R/100)**2,(R>=8).float()],1); out={}
for t,x in (("khong r50",X),("co r50",torch.cat([X,r],1))):
    torch.manual_seed(1); mu,sd=x[A].mean(0),x[A].std(0)+1e-6; n=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3)).to(dev); nn.init.zeros_(n[4].weight); nn.init.zeros_(n[4].bias); op=torch.optim.AdamW(n.parameters(),2e-3); K=1500
    for k in range(K):
        j=A[torch.randint(len(A),(4096,),device=dev)]; op.param_groups[0]["lr"]=2e-3*(1-k/K); l=-(Y[j]*F.log_softmax(X[j,:3]+n((x[j]-mu)/sd),-1)).sum(-1).mean(); op.zero_grad(); l.backward(); op.step()
    with torch.no_grad(): out[t]=-(Y[B]*F.log_softmax(X[B,:3]+n((x[B]-mu)/sd),-1)).sum(-1)
f=lambda d:f"{d.mean():+.5f} ±{1.96*d.std()/len(d)**.5:.5f}"
print("hieu chinh KHONG r50 - goc",f(out["khong r50"]-ce[B])); print("hieu chinh CO r50 - goc",f(out["co r50"]-ce[B])); print("RIENG r50 them",f(out["co r50"]-out["khong r50"]))
for a,z in ((0,8),(8,30),(30,101)): i=(R[B]>=a)&(R[B]<z); print(f"   rieng r50 {a}-{z-1}:",f((out["co r50"]-out["khong r50"])[i]))
log("HET")
