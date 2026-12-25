import sys,os; W=os.path.expanduser("~/v5work/"); T=sys.argv[1:]; sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0].replace("~/thu_than/","~/thu_vong3/"))
v=np.load(W+"val.npy"); raw=v.view(np.uint8).reshape(len(v),-1)[:100000]; Z={}
for t in T:
    n,k=t.split(":"); m,cfg=nap(W+f"runs_than/vong_{n}/ckpt_infer.pt"); m.n_run=int(k); Z[t]=chay(m,cfg,raw,True); print(t,"ce_wdl %.4f ce_pol %.4f top1 %.4f"%tuple(Z[t][:,2:].mean(0)),flush=True)
b=Z[T[0]]
for t in T[1:]: d=Z[t]-b; print(f"{t} tru {T[0]}: wdl {d[:,2].mean():+.4f} top1 {100*d[:,4].mean():+.2f} ±{196*d[:,4].std()/len(d)**.5:.2f}")
