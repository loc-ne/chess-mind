import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
v=np.load(W+"val.npy"); raw=v.view(np.uint8).reshape(len(v),-1).copy(); Z={}; Y=[]
for i in range(0,len(raw),4096):
    b=attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i+4096]).to(dev),q_mix=.7),nap.__globals__.get("C0") or C0) if "C0" in globals() else None
    if b is None: _,C0=nap(W+"runs/v5_b3/ckpt_infer.pt"); b=attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i+4096]).to(dev),q_mix=.7),C0)
    y=b["aids"][:,:1]; f=b["move_feats"][torch.arange(len(y),device=dev),((b["move_aid"]==y)&b["move_mask"].bool()).float().argmax(1)]; Y.append(((f[:,6]>0)&(f[:,17]==0)).cpu().numpy())
Y=np.concatenate(Y)
for t in ("b3","b4deu","b4va","b4van"): m,c=nap(W+("runs/v5_b3/ckpt_infer.pt" if t=="b3" else f"runs_than/kho_{t}/ckpt_infer.pt")); Z[t]=chay(m,c,raw,True); print(t,"wdl %.4f pol %.4f top1 %.2f | yen %.2f | con lai %.2f"%(*Z[t][:,2:4].mean(0),100*Z[t][:,4].mean(),100*Z[t][Y,4].mean(),100*Z[t][~Y,4].mean()),flush=True)
for t in ("b3","b4va","b4van"):
    d=Z[t]-Z["b4deu"]; h=lambda x:"%+.2f ±%.2f"%(100*x.mean(),196*x.std()/len(x)**.5); print(t,"tru b4deu: wdl %+.4f pol %+.4f"%tuple(d[:,2:4].mean(0)),"| top1",h(d[:,4]),"| yen",h(d[Y,4]),"| con lai",h(d[~Y,4]))
