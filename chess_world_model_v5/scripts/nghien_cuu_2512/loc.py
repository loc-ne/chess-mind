"""Loc 'nuoc yen b3 chon sai that': nuoc Leela chon la nuoc yen, b3 chon nuoc khac ma Leela cho < nua luot. Quet shard tu cuoi danh sach (khong trung data_deu)."""
import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
torch.cuda.set_per_process_memory_fraction(.5); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); m=torch.compile(m); fs=sorted(glob.glob(W+"data/train_*.npy")); r=np.random.default_rng(3); used=set(r.permutation(len(fs))[:40].tolist()); q=np.random.default_rng(8); L=[]; N=3276800
for k in q.permutation(len(fs)):
    if k in used: continue
    x=np.load(fs[k],mmap_mode="r"); w=x.dtype.itemsize; j=np.sort(q.choice(len(x),min(len(x),100000),replace=False)); L.append(np.asarray(x[j]).view(np.uint8).reshape(-1,w))
    if sum(map(len,L))>=N: break
R=np.concatenate(L)[:N]; dt=x.dtype; log("doc",R.shape); O=[]; t1=time.time()
with torch.no_grad():
    for i in range(0,N,4096):
        b=attach_rust_features(unpack_ctx(torch.from_numpy(R[i:i+4096]).to(dev),q_mix=1.0),cfg)
        with torch.autocast("cuda",torch.bfloat16): out=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
        a,p=b["aids"],b["pi"]; g=out["policy_logits"].float().argmax(-1); y=a[:,:1]; J=torch.arange(len(a),device=dev); f=b["move_feats"][J,((b["move_aid"]==y)&b["move_mask"].bool()).float().argmax(1)]
        yen=(f[:,6]>0)&(f[:,17]==0); pg=(p*(a==g[:,None])).sum(1); O.append(torch.stack([yen,g!=y[:,0],pg<.5*p[:,0]],1).cpu().numpy())
        if i==4096*40: log("toc do %.0f the/s"%(4096*41/(time.time()-t1)))
O=np.concatenate(O); va=np.flatnonzero(O.all(1)); log("yen %.3f sai %.3f sai that %.3f | va %.4f = %d | %.0f the/s"%(*O.mean(0),O.all(1).mean(),len(va),N/(time.time()-t1)))
D=np.load(W+"data_deu/train_0000.npy",mmap_mode="r"); D=np.asarray(D).view(np.uint8).reshape(-1,R.shape[1]); q.shuffle(va); nv=min(len(va),500000); T=1600000
for t,ix,du in (("va",nv,T-nv),("van",200000,200000)):
    Z=np.concatenate([D[:du],R[va[:ix]]])[q.permutation(du+ix)]; os.makedirs(W+"data_"+t,exist_ok=True); np.save(W+f"data_{t}/train_0000.npy",Z.reshape(-1).view(dt)); log(t,len(Z),"va",ix)
