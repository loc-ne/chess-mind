import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
torch.cuda.set_per_process_memory_fraction(.08); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); v=np.load(W+"val.npy",mmap_mode="r")[:20000]; v=np.asarray(v).view(np.uint8).reshape(20000,-1); T=(1.,.9,.95,1.05,1.1,1.15,1.2); R=[]
with torch.no_grad():
    for i in range(0,20000,1000):
        b=attach_rust_features(unpack_ctx(torch.from_numpy(v[i:i+1000]).to(dev),q_mix=.7),cfg)
        with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=False,return_aux=False)
        l=o["policy_logits"].float(); k=b["move_mask"].bool(); L=torch.zeros_like(l,dtype=torch.bool); r=torch.arange(len(l),device=dev)[:,None].expand_as(k); L[r[k],b["move_aid"].long()[k]]=True; a=b["aids"]; f=lambda x:-(b["pi"]*F.log_softmax(x,-1).gather(1,a.clamp(min=0)).clamp(min=-40)*(a>=0)).sum(-1)
        R.append(torch.stack([f(l),(F.softmax(l,-1)*~L).sum(-1)]+[f((l/t).masked_fill(~L,-1e9)) for t in T],1).cpu())
R=torch.cat(R).mean(0); print("goc %.4f | khoi luong nuoc SAI LUAT %.4f | bo nuoc sai luat:"%(R[0],R[1])," ".join(f"T{t}:{x:.4f}" for t,x in zip(T,R[2:])))
