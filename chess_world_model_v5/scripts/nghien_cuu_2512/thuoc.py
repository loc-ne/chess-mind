import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
torch.cuda.set_per_process_memory_fraction(.08); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); N=60000; v=np.load(W+"val.npy",mmap_mode="r"); t=np.load(W+"data_deu/train_0000.npy",mmap_mode="r"); rg=np.random.default_rng(5); R={}
for k,x in (("DA HOC",t),("CHUA THAY",v)):
    x=np.asarray(x[np.sort(rg.choice(len(x),N,replace=False))]); raw=x.view(np.uint8).reshape(N,-1); o=chay(m,cfg,raw,True); q=torch.from_numpy(raw.copy()); H=[]
    for i in range(0,N,10000): b=unpack_ctx(q[i:i+10000],q_mix=.7); H.append(torch.stack([-(b["wdl"]*b["wdl"].clamp_min(1e-9).log()).sum(-1),-(b["pi"]*b["pi"].clamp_min(1e-9).log()).sum(-1)],1).numpy())
    H=np.concatenate(H); kw,kp=o[:,2]-H[:,0],o[:,3]-H[:,1]; e=lambda z:"%.4f ±%.4f"%(z.mean(),1.96*z.std()/N**.5); print(k,"| lech so voi san: wdl",e(kw),"| policy",e(kp),"| top1",e(o[:,4]),"| |v-q|",e(np.abs(o[:,0]-o[:,1])))
