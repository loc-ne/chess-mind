import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho_v.py").read().split('if sys.argv[1]=="chon"')[0])
torch.cuda.set_per_process_memory_fraction(.2); v=np.load(W+"val.npy",mmap_mode="r")[:100000]; raw=np.asarray(v).view(np.uint8).reshape(100000,-1).copy(); Z={}
for t in ("nhan","v2"): m,c=nap(W+f"runs_than/kho_{t}/ckpt_infer.pt"); Z[t]=chay(m,c,raw,True)
g=torch.tanh(100*m.loop_gate.data); print("cong vong 2: |g| tb %.3f max %.3f"%(g.abs().mean(),g.abs().max())); d=Z["v2"]-Z["nhan"]; print("co vong 2 tru moc: wdl %+.4f ±%.4f pol %+.4f top1 %+.2f ±%.2f"%(d[:,2].mean(),1.96*d[:,2].std()/len(d)**.5,d[:,3].mean(),100*d[:,4].mean(),196*d[:,4].std()/len(d)**.5))
