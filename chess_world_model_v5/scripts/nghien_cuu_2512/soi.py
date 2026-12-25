import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0].replace("~/thu_than/","~/thu_vong3/"))
torch.cuda.set_per_process_memory_fraction(.06); N=100000; v=np.load(W+"val.npy",mmap_mode="r")[:N]; v=np.asarray(v); raw=v.view(np.uint8).reshape(N,-1).copy(); a,ca=nap(W+"runs_than/vong_4x1/ckpt_infer.pt"); b,cb=nap(W+"runs_than/vong_4x3/ckpt_infer.pt"); a.n_run=1; b.n_run=3; Z={"1 vong":chay(a,ca,raw,True),"3 vong":chay(b,cb,raw,True)}
F_=[]
for i in range(0,N,5000):
    x=attach_rust_features(unpack_ctx(torch.from_numpy(raw[i:i+5000]).to(dev),q_mix=.7),cb); y=x["aids"][:,:1]; j=((x["move_aid"]==y)&x["move_mask"].bool()).float().argmax(1); f=x["move_feats"][torch.arange(len(j),device=dev),j]; s=x["win_prob"]; F_.append(torch.stack([f[:,6],f[:,17],(x["board"]>0).sum(1).float(),s,x["pi"][:,0]-x["pi"][:,1],f[:,30]],1).cpu().numpy())
X=np.concatenate(F_); d=Z["3 vong"]-Z["1 vong"]; print("tong: top1 %.2f -> %.2f"%(100*Z["1 vong"][:,4].mean(),100*Z["3 vong"][:,4].mean()))
for t,i in {"nuoc yen":(X[:,0]>0)&(X[:,1]==0),"an quan":X[:,0]==0,"chieu":X[:,1]>0,"thi quan":X[:,5]<0,">=26 quan":X[:,2]>=26,"16-25":(X[:,2]>=16)&(X[:,2]<26),"8-15":(X[:,2]>=8)&(X[:,2]<16),"<8":X[:,2]<8,"can bang":np.abs(X[:,3]-.5)<.1,"lech han":np.abs(X[:,3]-.5)>.35,"ro rang gap>.6":X[:,4]>.6,"sat nhau gap<.1":X[:,4]<.1}.items(): print(f"  {t:16s} {100*i.mean():5.1f}% | top1 {100*Z['1 vong'][i,4].mean():.1f} -> {100*Z['3 vong'][i,4].mean():.1f} ({100*d[i,4].mean():+.2f} ±{196*d[i,4].std()/i.sum()**.5:.2f}) | wdl {d[i,2].mean():+.4f} | gop {100*d[i,4].sum()/d[:,4].sum():.0f}%")
E0=b.loop_emb.data.clone(); b.loop_emb=torch.nn.Parameter(torch.cat([E0,E0[-1:].repeat(5,1,1)]))
for k in (2,3,4,5,8): b.n_run=k; z=chay(b,cb,raw[:40000],True); print(f"train 3 vong, chay {k} vong: wdl {z[:,2].mean():.4f} pol {z[:,3].mean():.4f} top1 {100*z[:,4].mean():.2f}")
log("HET")
