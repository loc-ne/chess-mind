import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
from chess_v5.action_space import SQ_MIRROR
torch.cuda.set_per_process_memory_fraction(.12); m,cfg=nap(W+"runs/v5_b3/ckpt_infer.pt"); v=np.load(W+"val.npy",mmap_mode="r"); v=np.asarray(v[(np.asarray(v["flags"])&15)==0][:40000]); raw=v.view(np.uint8).reshape(len(v),-1); mi=torch.as_tensor(np.array(SQ_MIRROR),dtype=torch.long,device=dev); R=[]
def ra(b):
    with torch.autocast("cuda",torch.bfloat16): return forward_model_from_batch(m,attach_rust_features(b,cfg),cfg,training=False,return_aux=False)
with torch.no_grad():
    for i in range(0,len(raw),1000):
        b=unpack_ctx(torch.from_numpy(raw[i:i+1000].copy()).to(dev),q_mix=.7); o=ra(b); g=dict(b); g["board"]=b["board"][:,mi]; g["hist_boards"]=b["hist_boards"][:,:,mi]; g["ep"]=torch.where(b["ep"]<8,7-b["ep"],b["ep"]).to(b["ep"].dtype); o2=ra(g)
        w,w2=F.softmax(o["wdl_logits"].float(),-1),F.softmax(o2["wdl_logits"].float(),-1); V=m.value_head.expected_win_prob(o["value_logits"]); s=w[:,0]+.5*w[:,1]; s2=w2[:,0]+.5*w2[:,1]; q=b["win_prob"]; ce=lambda p:-(b["wdl"]*p.clamp_min(1e-9).log()).sum(-1)
        R.append(torch.stack([ce(w),ce(w2),ce((w+w2)/2),(s-q)**2,(V-q)**2,((s+V)/2-q)**2,((s+s2)/2-q)**2,(s-s2).abs()],1).cpu())
R=torch.cat(R); M=R.mean(0); print(f"n {len(R)} (the het quyen nhap thanh)"); print("ce_wdl: goc %.4f | lat guong %.4f | gop 2 %.4f"%tuple(M[:3])); print("sai so diem x1000: wdl %.3f | value head %.3f | gop wdl+value %.3f | gop guong %.3f | lech guong tb %.4f"%tuple((M[3:]*torch.tensor([1e3,1e3,1e3,1e3,1.])).tolist())); d=R[:,2]-R[:,0]; print("gop guong - goc %+.4f ±%.4f"%(d.mean(),1.96*d.std()/len(d)**.5)); log("HET")
