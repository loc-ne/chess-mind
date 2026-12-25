import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
from chess_v5.losses import V5LossSuite
torch.cuda.set_per_process_memory_fraction(.15); c=torch.load(W+"runs/v5_b3/ckpt_latest.pt",map_location="cpu",weights_only=False); cfg=V5Config(**c["cfg"]); m=ChessModelV5(cfg); print(m.load_state_dict(c["model"],strict=False)); m.to(dev).train(); log(list(c.keys()))
P=[p for n,p in m.blocks.named_parameters() if p.dim()==2]; Z=dict(w_wdl=0.,w_val=0.,w_e=0.,w_q_nxt=0.,w_z=0.,w_f=0.,w_mlh=0.,w_soft=0.,use_surprise=False); D=V5LossSuite(); U={"policy":{}, "wdl":{"w_wdl":1.},"value":{"w_val":1.},"soft":{"w_soft":D.w_soft},"tuong_lai":{"w_e":D.w_e},"nuoc_ke":{"w_q_nxt":D.w_q_nxt},"khai_niem":{"w_z":D.w_z},"moves_left":{"w_mlh":D.w_mlh}}
raw=np.load(W+"data_deu/train_0000.npy",mmap_mode="r"); K=24; BS=384; S={k:0. for k in U}; E={k:[] for k in U}
for i in range(K):
    b=attach_rust_features(unpack_ctx(torch.from_numpy(np.asarray(raw[i*BS:(i+1)*BS]).view(np.uint8).reshape(BS,-1).copy()).to(dev),q_mix=.9),cfg)
    with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,cfg,training=True,return_aux=True)
    L={}
    for k,u in U.items(): L[k]=V5LossSuite(**{**Z,**u}).compute_leela_loss(o,b,900,1000)[0]
    for k in list(U)[1:]: L[k]=L[k]-L["policy"]
    for j,k in enumerate(U):
        g=torch.autograd.grad(L[k],P,retain_graph=j<len(U)-1,allow_unused=True); g=torch.cat([x.float().flatten() if x is not None else torch.zeros(p.numel(),device=dev) for x,p in zip(g,P)]); E[k].append(g.norm().item()); S[k]=S[k]+g/K
t=sum(np.mean(e) for e in E.values())
for k in U: print(f"{k:11s} luc keo moi batch {np.mean(E[k]):.4f} ({100*np.mean(E[k])/t:4.1f}%) | trung binh {S[k].norm():.4f} | cung huong voi wdl {F.cosine_similarity(S[k],S['wdl'],0):+.3f} policy {F.cosine_similarity(S[k],S['policy'],0):+.3f}")
log("HET")
