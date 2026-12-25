import sys,os,json,time,types,pickle,threading,numpy as np,chess,chess.engine
from multiprocessing import get_context
from concurrent.futures import ThreadPoolExecutor
W=os.path.expanduser("~/v5work/"); sys.path.insert(0,W+"rs"); import dung_lai as DL
t0=time.time(); log=lambda *a:print(f"[{time.time()-t0:.0f}s]",*a,flush=True)
def main():
    v=np.load(W+"val.npy",mmap_mode="r"); ix=np.sort(np.random.default_rng(23).permutation(len(v))[:60000]); rows=np.asarray(v[ix]).view(DL.REC_CTX).reshape(-1)
    with get_context("fork").Pool(18) as p: x=p.map(DL.mot,list(rows),chunksize=400)
    B=[a for a,_ in x]; log("dung",len(B))
    sys.path.insert(0,W+"hs3/chess_world_model_v5"); [sys.modules.pop(m) for m in list(sys.modules) if m.startswith("chess_v5") and m!="chess_v5_rust"]
    import torch,torch.nn.functional as F,tune_v5 as U
    T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
    e=T.base; L=[]; g=e._run_model
    def run(*a,**k): r=g(*a,**k); L.append(F.softmax(r[0]["wdl_logits"].float(),-1).cpu().numpy()); return r
    e._run_model=run
    for i in range(0,len(B),512): e.evaluate(B[i:i+512])
    e._run_model=g; w=np.concatenate(L); w=w[:len(B)] if len(w)>=len(B) else w; assert len(w)==len(B),(len(w),len(B)); s=w[:,0]+.5*w[:,1]; q=(1+rows["q"].astype(float))/2
    np_=np.array([len(b.piece_map()) for b in B]); ok=(np_>=8)&np.array([b.legal_moves.count()>=3 for b in B]); log("cham tho; tuong quan",np.corrcoef(s,q)[0,1].round(4))
    A=np.flatnonzero(ok&(s>=.72)&(q<=.60)); Bn=np.flatnonzero(ok&(s>=.72)&(q>=.80)); log("ung vien tuong thang",len(A),"thang that",len(Bn),"tren tong s>=.72",int((ok&(s>=.72)).sum()))
    r=np.random.default_rng(1); A=r.permutation(A)[:260]; Bn=r.permutation(Bn)[:170]
    loc=threading.local(); ES=[]
    def sf(b,N,mv=None):
        if not hasattr(loc,"e"): loc.e=chess.engine.SimpleEngine.popen_uci(W+"hs/stockfish_19"); loc.e.configure({"Hash":128}); ES.append(loc.e)
        i=loc.e.analyse(b,chess.engine.Limit(nodes=N),game=object(),root_moves=[mv] if mv else None); return i["score"].white().score(mate_score=2000)
    P=ThreadPoolExecutor(18); ca=list(P.map(lambda i:sf(B[i],4000000),A)); cb=list(P.map(lambda i:sf(B[i],4000000),Bn))
    A2=[i for i,c in zip(A,ca) if abs(c)<=30][:150]; B2=[i for i,c in zip(Bn,cb) if c>=150][:150]; log("SF xac nhan: hoa",len(A2),"/",len(A),"| thang",len(B2),"/",len(Bn))
    pickle.dump((rows[A2],[B[i] for i in A2],rows[B2],[B[i] for i in B2]),open(W+"rs/tuongthang.pkl","wb"))
    X=[B[i] for i in A2]+[B[i] for i in B2]; na=len(A2); raw=s[list(A2)+list(B2)]
    def auc(z): a,b=z[:na],z[na:]; return float(np.mean((b[:,None]>a[None])+.5*(b[:,None]==a[None])))
    log(f"0 node: hoa {raw[:na].mean():.3f} thang {raw[na:].mean():.3f} AUC {auc(raw):.3f}"); R={}
    for N in (1600,):
        for t,x in (("combo",{}),("anchor1",dict(anchor=1.)),("anchor.3",dict(anchor=.3)),("mem.5",dict(memory=.5)),("mem1 k5",dict(memory=1.,mem_kappa=5.)),("mem1k5 a1",dict(memory=1.,mem_kappa=5.,anchor=1.)),("fog1",dict(fog=1.)),("rc1.6",dict(root_c=1.6)),("combo 6400",{"N":6400})):
            if time.strftime("%H%M")>="0727": break
            x=dict(x); n=x.pop("N",N); z=T.engine({**U.BASE,**K,**x}).search_many(X,nodes=n); Q=np.array([r.root_q for r in z]); R[t]=(Q,[r.move for r in z]); d=Q-R["combo"][0]; bt=[np.mean(d[na:][r_:=np.random.default_rng(k).integers(0,len(d)-na,len(d)-na)]) for k in range(1)]
            rg=np.random.default_rng(5); ds=[]
            for _ in range(400): i=rg.integers(0,na,na); j=na+rg.integers(0,len(Q)-na,len(Q)-na); ii=np.r_[i,j]; ds.append(auc(Q[ii])-auc(R["combo"][0][ii]))
            log(f"{t:11s} hoa {Q[:na].mean():.3f} thang {Q[na:].mean():.3f} AUC {auc(Q):.3f} (so combo {auc(Q)-auc(R['combo'][0]):+.3f} [{np.percentile(ds,2.5):+.3f}..{np.percentile(ds,97.5):+.3f}]) con tuong thang>=.7: {np.mean(Q[:na]>=.7):.2f}")
    # nuoc di o the thang that: con giu thang khong
    U_=sorted({(k,m.uci()) for t in R for k,m in enumerate(R[t][1]) if k>=na}); E=dict(zip(U_,P.map(lambda t:sf(X[t[0]],800000,chess.Move.from_uci(t[1])),U_)))
    for t in R: c=np.array([E[(k,R[t][1][k].uci())] for k in range(na,len(X))]); log(f"{t:11s} o the thang: di xong con >=+100: {np.mean(c>=100):.3f} | cp tb {np.clip(c,-600,600).mean():.0f}")
    [e.quit() for e in ES]; log("HET")
main()
