import sys,os,json,chess,types,torch,collections,numpy as np; torch.cuda.set_per_process_memory_fraction(0.15)
W=os.path.expanduser("~/v5work/"); D=W+"hs3/"; sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
C=json.load(open(D+"khop.json")); B=[]
for g,u,m,n in C: b=chess.Board(); [b.push_uci(x) for x in u]; B.append(b)
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser(sys.argv[1]),ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
out={}
for N in (300,1600):
    r=T.engine({**U.BASE,**K}).search_many(B,nodes=N); h=np.array([x.move.uci()==c[2] for x,c in zip(r,C)]); raw=np.array([x.raw_move is not None and x.raw_move.uci()==c[2] for x,c in zip(r,C)]); G=np.array([c[0] for c in C])
    print("KQ",sys.argv[2],N,"khop",h.mean().round(3),"policy tran",raw.mean().round(3)," ".join(f"{g}:{h[G==g].mean():.2f}" for g in dict.fromkeys(G)),flush=True); out[N]=h.tolist()
json.dump(out,open(D+f"khop_{sys.argv[2]}.json","w")); print("HET")
