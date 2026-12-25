import sys,os,json,chess,types,torch; torch.cuda.set_per_process_memory_fraction(0.1)
D=os.path.expanduser("~/v5work/hs3/"); sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
C=json.load(open(D+"pg.json")); b=chess.Board(); [b.push_uci(x) for x in C[8][1]]
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser("~/v5work/runs/v5_b3/ckpt_infer.pt"),ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
ms=[m for m in ("a1a2","a1e1","c1b1","c1e1","g3g2","a1a7","f3f4") if chess.Move.from_uci(m) in b.legal_moves]; B=[]
for m in ms: x=b.copy(); x.push_uci(m); B.append(x)
for N in (1600,8000): r=T.engine({**U.BASE,**K}).search_many(B,nodes=N); print(N,[(m,round(1-z.root_q,3),round(1-z.root_v_raw,3),z.pv[0]) for m,z in zip(ms,r)],flush=True)
r=T.engine({**U.BASE,**K}).search_many([b],nodes=8000)[0]; print("goc",sorted(r.visits.items(),key=lambda t:-t[1])[:8],r.root_q)
