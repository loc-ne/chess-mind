import sys,os,types,chess,random,torch,numpy as np; torch.cuda.set_per_process_memory_fraction(.08)
W=os.path.expanduser("~/v5work/"); sys.path.insert(0,W+"hs3/chess_world_model_v5"); import tune_v5 as U
T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=800,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
O=list(T.openings)[:24]; A,B=T.engine({**U.BASE,**K}),T.engine({**U.BASE,**K}); bs=[chess.Board(o) for o in O]; pre=None
for ply in range(8):
    e=A if ply%2==0 else B; r=e.search_many(bs,nodes=800); g=[x["reused"] for x in e.pool.results()]
    # luot tham cua nuoc da di + tong
    print("ply",ply,"giu",int(np.median(g)),"tb",round(np.mean(g)),"max",max(g),"so 0:",sum(x==0 for x in g),"| ti le luot nuoc di",round(np.mean([x.visits.get(x.move.uci(),0)/max(1,sum(x.visits.values())) for x in r]),2),"| tong luot",round(np.mean([sum(x.visits.values()) for x in r])),flush=True)
    for b,x in zip(bs,r): b.push(x.move)
