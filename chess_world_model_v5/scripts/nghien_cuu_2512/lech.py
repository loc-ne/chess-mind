import sys,os,json,chess,types,torch; torch.cuda.set_per_process_memory_fraction(0.15)
W=os.path.expanduser("~/v5work/"); D=W+"hs3/"; sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
M=json.load(open(D+"jpall.json")); ck,tag=sys.argv[1],sys.argv[2]
T=U.Tuner(types.SimpleNamespace(ckpt=ck,ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
def at(p): b=chess.Board(); [b.push_uci(m) for m in M[:p]]; return b
P=[31+2*i for i in range(6)] # Den nuoc 16..21
f=lambda b,r:f"{b.fullmove_number}{b.san(r.move)} {r.root_q:.2f}"
for N in (800,3000,12000):
    B=[at(p) for p in P]; r=T.engine({**U.BASE,**K}).search_many(B,nodes=N); print(tag,"moi",N," ".join(f(b,x) for b,x in zip(B,r)),flush=True)
# nhu bot: cay giu lai qua cac nuoc, tu nuoc 13
for N in (3000,8000):
    e=T.engine({**U.BASE,**K}); o=[]
    for p in range(25,42,2): b=at(p); r=e.search_many([b],nodes=N)[0]; o.append(f(b,r)+f"({r.stats.reused})")
    print(tag,"giu cay",N," ".join(o[3:]),flush=True)
print(tag,"VAN  "," ".join(f"{at(p).fullmove_number}{at(p).san(chess.Move.from_uci(M[p]))}" for p in P),flush=True)
