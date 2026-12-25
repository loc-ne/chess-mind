import sys,os,json,chess,types,torch; torch.cuda.set_per_process_memory_fraction(0.15)
W=os.path.expanduser("~/v5work/"); D=W+"hs3/"; sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
M=json.load(open(D+"jpall.json")); T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
def at(p): b=chess.Board(); [b.push_uci(m) for m in M[:p]]; return b
B=[at(31+2*i) for i in range(6)]
mode=sys.argv[1]
if mode=="moi":
    for N in (1600,6000):
        for c in (0.,.05,.1,.15):
            e=T.engine({**U.BASE,**K}); e.contempt=c; e.pool.set_contempt(c); r=e.search_many(B,nodes=N); print("contempt",c,N," ".join(f"{b.fullmove_number}{b.san(x.move)} {x.root_q:.2f}" for b,x in zip(B,r)),flush=True)
else:
    for c in (0.,.1):
        for N in (1500,4000):
            e=T.engine({**U.BASE,**K}); e.contempt=c; o=[]
            for p in range(29,42,2):
                if p>29: e.search(at(p-1),movetime=20,nodes=2*N,ponder=True)   # nghi trong luot dich
                b=at(p); x=e.search(b,nodes=N); o.append(f"{b.fullmove_number}{b.san(x.move)} {x.root_q:.2f}")
            print("NHU BOT contempt",c,N," ".join(o[1:]),flush=True)
print("HET")
