import sys,os,json,chess,types,torch; torch.cuda.set_per_process_memory_fraction(0.1)
D=os.path.expanduser("~/v5work/hs3/"); sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
C=json.load(open(D+"pg.json")); B=[]
for f,u,m in C:
    b=chess.Board(); [b.push_uci(x) for x in u]; B.append(b)
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser("~/v5work/runs/v5_b3/ckpt_infer.pt"),ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6); R=[]
for t,x,N in (("combo",{},1600),("combo",{},6400),("dut",dict(haste=3.,haste_q=.3),1600),("dut",dict(haste=3.,haste_q=.3),6400),("bay",dict(trap=.2),3200),("scl",dict(scl=30.),3200),("combo",{},16000)):
    r=T.engine({**U.BASE,**K,**x}).search_many(B,nodes=N); R.append((t,N,[(z.move.uci(),round(float(z.root_q),3),round(float(z.root_v_raw),3)) for z in r])); json.dump(R,open(D+"pg_out.json","w"))
print("HET",flush=True)
