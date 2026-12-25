import sys,os,json,chess,types,torch,time; torch.cuda.set_per_process_memory_fraction(0.12)
W=os.path.expanduser("~/v5work/"); D=W+"hs3/"; sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
M=json.load(open(D+"jpall.json")); T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=int(sys.argv[3]),syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
def at(p): b=chess.Board(); [b.push_uci(m) for m in M[:p]]; return b
# (nuoc, ponder truoc do, node moi) theo log
L=[(17,12096,26304),(18,9970,14367),(19,25685,22244),(20,20096,33280)]; mode=sys.argv[1]; kp=float(sys.argv[2])
e=T.engine({**U.BASE,**K,"keep":kp}); e.contempt=.1; e.pool.set_contempt(.1)
for n,po,ne in L:
    p=2*n-1; b=at(p)
    if mode=="log": e.search(at(p-1),movetime=60,nodes=po,ponder=True)
    else: e.pool=T.engine({**U.BASE,**K}).pool
    r=e.search(b,nodes=ne); v=sorted(r.visits.items(),key=lambda t:-t[1])[:3]
    print("KQ",mode,"keep",kp,"vl",sys.argv[3],f"{n}{b.san(r.move)} {r.root_q:.3f} giu {r.stats.reused} |"," ".join(f"{b.san(chess.Move.from_uci(m))}:{c}" for m,c in v),flush=True)
print("HET")
