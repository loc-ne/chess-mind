import sys,os,json,chess,types,torch,time; torch.cuda.set_per_process_memory_fraction(0.12)
D=os.path.expanduser("~/v5work/hs3/"); sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
C=json.load(open(D+"pg.json")); b=chess.Board(); [b.push_uci(x) for x in C[8][1]]; a=b.copy(); a.push_uci("a1a7"); q=b.copy(); q.push_uci("c1b1")
c=a.copy(); [c.push_uci(m) for m in ["b2d3","c1b1","f8h6","b1d3","h6c1"]]
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser("~/v5work/runs/v5_b3/ckpt_infer.pt"),ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6); GOC=dict(c_puct=1.75,light=0.,forget=0.,reflex=0.,anchor=1.,root_c=1.)
print("cot: nuoc chon | luot Qb1/Ra7 | diem Ra7, Qb1, the chieu vinh vien (dung = 0.5)",flush=True)
for t,x in (("combo",{}),("goc",GOC),("root_c1.6",dict(root_c=1.6)),("c.8 rc1",dict(c_puct=.8,root_c=1.)),("anchor1",dict(anchor=1.)),("anchor0.3",dict(anchor=.3)),("mem.5",dict(memory=.5)),("mem1",dict(memory=1.)),("mem1 k5",dict(memory=1.,mem_kappa=5.)),("mem1 k5 rc1.6",dict(memory=1.,mem_kappa=5.,root_c=1.6)),("duel.05 rc1.6",dict(duel=.05,root_c=1.6)),("cont.1",{})):
    e=T.engine({**U.BASE,**K,**x}); e.contempt=.1 if t=="cont.1" else 0.
    r=e.search_many([b,a,q,c],nodes=4000); v=r[0].visits
    print(f"{t:14s} {r[0].move.uci()} {r[0].root_q:.3f} | {v.get('c1b1',0)}/{v.get('a1a7',0)} | Ra7 {1-r[1].root_q:.3f} Qb1 {1-r[2].root_q:.3f} vv {r[3].root_q:.3f}",flush=True)
print("HET")
