import sys,os,json,chess,types,torch; torch.cuda.set_per_process_memory_fraction(0.12)
D=os.path.expanduser("~/v5work/hs3/"); sys.path.insert(0,D+"chess_world_model_v5"); import tune_v5 as U
C=json.load(open(D+"pg.json")); b=chess.Board(); [b.push_uci(x) for x in C[8][1]]
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser("~/v5work/runs/v5_b3/ckpt_infer.pt"),ckpt_b=None,vl_batch=32,syzygy=None,compile=False,nodes=400,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
E=lambda:T.engine({**U.BASE,**K})
# chuoi hoa: Ra7 Nd3! Qb1 Qh6 Qxd3 Qc1
line=["a1a7","b2d3","c1b1","f8h6","b1d3","h6c1"]; B=[b.copy()]
for m in line: x=B[-1].copy(); x.push_uci(m); B.append(x)
for N in (400,3000):
    r=E().search_many(B[1:],nodes=N)
    for i,z in enumerate(r):
        nx=line[i+1] if i+1<len(line) else None; tot=sum(z.visits.values()); w=B[i+1].turn; f=lambda q:q if w else 1-q
        print(N,"sau",line[i],"| tho",round(f(z.root_v_raw),3),"search",round(f(z.root_q),3),"(goc Trang)| chon",z.move.uci(),"| nuoc dung",nx,"luot",round(z.visits.get(nx,0)/tot,4) if nx else "",flush=True)
import time
for N in (20000,60000,150000):
    t=time.time(); r=E().search_many([b],nodes=N)[0]; print("GOC",N,r.move.uci(),round(r.root_q,3),sorted(r.visits.items(),key=lambda t:-t[1])[:4],f"{time.time()-t:.0f}s",flush=True)
print("HET")
