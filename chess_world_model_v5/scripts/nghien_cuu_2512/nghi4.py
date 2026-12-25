import sys,os,pickle,time,numpy as np,torch; torch.cuda.set_per_process_memory_fraction(.08)
W=os.path.expanduser("~/v5work/"); sys.path.insert(0,W+"hs4/chess_world_model_v5"); from search_v5 import PUCTv5; from chess_v5.action_space import MOVE_TO_ACTION_ID as MA
rows,B,_=pickle.load(open(W+"rs/val4k.pkl","rb")); y=rows["aids"][:,0].astype(int); N=int(sys.argv[2]); B=B[:N]; y=y[:N]
def aid(b,m):
    f=(lambda s:s) if b.turn else (lambda s:s^56); return MA[(f(m.from_square),f(m.to_square),{None:0,5:0,2:1,3:2,4:3}[m.promotion])]
z=np.load(W+"rs/lc0_bt4.npz"); import chess
n2=N; bt=[]
for b,u in zip(B[:n2],z["uci"][:n2]):
    m=chess.Move.from_uci(u)
    if b.king(b.turn)==m.from_square and b.piece_at(m.to_square)==chess.Piece(4,b.turn): m=chess.Move(m.from_square,m.from_square+(2 if m.to_square>m.from_square else -2))
    bt.append(aid(b,m))
print("BT4 1 lan: top1 %.4f (n %d)"%((np.array(bt)==y[:n2]).mean(),n2),flush=True); base=None
for n in map(int,sys.argv[1].split(",")):
    t=time.time(); e=PUCTv5(W+"runs/v5_b3/ckpt_infer.pt",vl_batch=int(sys.argv[3]),c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6,vloss=float(sys.argv[4])); r=[]
    for i in range(0,N,100): r+=e.search_many(B[i:i+100],nodes=n)
    a=np.array([aid(b,x.move) for b,x in zip(B,r)]); ok=(a==y).astype(float); base=ok if base is None else base; d=ok-base; print(f"b3 nghi {n:4d} lan vl {sys.argv[3]} vloss {sys.argv[4]}: top1 {ok.mean():.4f} ({100*d.mean():+.1f} ±{196*d.std()/N**.5:.1f}) | tren {n2} the cua BT4: {ok[:n2].mean():.4f} | trung nuoc BT4 {np.mean(a[:n2]==np.array(bt)):.4f} | lo tb {np.mean([x["nodes"]/max(1,x["batches"]) if "batches" in x else -1 for x in e.pool.results()]):.1f} va cham {np.mean([x.get("collisions",-1) for x in e.pool.results()]):.0f} | {time.time()-t:.0f}s",flush=True)
print("HET")
