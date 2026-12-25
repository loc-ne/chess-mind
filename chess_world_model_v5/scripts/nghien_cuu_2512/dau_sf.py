"""b3 (k=v them vao combo) dau Stockfish gioi han node. dau_sf.py ten nodes_b3 nodes_sf so_cap HHMM off k=v ..."""
import sys,os,types,time,json,threading,numpy as np,chess,chess.engine
from concurrent.futures import ThreadPoolExecutor
D=os.path.expanduser("~/v5work/hs3/"); sys.path.insert(0,D+"chess_world_model_v5")
import torch; torch.cuda.set_per_process_memory_fraction(0.17)
import tune_v5 as U
name,N,M,G,HET,off=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]); X={k:float(v) for k,v in (z.split("=") for z in sys.argv[7:])}
ct=X.pop("contempt",0.); sh=X.pop("sharp",0.)
T=U.Tuner(types.SimpleNamespace(ckpt=os.path.expanduser("~/v5work/runs/v5_b3/ckpt_infer.pt"),ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=N,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6)
E=T.engine({**U.BASE,**K,**X}); E.contempt=ct
if ct or sh: E.pool.set_contempt(ct or 1e-9)
if sh: E.pool.set_sharp(sh)
import random; O=list(T.openings); random.Random(7).shuffle(O); O=O[off:off+G]; n=2*len(O)
bs=[chess.Board(O[g//2]) for g in range(n)]; w=[g%2==0 for g in range(n)]; res=[None]*n; t0=last=time.time(); loc=threading.local(); ES=[]
def sf(b):
    if not hasattr(loc,"e"): loc.e=chess.engine.SimpleEngine.popen_uci(os.path.expanduser("~/v5work/hs/stockfish_19")); loc.e.configure({"Hash":16,"Threads":1}); ES.append(loc.e)
    return loc.e.play(b,chess.engine.Limit(nodes=M),game=object()).move
P=ThreadPoolExecutor(4)
def rep(t=""):
    c=[k for k in range(len(O)) if res[2*k] is not None and res[2*k+1] is not None]; r=[x for x in res if x is not None]
    if not c: return
    y=[(res[2*k]+res[2*k+1])/2 for k in c]; z=[x for k in c for x in res[2*k:2*k+2]]
    print(f"{t}{name} {sys.argv[7:]} {N}n vs SF {M}n | {len(c)}/{len(O)} cap: +{z.count(1.)} ={z.count(.5)} -{z.count(0.)} diem {np.mean(y):.4f} ±{1.96*np.std(y)/len(y)**.5:.4f} | {(time.time()-t0)/60:.1f}p",flush=True)
while any(r is None for r in res) and time.strftime("%H%M")<HET:
    for me in (True,False):
        I=[g for g in range(n) if res[g] is None and ((bs[g].turn==chess.WHITE)==w[g])==me]
        if not I: continue
        ms=[r.move for r in E.search_many([bs[g] for g in I],nodes=N)] if me else list(P.map(sf,[bs[g] for g in I]))
        for g,m in zip(I,ms):
            b=bs[g]; b.push(m); o=b.outcome(claim_draw=False)
            if o is None and (b.is_repetition(3) or b.halfmove_clock>=100 or len(b.move_stack)>=300): res[g]=.5
            elif o is not None: res[g]=.5 if o.winner is None else float((o.winner==chess.WHITE)==w[g])
    if time.time()-last>60: last=time.time(); rep()
rep("XONG "); json.dump(dict(X=sys.argv[1:],res=res,ply=[len(b.move_stack) for b in bs]),open(os.path.expanduser(f"~/v5work/rs/sf_{name}.json"),"w")); [e.quit() for e in ES]
