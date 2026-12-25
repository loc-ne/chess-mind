"""A = 2.8N node, B = N node, ca hai cay moi, b3. thoi.py ten N so_cap off HHMM"""
import sys,os,types,time,json,random,numpy as np,chess,torch; torch.cuda.set_per_process_memory_fraction(0.15)
W=os.path.expanduser("~/v5work/"); sys.path.insert(0,W+"hs4/chess_world_model_v5"); import tune_v5 as U
name,N,G,off,HET=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=N,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6,vloss=.1)
A,B=T.engine({**U.BASE,**K}),T.engine({**U.BASE,**K}); O=list(T.openings); random.Random(7).shuffle(O); O=O[off:off+G]; n=2*len(O)
bs=[chess.Board(O[g//2]) for g in range(n)]; res=[None]*n; t0=last=time.time(); giu=[0,0]
def rep(t=""):
    c=[k for k in range(len(O)) if res[2*k] is not None and res[2*k+1] is not None]
    if c: y=[(res[2*k]+res[2*k+1])/2 for k in c]; z=[x for k in c for x in res[2*k:2*k+2]]; print(f"{t}{name} {int(2.8*N)} vs {N} node | {len(c)}/{len(O)} cap: +{z.count(1.)} ={z.count(.5)} -{z.count(0.)} diem {np.mean(y):.4f} ±{1.96*np.std(y)/len(y)**.5:.4f} | giu tb/nuoc A {giu[0]:.0f} B {giu[1]:.0f} | {(time.time()-t0)/60:.1f}p",flush=True)
while any(r is None for r in res) and time.strftime("%H%M")<HET:
    for a in (True,False):
        I=[g for g in range(n) if res[g] is None and ((bs[g].turn==chess.WHITE)==(g%2==0))==a]
        if not I: continue
        e=A if a else B
        e.set_focus(3.,.6); e.set_reflex(5.)   # hai ham nay xoa moi cay dang giu
        r=e.search_many([bs[g] for g in I],nodes=int(2.8*N) if a else N); giu[0 if a else 1]=r[0].stats.reused/len(I)
        for g,x in zip(I,r):
            b=bs[g]; b.push(x.move); o=b.outcome(claim_draw=False)
            if o is None and (b.is_repetition(3) or b.halfmove_clock>=100 or len(b.move_stack)>=300): res[g]=.5
            elif o is not None: res[g]=.5 if o.winner is None else float((o.winner==chess.WHITE)==(g%2==0))
    if time.time()-last>45: last=time.time(); rep()
rep("XONG "); json.dump(res,open(W+f"rs/thoi_{name}.json","w"))
