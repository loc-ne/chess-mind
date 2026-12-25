"""A = b3 + BT4 cham policy/value (goc | het), B = b3. Cung so node, cay moi. oc.py ten kieu N so_cap off HHMM(UTC)"""
import sys,os,types,time,json,random; name,KIEU,N,G,off,HET=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
W=os.path.expanduser("~/v5work/"); sys.argv=["x","none","BT4"]; exec(open(W+"hs3/thay.py").read().split('if MODE=="kiem"')[0])
for k in [k for k in sys.modules if k in("search_v5","tune_v5")]: del sys.modules[k]
sys.path.insert(0,W+"hs4/chess_world_model_v5"); import chess,tune_v5 as U; from chess_v5.t80 import REC_CTX,pack_nibble_boards; torch.cuda.set_per_process_memory_fraction(.15)
T=U.Tuner(types.SimpleNamespace(ckpt=W+"runs/v5_b3/ckpt_infer.pt",ckpt_b=None,vl_batch=8,syzygy=None,compile=False,nodes=N,games=2)); K=dict(c_puct=.5,light=3.5,forget=8.,reflex=5.,anchor=3.,root_c=.6,vloss=.1); A,B=T.engine({**U.BASE,**K}),T.engine({**U.BASE,**K}); assert A is not B; g0=A.launch; ST={"goc":False,"hmc":None,"n":0,"doi":0.}
def launch(d,st):
    r=list(g0(d,st)); first=ST["goc"]; ST["goc"]=False; ST["r"]=0 if first else ST.get("r",0)+1
    if KIEU!="het" and ST["r"]>(0 if KIEU=="goc" else int(KIEU[3:])//8): return tuple(r)
    n=len(d["board"]); x=np.zeros(n,REC_CTX); x["board"]=pack_nibble_boards(np.asarray(d["board"])); x["hist"]=pack_nibble_boards(np.asarray(d["hist"])); x["flags"]=d["flags"]; x["ep"]=d["ep"]; x["rep"]=d["rep"]; x["nhist"]=d["nhist"]
    if first: assert n==len(ST["hmc"]); x["r50"]=ST["hmc"]
    b,w,p,a,k=day(x.view(np.uint8).reshape(n,-1)); D=torch.zeros(n,1858,device=dev).scatter_add_(1,a,p*k); ai=torch.from_numpy(np.asarray(d["aids"])).to(dev).long(); P=D.gather(1,ai.clamp(min=0))*(ai>=0); P=P/P.sum(1,keepdim=True).clamp(min=1e-9)
    ST["n"]+=n; ST["doi"]+=(P.argmax(1)!=r[1].argmax(1)).sum().item(); r[1]=P.to(r[1].dtype); r[0]=(w[:,0]+.5*w[:,1]).to(r[0].dtype); r[3]=w[:,1].to(r[3].dtype); return tuple(r)
A.launch=launch; O=list(T.openings); random.Random(7).shuffle(O); O=O[off:off+G]; n=2*len(O); bs=[chess.Board(O[g//2]) for g in range(n)]; res=[None]*n; t0=last=time.time()
def rep(t=""):
    c=[k for k in range(len(O)) if res[2*k] is not None and res[2*k+1] is not None]
    if c: y=[(res[2*k]+res[2*k+1])/2 for k in c]; z=[x for k in c for x in res[2*k:2*k+2]]; print(f"{t}{name} BT4 {KIEU} vs b3, {N} node | {len(c)}/{len(O)} cap: +{z.count(1.)} ={z.count(.5)} -{z.count(0.)} diem {np.mean(y):.4f} ±{1.96*np.std(y)/len(y)**.5:.4f} | BT4 doi nuoc dau {ST['doi']/max(1,ST['n']):.2f} | {(time.time()-t0)/60:.1f}p",flush=True)
while any(r is None for r in res) and time.strftime("%H%M")<HET:
    for a in (True,False):
        I=[g for g in range(n) if res[g] is None and ((bs[g].turn==chess.WHITE)==(g%2==0))==a]
        if not I: continue
        e=A if a else B; e.set_focus(3.,.6); e.set_reflex(5.); q=[bs[g] for g in I]; ST["goc"]=True; ST["hmc"]=np.array([b.halfmove_clock for b in q if e._root_special(b,0,U.SearchStats() if hasattr(U,"SearchStats") else sys.modules["search_v5"].SearchStats()) is None]) if a else None
        for g,x in zip(I,e.search_many(q,nodes=N)):
            b=bs[g]; b.push(x.move); o=b.outcome(claim_draw=False)
            if o is None and (b.is_repetition(3) or b.halfmove_clock>=100 or len(b.move_stack)>=300): res[g]=.5
            elif o is not None: res[g]=.5 if o.winner is None else float((o.winner==chess.WHITE)==(g%2==0))
    if time.time()-last>30: last=time.time(); rep()
rep("XONG "); json.dump(res,open(W+f"rs/oc_{name}.json","w")); print("XONG")
