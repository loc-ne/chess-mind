"""thay.py kiem | gan : chay BT4 (onnx -> torch) tren GPU; kiem = doi chieu lc0 that; gan = ghi nhan BT4 vao data"""
import sys,os; MODE=sys.argv[1]; NET=sys.argv[2] if len(sys.argv)>2 else "BT4"; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none"]; exec(open(W+"hs3/kho.py").read().split('if sys.argv[1]=="chon"')[0])
sys.path.append(W+"hs3/pk"); sys.path.insert(0,os.path.expanduser("~/thu_than/chess_world_model_v5/scripts")); torch.cuda.set_per_process_memory_fraction(.3)
import types
for _n in ('torchvision','torchvision.ops','torchvision.ops.roi_align','torchvision.ops.roi_pool'):
    _m=types.ModuleType(_n); _m.__getattr__=lambda k:(_ for _ in ()).throw(AttributeError(k)) if k.startswith('__') else (lambda *a,**q:None); sys.modules[_n]=_m
sys.modules['torchvision'].ops=sys.modules['torchvision.ops']
import onnx,pickle; from onnx2torch import convert; import build_t80_v5 as BT; from chess_v5.action_space import ACTION_SRC,ACTION_DST,ACTION_PROMO
g=onnx.load(W+f"hs3/{NET}.onnx"); outs=[o.name for o in g.graph.output]; log("out",outs,sorted({n.op_type for n in g.graph.node})); net=convert(g).to(dev).eval(); log("chuyen xong"); cfg=V5Config(**torch.load(W+"runs/v5_b3/ckpt_infer.pt",map_location="cpu",weights_only=False)["cfg"])
sm=lambda n:n.replace("q","q")
ix={u:i for i,u in enumerate(BT._leela_moves())}; nm=lambda s:"abcdefgh"[s%8]+str(s//8+1); P0=torch.tensor([ix[nm(s)+nm(d)+{0:"",1:"",2:"b",3:"r"}[p]] for s,d,p in zip(ACTION_SRC.tolist(),ACTION_DST.tolist(),ACTION_PROMO.tolist())],device=dev); PQ=torch.tensor([ix.get(nm(s)+nm(d)+"q",-1) if p==0 else -1 for s,d,p in zip(ACTION_SRC.tolist(),ACTION_DST.tolist(),ACTION_PROMO.tolist())],device=dev)
def planes(x,b):
    B=len(x); X=torch.zeros(B,112,64,device=dev); H=torch.cat([b["board"][:,None],b["hist_boards"]],1).long()
    oh=F.one_hot(H,13)[...,1:].permute(0,1,3,2).float()                     # B,8,12,64
    X.view(B,112,64)[:,:104].view(B,8,13,64)[:,:,:12]=oh; X[:,:104].view(B,8,13,64)[:,:,12]=b["rep_bits"][:,:,None]
    f=b["flags"].int()
    for k,bit in ((104,1),(105,0),(106,3),(107,2)): X[:,k]=((f>>bit)&1).float()[:,None]
    X[:,109]=x[:,OFF].float()[:,None]; X[:,111]=1.; return X.view(B,112,8,8)
from chess_v5.t80 import _REC_OFF; OFF=_REC_OFF["r50"]
@torch.no_grad()
def day(raw):
    x=torch.from_numpy(raw).to(dev); b=attach_rust_features(unpack_ctx(x,q_mix=1.),cfg)
    with torch.autocast("cuda",torch.bfloat16): o=net(planes(x,b))
    o=dict(zip(outs,o)); w=o["/output/wdl"].float(); l=o["/output/policy"].float(); M=int(b["move_mask"].any(0).nonzero().max())+1; k=b["move_mask"][:,:M].bool(); a=b["move_aid"][:,:M].long().clamp(0,1857); s,d=b["move_src"][:,:M].long().clamp(0,63),b["move_dst"][:,:M].long().clamp(0,63); pc=b["board"].long().gather(1,s)
    j=torch.where((pc==1)&(d>=56)&(PQ[a]>=0),PQ[a],P0[a]); kc=(pc==6)&(s==4); j=torch.where(kc&(d==6),torch.full_like(j,ix["e1h1"]),torch.where(kc&(d==2),torch.full_like(j,ix["e1a1"]),j)); p=F.softmax(l.gather(1,j).masked_fill(~k,-1e9),-1); return b,w,p,a,k
if MODE=="kiem":
    rows,B,_=pickle.load(open(W+"rs/val4k.pkl","rb")); z=np.load(W+f"rs/lc0_{'bt4' if NET=='BT4' else 't1_512'}.npz"); n=len(z["W"]); raw=rows[:n].copy().view(np.uint8).reshape(n,-1); A=[day(raw[i:i+500]) for i in range(0,n,500)]; w=torch.cat([a[1] for a in A]).cpu().numpy(); print("tong wdl",w.sum(1)[:3]); ok=~np.isnan(z["W"]).any(1); e=np.abs(w-z["W"])[ok]; print(NET,n,"lech WDL voi lc0: tb %.4f p95 %.4f"%(e.mean(),np.quantile(e,.95))); t1=np.concatenate([a[3].gather(1,a[2].argmax(1,keepdim=True))[:,0].cpu().numpy() for a in A]); print("top1 voi nhan T80 %.4f"%(t1==rows["aids"][:n,0]).mean())
    r=np.load(W+"data_deu/train_0000.npy",mmap_mode="r")[:16384]; r=np.asarray(r).view(np.uint8).reshape(len(r),-1).copy(); day(r[:1024]); torch.cuda.synchronize(); t=time.time(); [day(r[i:i+1024]) for i in range(0,16384,1024)]; torch.cuda.synchronize(); print("toc do %.0f the/s"%(16384/(time.time()-t)))
if MODE=="gan":
    src=np.load(W+"data_deu/train_0000.npy"); raw=src.view(np.uint8).reshape(len(src),-1); O={t:src.copy() for t in ("thay","tron")}; BS=2048; hop=0; q0=[];q1=[]
    for i in range(0,len(raw),BS):
        b,w,p,a,k=day(raw[i:i+BS]); B=len(w); D=torch.zeros(B,1858,device=dev).scatter_add_(1,a,p*k); T8=torch.zeros(B,1858,device=dev).scatter_add_(1,b["aids"].clamp(min=0),b["pi"]*(b["aids"]>=0)); hop+=(D.argmax(1)==b["aids"][:,0]).sum().item(); r=src[i:i+BS]
        for t,m_ in (("thay",1.),("tron",.5)):
            v,x=(m_*D+(1-m_)*T8).topk(24,1); v=v/v.sum(1,keepdim=True); v=(v*65535).round(); x=torch.where(v>0,x,torch.full_like(x,-1)); o=O[t][i:i+BS]; o["probs"]=v.cpu().numpy().astype(np.uint16); o["aids"]=x.cpu().numpy().astype(np.int16); o["n"]=(v>0).sum(1).cpu().numpy(); w_=w.cpu().numpy(); o["q"]=m_*(w_[:,0]-w_[:,2])+(1-m_)*r["q"]; o["d"]=m_*w_[:,1]+(1-m_)*r["d"]
        if i//BS in (20,200,500): log(i+B,"the, BT4 trung nuoc T80 %.4f"%(hop/(i+B)),"|dq| %.4f"%np.abs(O["thay"]["q"][:i+B].astype(float)-src["q"][:i+B]).mean())
    for t in O: os.makedirs(W+"data_"+t,exist_ok=True); np.save(W+f"data_{t}/train_0000.npy",O[t])
    log("ghi xong",len(src),"trung nuoc %.4f"%(hop/len(src)))
log("HET")
