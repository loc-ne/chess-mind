import sys,os; W=os.path.expanduser("~/v5work/"); sys.argv=["x","none","BT4"]; exec(open(W+"hs3/thay.py").read().split('if MODE=="kiem"')[0])
torch.cuda.set_per_process_memory_fraction(.2); N=50000; v=np.load(W+"val.npy",mmap_mode="r")[100000:100000+N]; v=np.asarray(v); raw=v.view(np.uint8).reshape(N,-1).copy(); RT=W+"runs_than/kho_%s/ckpt_infer.pt"; PT={"b3":W+"runs/v5_b3/ckpt_infer.pt","b2":W+"rs/m/v5_b2_infer.pt","main":W+"rs/m/best_infer_cu.pt","deu":RT%"deu","nhan":RT%"nhan","tron":RT%"tron","thay":RT%"thay"}; MD={}
for k,p in PT.items():
    try: MD[k]=nap(p)
    except Exception as e: log("bo",k,str(e)[:120])
def soup(ks):
    m=copy.deepcopy(MD[ks[0]][0]); s=[dict(MD[k][0].named_parameters()) for k in ks]
    with torch.no_grad():
        for n,p in m.named_parameters(): p.copy_(sum(x[n] for x in s)/len(ks))
    return m,MD[ks[0]][1]
import copy; MD["SUP b3+nhan+tron"]=soup(["b3","nhan","tron"]); MD["SUP b3+nhan+tron+thay"]=soup(["b3","nhan","tron","thay"]); K=list(MD); C=[];A={k:[] for k in K+["GOP b3+b2","GOP b3+main","GOP b3+b2+main","GOP b3+thay","BT4","GOP b3+BT4"]}; T3=[]; X=[]
with torch.no_grad():
    for i in range(0,N,1000):
        b,w,p,a,k=day(raw[i:i+1000]); B=len(w); y=b["aids"][:,0]; L={}
        for t in K:
            m,c=MD[t]
            with torch.autocast("cuda",torch.bfloat16): o=forward_model_from_batch(m,b,c,training=False,return_aux=False)
            L[t]=F.log_softmax(o["policy_logits"].float(),-1)
        L["BT4"]=torch.full((B,1858),1e-9,device=dev).scatter_add_(1,a,p*k).log(); g=lambda *z:sum(L[q] for q in z); L["GOP b3+b2"]=g("b3","b2"); L["GOP b3+main"]=g("b3","main"); L["GOP b3+b2+main"]=g("b3","b2","main"); L["GOP b3+thay"]=g("b3","thay"); L["GOP b3+BT4"]=g("b3","BT4")
        for t in A: A[t].append((L[t].argmax(1)==y).float().cpu())
        T3.append(torch.stack([(L["b3"].topk(n,1)[1]==y[:,None]).any(1).float() for n in (1,2,3,5)]+[(L["BT4"].topk(n,1)[1]==y[:,None]).any(1).float() for n in (1,2,3,5)],1).cpu())
        P=torch.zeros(B,1858,device=dev).scatter_add_(1,b["aids"].clamp(min=0),b["pi"]*(b["aids"]>=0)); pb=P.gather(1,L["b3"].argmax(1,keepdim=True))[:,0]; pt=P.gather(1,L["BT4"].argmax(1,keepdim=True))[:,0]; f=b["move_feats"][:,:a.shape[1]]; hit=(a==y[:,None])&k; j=hit.float().argmax(1); fy=f[torch.arange(B,device=dev),j]
        X.append(torch.stack([b["pi"][:,0],b["pi"][:,1],1-fy[:,6],fy[:,17],fy[:,:6].argmax(1).float(),fy[:,30],(b["board"]>0).sum(1).float(),k.sum(1).float(),b["win_prob"],pb,pt,b["check"].float()],1).cpu())
A={t:torch.cat(x) for t,x in A.items()}; X=torch.cat(X); T3=torch.cat(T3).mean(0); b3=A["b3"]; bt=A["BT4"]
for t,x in A.items(): e=x-b3; print(f"{t:24s} top1 {100*x.mean():.2f} ({100*e.mean():+.2f} ±{196*e.std()/N**.5:.2f})")
print("b3 top1/2/3/5",[round(100*z,1) for z in T3[:4].tolist()],"BT4",[round(100*z,1) for z in T3[4:].tolist()]); print("ca hai dung %.3f | chi BT4 dung %.3f | chi b3 dung %.3f | ca hai sai %.3f"%((b3*bt).mean(),((1-b3)*bt).mean(),(b3*(1-bt)).mean(),((1-b3)*(1-bt)).mean()))
s=b3==0; r=X[s,9]/X[s,0]; print("khi b3 sai: nuoc no chon duoc Leela cho >=80%% nuoc nhat: %.3f | >=50%%: %.3f | <10%%: %.3f"%((r>=.8).float().mean(),(r>=.5).float().mean(),(r<.1).float().mean()))
gap=X[:,0]-X[:,1]; tot=(bt-b3).mean()
def nh(t,i): print(f"  {t:26s} {100*i.float().mean():5.1f}% the | b3 {100*b3[i].mean():.1f} BT4 {100*bt[i].mean():.1f} | cach {100*(bt[i]-b3[i]).mean():+.1f} | gop {100*(bt-b3)[i].sum()/N/tot:.0f}% khoang cach")
for t,i in {"hai nuoc dau sat nhau <.1":gap<.1,"gap .1-.3":(gap>=.1)&(gap<.3),"gap .3-.6":(gap>=.3)&(gap<.6),"gap >.6 (ro rang)":gap>=.6,"an quan":X[:,2]>0,"chieu":X[:,3]>0,"nuoc yen":(X[:,2]==0)&(X[:,3]==0),"thi quan (SEE<0)":X[:,5]<0,"tot":X[:,4]==0,"ma":X[:,4]==1,"tuong":X[:,4]==2,"xe":X[:,4]==3,"hau":X[:,4]==4,"vua":X[:,4]==5,">=26 quan":X[:,6]>=26,"16-25 quan":(X[:,6]>=16)&(X[:,6]<26),"8-15 quan":(X[:,6]>=8)&(X[:,6]<16),"<8 quan":X[:,6]<8,"can bang":(X[:,8]-.5).abs()<.1,"lech han":(X[:,8]-.5).abs()>.35}.items(): nh(t,i)
log("HET")
