import json,os,sys; W=os.path.expanduser("~/v5work/"); a=json.load(open(W+"runs/v5_b3/plan.json")); c=list(a["cmd"]); s=lambda k,v: c.__setitem__(c.index(k)+1,v)
data=sys.argv[1] if len(sys.argv)>1 else None
s("--name","v5_b4"); s("--init-from",W+"runs/v5_b3/ckpt_latest.pt"); assert "use_soft_policy=1" in c; c+=["--flag","use_future_head=0","--flag","use_multimove_head=0","--flag","use_concepts_head=0","--w-mirror-cons","0","--data-seed","92","--seed","2"]
if data: c+=["--subtle",data]
d=W+"runs/v5_b4"; os.makedirs(d,exist_ok=True); assert not os.path.exists(d+"/plan.json"); a["cmd"]=c; json.dump(a,open(d+"/plan.json","w"),indent=1,ensure_ascii=False); print(" ".join(c))
