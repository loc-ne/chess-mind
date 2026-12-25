import sys,os; W=os.path.expanduser("~/v5work/hs3/"); sys.path.append(W+"pk"); import onnx,numpy as np
for n in ("t1s","t1","BT4"):
    g=onnx.load(W+n+".onnx").graph; print(n,"%.1f M tham so"%(sum(int(np.prod(t.dims)) for t in g.initializer if t.data_type in (1,10,16))/1e6))
