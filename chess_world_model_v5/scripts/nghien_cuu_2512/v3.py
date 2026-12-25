import os; R=os.path.expanduser("~/thu_vong3/chess_world_model_v5/")
def v(f,*ps):
    s=open(R+f).read()
    for a,b,n in ps: assert s.count(a)==n,(f,a,s.count(a)); s=s.replace(a,b)
    open(R+f,"w").write(s)
v("chess_v5/model.py",("range(NL * self.cfg.n_loops)","range(NL * self.n_run)",1),("NL * (self.cfg.n_loops - 1)","NL * (self.n_run - 1)",1),("        self.out_norm = RMSNorm(D)\n","        self.out_norm = RMSNorm(D)\n        self.n_run = cfg.n_loops        # so vong chay that (1 = nhanh, n_loops = nghi sau)\n",1))
v("train_v5.py",("        for _acc in range(grad_accum):\n","        for _acc in range(grad_accum):\n            model.n_run = 1 if (step * 2654435761 >> 7) % 2 else cfg.n_loops        # nua so buoc chay 1 vong\n",1))
