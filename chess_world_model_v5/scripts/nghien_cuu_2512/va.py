import os; D=os.path.expanduser("~/thu_vong/chess_world_model_v5/chess_v5/")
def v(f,*ps):
    s=open(D+f).read()
    for a,b in ps: assert s.count(a)==1,(f,a,s.count(a)); s=s.replace(a,b)
    open(D+f,"w").write(s)
v("config.py",("    use_intent: bool = False\n","    use_intent: bool = False\n    n_loops: int = 1\n"),("return self.n_sq_layers / float(self.l_base)","return self.n_sq_layers * self.n_loops / float(self.l_base)"))
v("model.py",("        self.out_norm = RMSNorm(D)\n","        self.out_norm = RMSNorm(D)\n        self.loop_emb = nn.Parameter(torch.zeros(cfg.n_loops, 1, D)) if cfg.n_loops > 1 else None\n"),
 ("        for li, blk in enumerate(self.blocks):\n","        NL = len(self.blocks)\n        for ii in range(NL * self.cfg.n_loops):\n            li = ii % NL\n            blk = self.blocks[li]\n            if ii > 0 and li == 0:\n                z = z + self.loop_emb[ii // NL].to(z.dtype)\n"),
 ("and li == self.threat_layer_idx:","and ii == NL * (self.cfg.n_loops - 1) + self.threat_layer_idx:"))
