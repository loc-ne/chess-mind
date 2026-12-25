import os; D=os.path.expanduser("~/thu_vong2/chess_world_model_v5/chess_v5/")
def v(f,*ps):
    s=open(D+f).read()
    for a,b in ps: assert s.count(a)==1,(f,a,s.count(a)); s=s.replace(a,b)
    open(D+f,"w").write(s)
v("config.py",("    use_intent: bool = False\n","    use_intent: bool = False\n    loop_from: int = -1\n"))
v("model.py",("        self.out_norm = RMSNorm(D)\n","        self.out_norm = RMSNorm(D)\n        self.loop_gate = nn.Parameter(torch.zeros(1, 1, D)) if cfg.loop_from >= 0 else None\n        self.loop_emb = nn.Parameter(torch.zeros(1, 1, D)) if cfg.loop_from >= 0 else None\n"),
 ("        z_out = self.out_norm(z)\n","""        if self.loop_gate is not None:      # vong 2: chay lai cac tang loop_from..cuoi, cong 0 => luc dau y het
            h = z + (100.0 * self.loop_emb).to(z.dtype)
            for li in range(self.cfg.loop_from, len(self.blocks)):
                h, v1 = self.blocks[li](h, bias_all[li], v1)
            z = z + torch.tanh(100.0 * self.loop_gate).to(z.dtype) * (h - z)
        z_out = self.out_norm(z)
"""))
