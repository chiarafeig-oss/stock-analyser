"""How does the complete test battery behave on lotteries KNOWN to be fair?
usage: python calibrate.py N_HISTORIES SEED OUT.csv DRAWS.csv"""
import sys
import numpy as np, pandas as pd
from lotto import analysis as A, core, montecarlo as mc
N, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
real = core.load(sys.argv[4]); rng = np.random.default_rng(seed); ex = core.exact_draw_distributions()
sh = dict(exact=ex, null=mc.simulate(4000, len(real), ex[0]["sum"].cumsum().to_numpy(), 100, 999), scan=mc.simulate_scans(4000, real, 998)); rows = []
for i in range(N):
    d = real.copy(); d[core.COLS] = np.sort(rng.random((len(d), 42)).argpartition(6, 1)[:, :6] + 1, 1); d["lucky"] = rng.integers(1, 7, len(d))
    t = A.run(d, 4000, shared=sh)["tests"]
    rows.append(dict(raw_below_05=(t.p_value < .05).sum(), min_p=t.p_value.min(), holm=(t.p_holm < .05).sum(), bh=(t.p_BH < .05).sum()))
pd.DataFrame(rows).to_csv(out, index=False)
