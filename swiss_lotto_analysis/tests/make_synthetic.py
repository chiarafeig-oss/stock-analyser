"""SYNTHETIC draws for testing the code only - never a source of findings.
usage: make_synthetic.py OUT.csv [fair|bias|markov] [seed]"""
import sys
import numpy as np, pandas as pd
out, kind, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
r = np.random.default_rng(seed)
d = pd.date_range("2013-01-12", "2026-12-23"); d = d[d.dayofweek.isin([2, 5])]
rows, prev = [], []
for t in d:
    w = np.ones(42)
    if kind == "bias": w[[6, 22]] = 1.35
    if kind == "markov" and prev: w[np.array(prev) - 1] = 1.5
    s = sorted(r.choice(42, 6, replace=False, p=w / w.sum()) + 1); prev = s
    rows.append([t.date(), *s, r.integers(1, 7), f"SYNTHETIC-{kind}"])
pd.DataFrame(rows, columns=["date", *[f"n{i}" for i in range(1, 7)], "lucky", "source"]).to_csv(out, index=False)
print(kind, len(rows))
