"""python tests/test_integrity.py - leakage and independent recount checks."""
import csv, sys; sys.path.insert(0, ".")
from collections import Counter
from itertools import combinations
import numpy as np
from lotto import core, models as m, montecarlo as mc

df = core.load("dataset/swiss_lotto_draws.csv"); _, X = core.matrices(df); T = 900
Z = X.copy(); r = np.random.default_rng(0)
for t in range(T, len(Z)): Z[t] = 0; Z[t, r.choice(42, 6, replace=False)] = 1       # scramble the future
A, B = m.panel(X, df.date)[0], m.panel(Z, df.date)[0]
assert np.array_equal(A[:T + 1], B[:T + 1]) and not np.array_equal(A[T + 1:], B[T + 1:]); print("features: no leakage")
for nm, (fn, grid) in m.STAT.items(): assert np.array_equal(fn(X, T, grid[0]), fn(Z, T, grid[0])), nm
mk, g = m.ml_specs(1, True)["Logistic regression"]
assert np.allclose(m.walk_ml(mk, g[0], A, X, T - 50, T), m.walk_ml(mk, g[0], B, Z, T - 50, T)); print("models: no leakage")

rows = [[int(r[f"n{i}"]) for i in range(1, 7)] for r in csv.DictReader(open("dataset/swiss_lotto_draws.csv"))]    # plain-Python recount
c = Counter(x for d in rows for x in d); pr = Counter(p for d in rows for p in combinations(sorted(d), 2)); n = len(rows)
chi = sum((c[k] - n / 7) ** 2 / (n / 7) for k in range(1, 43)) * 41 / 36
s = dict(zip(mc.STATS, mc.history_stats(core.matrices(df)[0].astype(np.int64), np.linspace(0, 1, 253), 100)))
assert abs(chi - s["chi2"]) < 1e-9 and max(c.values()) == s["max_count"] and max(pr.values()) == s["max_pair"]
rep = sum(len(set(a) & set(b)) for a, b in zip(rows, rows[1:])) / (n - 1); assert abs(rep - s["overlap_mean"]) < 1e-12
assert abs(m.hits_pvalue(0, 50) - 1) < 1e-9
h = np.random.default_rng(1).hypergeometric(6, 36, 6, (200000, 437)).sum(1); assert abs((h >= 383).mean() - m.hits_pvalue(383, 437)) < .005
print("recount agrees:", n, "draws, chi2", round(chi, 3), "top pair", pr.most_common(1)); print("ALL PASSED")
