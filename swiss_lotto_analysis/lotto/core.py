"""Constants, loading, exact theory and small helpers shared by every phase."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

K, M, B = 42, 6, 6               # main pool, numbers drawn, Glückszahl pool
P = M / K                        # inclusion probability of any number in a draw = 1/7
START = "2013-01-12"
SEED = 20130112
# Counts of a 6/42 draw are negatively correlated (sampling without replacement):
# Cov(counts) = n p (1-p) K/(K-1) (I - J/K).  Pearson's X2 must therefore be scaled by
# (K-1)/(K-M) = 41/36 to follow chi2 with K-1 df.
CHI_SCALE = (K - 1) / (K - M)
COLS = [f"n{i}" for i in range(1, 7)]


def load(path):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df["weekday"] = df.date.dt.day_name()
    return df


def matrices(df):
    draws = np.sort(df[COLS].to_numpy(int), axis=1)
    X = np.zeros((len(df), K), dtype=np.int8)
    np.put_along_axis(X, draws - 1, 1, axis=1)
    return draws, X


def corrected_chi2(counts, n):
    e = n * P
    x2 = ((counts - e) ** 2 / e).sum() * CHI_SCALE
    return x2, K - 1, stats.chi2.sf(x2, K - 1)


def homogeneity_chi2(X, groups):
    """Do inclusion rates differ between groups of draws?  Scaled G x 42 contingency test."""
    groups = np.asarray(groups)
    labels = pd.unique(groups)
    tot, n, x2 = X.sum(0), len(X), 0.0
    for g in labels:
        m = groups == g
        e = m.sum() * tot / n
        x2 += ((X[m].sum(0) - e) ** 2 / e).sum()
    x2 *= CHI_SCALE
    df = (K - 1) * (len(labels) - 1)
    return x2, df, stats.chi2.sf(x2, df)


def wilson(k, n, conf=0.95):
    r = stats.binomtest(int(k), int(n)).proportion_ci(conf, method="wilson")
    return r.low, r.high


def cp(k, n, conf=0.95):
    r = stats.binomtest(int(k), int(n)).proportion_ci(conf, method="exact")
    return r.low, r.high


def adjust(p, method):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p, float)
    return multipletests(p, method=method)[1] if len(p) else p


def hyper(m):
    """Hits of ANY pre-committed pick of size m against a fair draw."""
    return stats.hypergeom(K, M, m)


def exact_draw_distributions():
    """Enumerate all C(42,6) = 5,245,786 combinations: exact law of every per-draw feature."""
    c = np.fromiter((v for t in combinations(range(1, K + 1), M) for v in t), dtype=np.int8,
                    count=5245786 * 6).reshape(-1, 6)
    d = np.diff(c, axis=1)
    out = dict(sum=c.sum(1, dtype=int), odd=(c % 2).sum(1), low=(c <= 21).sum(1),
               consec_pairs=(d == 1).sum(1), range=(c[:, 5] - c[:, 0]).astype(int))
    return {k: pd.Series(np.bincount(v) / len(c)) for k, v in out.items()}, len(c)


def features(draws):
    d = np.diff(draws, axis=1)
    return pd.DataFrame(dict(sum=draws.sum(1), odd=(draws % 2).sum(1), low=(draws <= 21).sum(1),
                             consec_pairs=(d == 1).sum(1), range=draws[:, 5] - draws[:, 0]))
