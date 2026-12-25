"""Simulated fair lotteries.  One replicate = one complete history of the observed length, so the
null law of every whole-history statistic (max count, longest gap, top triplet ...) is exact up to
Monte Carlo error and automatically accounts for looking at all numbers / pairs / split points."""
import numpy as np
import pandas as pd
from numba import njit, prange
from .core import K, M

STATS = ["chi2", "max_count", "min_count", "pair_chi2", "max_pair", "min_pair", "max_triplet",
         "max_quad", "n_quads_ge4", "repeat_combos", "overlap_mean", "consec_share", "sum_mean",
         "sum_var", "max_gap", "max_current_gap", "entropy", "max_cusum", "max_split_chi2",
         "max_abs_acf", "overlap_portmanteau", "trans_chi2", "trans_max_z", "max_overlap",
         "sum_ks_dist"]
L_ACF = 20


@njit(cache=True)
def _comb_tables():
    C = np.zeros((K + 1, 5), np.int64)
    for i in range(K + 1):
        C[i, 0] = 1
        for j in range(1, 5):
            C[i, j] = 0 if i == 0 else C[i - 1, j - 1] + C[i - 1, j]
    return C


@njit(cache=True)
def history_stats(D, sum_cdf, min_split):
    """D: (n,6) sorted draws, values 1..42."""
    n = D.shape[0]
    C = _comb_tables()
    cnt = np.zeros(K); pair = np.zeros((K, K)); T = np.zeros((K, K))
    trip = np.zeros(11480, np.int32); quad = np.zeros(111930, np.int32)
    last = np.full(K, -1); gmax = np.zeros(K)
    X = np.zeros((n, K)); s = np.zeros(n); keys = np.zeros(n, np.int64)
    consec = 0
    ov = np.zeros((L_ACF + 1,)); maxov = 0
    for t in range(n):
        d = D[t] - 1
        key = 0; hasc = False
        for i in range(M):
            a = d[i]; key = key * 42 + a; s[t] += a + 1
            X[t, a] = 1; cnt[a] += 1
            g = t - last[a]
            if g > gmax[a]: gmax[a] = g
            last[a] = t
            if i and d[i] == d[i - 1] + 1: hasc = True
            for j in range(i + 1, M):
                b = d[j]; pair[a, b] += 1
                for k in range(j + 1, M):
                    c = d[k]; trip[C[a, 1] + C[b, 2] + C[c, 3]] += 1
                    for l in range(k + 1, M):
                        quad[C[a, 1] + C[b, 2] + C[c, 3] + C[d[l], 4]] += 1
        keys[t] = key; consec += hasc
        for L in range(1, L_ACF + 1):
            if t >= L:
                o = 0
                for i in range(M):
                    if X[t - L, d[i]] == 1: o += 1
                ov[L] += o
        if t:
            for i in range(M):
                for j in range(M):
                    T[D[t - 1, i] - 1, d[j]] += 1
            o = 0
            for i in range(M):
                if X[t - 1, d[i]] == 1: o += 1
            if o > maxov: maxov = o
    p = M / K; out = np.zeros(25)
    e = n * p
    out[0] = ((cnt - e) ** 2).sum() / e * (K - 1) / (K - M)
    out[1] = cnt.max(); out[2] = cnt.min()
    ep = n * M * (M - 1) / (K * (K - 1)); mx = 0.0; mn = 1e9; x = 0.0
    for a in range(K):
        for b in range(a + 1, K):
            v = pair[a, b]; x += (v - ep) ** 2 / ep
            mx = max(mx, v); mn = min(mn, v)
    out[3] = x; out[4] = mx; out[5] = mn
    out[6] = trip.max(); out[7] = quad.max(); out[8] = (quad >= 4).sum()
    ks = np.sort(keys); out[9] = (np.diff(ks) == 0).sum()
    out[10] = ov[1] / (n - 1); out[11] = consec / n
    out[12] = s.mean(); out[13] = s.var()
    cg = 0.0
    for a in range(K):
        g = n - 1 - last[a]                       # draws since last appearance
        cg = max(cg, g); gmax[a] = max(gmax[a], g)
    out[14] = gmax.max(); out[15] = cg
    q = cnt / cnt.sum(); h = 0.0
    for a in range(K):
        if q[a] > 0: h -= q[a] * np.log2(q[a])
    out[16] = h
    cum = np.zeros(K); mc = 0.0; ms = 0.0; sd = np.sqrt(n * p * (1 - p))
    for t in range(n - 1):
        for a in range(K):
            cum[a] += X[t, a]
            v = abs(cum[a] - (t + 1) / n * cnt[a]) / sd
            if v > mc: mc = v
        m = t + 1
        if m >= min_split and n - m >= min_split:
            z = 0.0; f = m / n
            for a in range(K):
                z += (cum[a] - f * cnt[a]) ** 2
            z = z / (n * f * (1 - f) * p * (1 - p)) * (K - 1) / K
            if z > ms: ms = z
    out[17] = mc; out[18] = ms
    sc = s - s.mean(); v0 = (sc ** 2).sum(); ma = 0.0
    for L in range(1, L_ACF + 1):
        r = abs((sc[L:] * sc[:n - L]).sum() / v0)
        if r > ma: ma = r
    out[19] = ma
    mu = M * M / K; vh = M * p * (1 - p) * (K - M) / (K - 1); z = 0.0
    for L in range(1, L_ACF + 1):
        z += (ov[L] - (n - L) * mu) ** 2 / ((n - L) * vh)
    out[20] = z
    et = (n - 1) * p * p; sdt = np.sqrt((n - 1) * p * p * (1 - p * p)); z = 0.0; mz = 0.0
    for a in range(K):
        for b in range(K):
            dv = T[a, b] - et
            z += dv * dv / et; mz = max(mz, abs(dv) / sdt)
    out[21] = z; out[22] = mz; out[23] = maxov
    h2 = np.zeros(len(sum_cdf))
    for t in range(n): h2[int(s[t])] += 1
    c = 0.0; kd = 0.0
    for i in range(len(sum_cdf)):
        c += h2[i] / n; kd = max(kd, abs(c - sum_cdf[i]))
    out[24] = kd
    return out


@njit(cache=True)
def _draws(n):
    D = np.empty((n, M), np.int64); pool = np.arange(1, K + 1)
    for t in range(n):
        for i in range(M):                       # partial Fisher-Yates
            j = i + int(np.random.random() * (K - i))
            pool[i], pool[j] = pool[j], pool[i]
        D[t] = np.sort(pool[:M])
    return D


@njit(parallel=True, cache=True)
def _run(reps, n, sum_cdf, min_split, seeds):
    out = np.empty((reps, 25)); nb = reps
    S = np.zeros((nb, 7 + 7 + 6), np.int64); H = np.zeros((nb, 240), np.int64)
    for r in prange(reps):
        np.random.seed(seeds[r])
        D = _draws(n)
        out[r] = history_stats(D, sum_cdf, min_split)
        for t in range(n):
            o = 0; l = 0; c = 0; s = 0
            for i in range(M):
                v = D[t, i]; o += v % 2; l += v <= 21; s += v
                if i and v == D[t, i - 1] + 1: c += 1
            S[r, o] += 1; S[r, 7 + l] += 1; S[r, 14 + c] += 1; H[r, s] += 1
    return out, S, H


def simulate(reps, n, sum_cdf, min_split, seed):
    seeds = np.random.SeedSequence(seed).generate_state(reps).astype(np.int64)
    parts, S, H = [], 0, 0
    for i in range(0, reps, 1000):               # batches keep memory flat
        o, s, h = _run(len(seeds[i:i + 1000]), n, sum_cdf, min_split, seeds[i:i + 1000])
        parts.append(o); S = S + s.sum(0); H = H + h.sum(0)
    return pd.DataFrame(np.vstack(parts), columns=STATS), S, H


# statistics for which small values are the surprising direction, or both
TWO_SIDED = {"overlap_mean", "consec_share", "sum_mean", "sum_var"}
LOWER = {"min_count", "min_pair", "entropy"}


def mc_table(obs, null):
    rows = []
    for k in STATS:
        o, x = obs[k], null[k].to_numpy()
        up, lo = (1 + (x >= o - 1e-12).sum()) / (1 + len(x)), (1 + (x <= o + 1e-12).sum()) / (1 + len(x))
        p = min(1, 2 * min(up, lo)) if k in TWO_SIDED else lo if k in LOWER else up
        rows.append(dict(statistic=k, observed=o, null_mean=x.mean(), null_sd=x.std(),
                         null_2_5=np.quantile(x, .025), null_97_5=np.quantile(x, .975), p_mc=p,
                         tail="two-sided" if k in TWO_SIDED else "lower" if k in LOWER else "upper"))
    return pd.DataFrame(rows)


# ---- searches over calendar cells and over every rolling window -------------------------------------
SCAN_W = (50, 100, 250)


@njit(cache=True)
def scan_stats(D, gid, sizes):
    """Largest |z| over number-by-group cells for each grouping, then over all numbers and all windows."""
    n = D.shape[0]; p = M / K; nG = gid.shape[0]; out = np.zeros(nG + 3)
    for g in range(nG):
        c = np.zeros((sizes.shape[1], K))
        for t in range(n):
            for i in range(M): c[gid[g, t], D[t, i] - 1] += 1
        for a in range(sizes.shape[1]):
            if sizes[g, a] > 0:
                for k in range(K):
                    out[g] = max(out[g], abs(c[a, k] - sizes[g, a] * p) / np.sqrt(sizes[g, a] * p * (1 - p)))
    for j in range(3):
        w = (50, 100, 250)[j]; c = np.zeros(K); sd = np.sqrt(w * p * (1 - p))
        for t in range(n):
            for i in range(M):
                c[D[t, i] - 1] += 1
                if t >= w: c[D[t - w, i] - 1] -= 1
            if t >= w - 1:
                for k in range(K): out[nG + j] = max(out[nG + j], abs(c[k] - w * p) / sd)
    return out


@njit(parallel=True, cache=True)
def scan_null(reps, n, gid, sizes, seeds):
    out = np.empty((reps, gid.shape[0] + 3))
    for r in prange(reps):
        np.random.seed(seeds[r]); out[r] = scan_stats(_draws(n), gid, sizes)
    return out


def calendar_ids(df):
    import pandas as pd
    m = df.date.dt.month
    g = [pd.factorize(x)[0] for x in (df.date.dt.dayofweek, (m % 12) // 3, m, df.date.dt.year)]
    gid = np.array(g, np.int64); s = np.zeros((4, gid.max() + 1))
    for i in range(4): c = np.bincount(gid[i]); s[i, :len(c)] = c
    return gid, s


def simulate_scans(reps, df, seed):
    gid, s = calendar_ids(df)
    return scan_null(reps, len(df), gid, s, np.random.SeedSequence(seed + 1).generate_state(reps).astype(np.int64))
