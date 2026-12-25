"""Phases 2, 3 and 5: descriptive statistics, inference and the per-number table."""
from math import comb
import numpy as np
import pandas as pd
from scipy import stats
from .core import *
from . import montecarlo as mc

WINDOWS = [5, 10, 25, 50, 100, 250, 500]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer",
          7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


class Tests(list):
    """Register of every hypothesis test, so corrections cover everything that was looked at."""
    def add(self, family, test, stat, p, df=None, note=""):
        self.append(dict(family=family, test=test, statistic=float(stat), df=df, p_value=float(p), note=note))

    def table(self):
        t = pd.DataFrame(self)
        t["p_holm"], t["p_BH"] = adjust(t.p_value, "holm"), adjust(t.p_value, "fdr_bh")
        t["significant_after_correction"] = np.where(t.p_holm < .05, "yes", "no")
        return t


def gaps(x):
    """Intervals between successive appearances, and draws elapsed since the last one."""
    i = np.flatnonzero(x)
    return np.diff(i), len(x) - 1 - i[-1], i


def number_table(df, X):
    n, rows = len(X), []
    for k in range(K):
        x = X[:, k]; c = int(x.sum()); g, cur, idx = gaps(x)
        lo, hi = wilson(c, n); a, b = cp(c, n)
        r = dict(number=k + 1, count=c, expected=n * P, diff=c - n * P, rel_freq=c / n, theoretical=P,
                 z=(c - n * P) / np.sqrt(n * P * (1 - P)), p_exact=stats.binomtest(c, n, P).pvalue,
                 wilson_low=lo, wilson_high=hi, cp_low=a, cp_high=b, last_date=df.date.iloc[idx[-1]].date(),
                 draws_since_last=cur, p_gap_at_least=(1 - P) ** cur, mean_interval=g.mean(),
                 median_interval=np.median(g), max_interval=int(g.max()))
        for w in WINDOWS:
            r[f"last_{w}"] = int(x[-w:].sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    t.insert(8, "p_holm", adjust(t.p_exact, "holm")); t.insert(9, "p_BH", adjust(t.p_exact, "fdr_bh"))
    t["rank"] = t["count"].rank(ascending=False, method="min").astype(int)
    return t


_WSIM = {}


def windows_table(X, tests, rng):
    """Hot/cold in the latest W draws: is the hottest number hotter than the hottest of 42 fair ones?"""
    rows = []
    for w in WINDOWS:
        c = X[-w:].sum(0)
        if w not in _WSIM: _WSIM[w] = np.array([np.bincount(rng.random((w, K)).argpartition(M, 1)[:, :M].ravel(), minlength=K)
                        for _ in range(4000)])
        sim = _WSIM[w]
        pmax, pmin = (1 + (sim.max(1) >= c.max()).sum()) / 4001, (1 + (sim.min(1) <= c.min()).sum()) / 4001
        rows.append(dict(window=w, expected=w * P, hottest=", ".join(map(str, np.flatnonzero(c == c.max()) + 1)),
                         max_count=c.max(), fair_max_95pct=f"{np.quantile(sim.max(1), .025):.0f}-{np.quantile(sim.max(1), .975):.0f}",
                         p_max=pmax, coldest=", ".join(map(str, np.flatnonzero(c == c.min()) + 1)), min_count=c.min(),
                         fair_min_95pct=f"{np.quantile(sim.min(1), .025):.0f}-{np.quantile(sim.min(1), .975):.0f}", p_min=pmin))
        tests.add("Hot/cold windows", f"Hottest number, last {w} draws", c.max(), pmax)
        tests.add("Hot/cold windows", f"Coldest number, last {w} draws", c.min(), pmin)
    return pd.DataFrame(rows)


def combos(draws, size, top=25):
    from collections import Counter
    n = len(draws)
    c = Counter(t for d in draws.tolist() for t in combinations(d, size))
    total = comb(K, size)
    p = np.prod([(M - i) / (K - i) for i in range(size)])
    rows = [dict(combination="-".join(map(str, t)), count=v, expected=n * p, ratio=v / (n * p),
                 p_unadjusted=stats.binom.sf(v - 1, n, p),
                 p_bonferroni=min(1, total * stats.binom.sf(v - 1, n, p)))
            for t, v in sorted(c.items(), key=lambda z: (-z[1], z[0]))[:top]]
    mult = np.bincount(list(c.values())); mult[0] = total - len(c)
    m = pd.DataFrame(dict(times_drawn=np.arange(len(mult)), observed=mult,
                          expected=total * stats.binom.pmf(np.arange(len(mult)), n, p)))
    return pd.DataFrame(rows), m, c


def dist_table(values, theory, tests, name):
    n = len(values)
    obs = np.bincount(np.asarray(values, int), minlength=len(theory))[:len(theory)]
    t = pd.DataFrame(dict(value=np.arange(len(theory)), observed=obs, expected=n * theory.to_numpy()))
    t["obs_share"], t["theory_share"] = t.observed / n, theory.to_numpy()
    o, e = [], []; a = b = 0                      # pool neighbouring cells until expected >= 5
    for x, y in zip(t.observed, t.expected):
        a += x; b += y
        if b >= 5: o.append(a); e.append(b); a = b = 0
    o[-1] += a; e[-1] += b
    s = ((np.array(o) - e) ** 2 / np.array(e)).sum()
    tests.add("Shape of combinations", f"{name}: observed vs exact distribution", s, stats.chi2.sf(s, len(o) - 1), len(o) - 1)
    return t[(t.observed > 0) | (t.expected > 1e-6)].reset_index(drop=True)


def cells(X, groups, order):
    """Per-group number rates with z scores for number-by-group cells."""
    groups = np.asarray(groups); rows = []
    for g in order:
        m = groups == g; c = X[m].sum(0); ng = m.sum()
        for k in range(K):
            rows.append(dict(group=g, draws=ng, number=k + 1, count=c[k], expected=ng * P,
                             z=(c[k] - ng * P) / np.sqrt(ng * P * (1 - P)),
                             p=stats.binomtest(int(c[k]), int(ng), P).pvalue))
    t = pd.DataFrame(rows); t["p_BH"] = adjust(t.p, "fdr_bh")
    return t


def calendar(df, X, F, tests):
    out, summ = {}, []
    g = dict(weekday=df.weekday, month=df.date.dt.month, season=df.date.dt.month.map(SEASON), year=df.date.dt.year)
    order = dict(weekday=["Wednesday", "Saturday"], month=range(1, 13),
                 season=["Winter", "Spring", "Summer", "Autumn"], year=sorted(g["year"].unique()))
    for k in g:
        x2, d, p = homogeneity_chi2(X, g[k])
        tests.add("Calendar", f"Number frequencies equal across {k}s", x2, p, d)
        h, ph = stats.kruskal(*[F["sum"][g[k] == v] for v in order[k]])
        tests.add("Calendar", f"Sum of numbers equal across {k}s (Kruskal-Wallis)", h, ph, len(order[k]) - 1)
        out[k] = cells(X, g[k], order[k])
        for v in order[k]:
            m = (g[k] == v).to_numpy(); x, dd, pp = corrected_chi2(X[m].sum(0), m.sum()); c = X[m].sum(0)
            summ.append(dict(grouping=k, group=str(v), draws=int(m.sum()), chi2_uniform=x, p_uniform=pp,
                             mean_sum=F["sum"][m].mean(), mean_odd=F.odd[m].mean(), mean_low=F.low[m].mean(),
                             share_with_consecutive=(F.consec_pairs[m] > 0).mean(),
                             most_drawn=", ".join(map(str, np.flatnonzero(c == c.max()) + 1)), most_count=c.max(),
                             least_drawn=", ".join(map(str, np.flatnonzero(c == c.min()) + 1)), least_count=c.min()))
    s = pd.DataFrame(summ); s["p_uniform_BH"] = adjust(s.p_uniform, "fdr_bh")
    return out, s


def lucky(df, X, tests):
    y = df.lucky.to_numpy(int); n = len(y); c = np.bincount(y, minlength=B + 1)[1:]
    chi = stats.chisquare(c); tests.add("Glückszahl", "Uniform over 1-6", chi.statistic, chi.pvalue, 5)
    rows = []
    for k in range(1, B + 1):
        g, cur, _ = gaps(y == k); lo, hi = wilson(c[k - 1], n)
        rows.append(dict(lucky=k, count=c[k - 1], expected=n / B, rel_freq=c[k - 1] / n, theoretical=1 / B,
                         wilson_low=lo, wilson_high=hi, p_exact=stats.binomtest(int(c[k - 1]), n, 1 / B).pvalue,
                         last_50=int((y[-50:] == k).sum()), last_100=int((y[-100:] == k).sum()),
                         draws_since_last=cur, mean_interval=g.mean(), max_interval=int(g.max())))
    t = pd.DataFrame(rows); t.insert(8, "p_holm", adjust(t.p_exact, "holm"))
    T = np.zeros((B, B), int); np.add.at(T, (y[:-1] - 1, y[1:] - 1), 1)
    s = ((T - (n - 1) / 36) ** 2 / ((n - 1) / 36)).sum()
    r = stats.chi2_contingency(T); tests.add("Glückszahl", "Independent of previous Glückszahl (6x6)", r.statistic, r.pvalue, r.dof)
    rep = (y[1:] == y[:-1]).sum(); tests.add("Glückszahl", "Immediate repeats", rep, stats.binomtest(int(rep), n - 1, 1 / B).pvalue)
    for nm, g in (("weekday", df.weekday), ("year", df.date.dt.year), ("month", df.date.dt.month)):
        r = stats.chi2_contingency(pd.crosstab(g, df.lucky)); tests.add("Glückszahl", f"Equal across {nm}s", r.statistic, r.pvalue, r.dof)
    x2, d, p = homogeneity_chi2(X, y); tests.add("Glückszahl", "Independent of the six main numbers", x2, p, d)
    return t, pd.DataFrame(T, index=range(1, 7), columns=range(1, 7)).rename_axis("previous")


def serial(X, F, tests, lags=50):
    n = len(X); R = X - P; v = P * (1 - P)
    acf = np.array([(R[L:] * R[:-L]).sum(0) / (n * v) for L in range(1, lags + 1)])
    z = acf * n / np.sqrt(n - np.arange(1, lags + 1))[:, None]       # exact null variance (n-L) v^2
    p = 2 * stats.norm.sf(abs(z)); ph = adjust(p.ravel(), "holm").reshape(p.shape)
    i = np.unravel_index(p.argmin(), p.shape)
    tests.add("Serial dependence", f"Largest of {p.size} per-number autocorrelations (number {i[1]+1}, lag {i[0]+1})",
              z[i], ph[i], note="p already Holm-adjusted for all numbers and lags")
    A = pd.DataFrame(acf, index=range(1, lags + 1), columns=range(1, K + 1)).rename_axis("lag")
    mu, vh = M * M / K, M * P * (1 - P) * (K - M) / (K - 1); rows = []
    for L in range(1, lags + 1):
        o = (X[L:].astype(int) * X[:-L]).sum(1); zz = (o.sum() - len(o) * mu) / np.sqrt(len(o) * vh)
        s = F["sum"].to_numpy() - F["sum"].mean(); r = (s[L:] * s[:-L]).sum() / (s ** 2).sum()
        rows.append(dict(lag=L, mean_shared_numbers=o.mean(), expected=mu, z_overlap=zz, p_overlap=2 * stats.norm.sf(abs(zz)), acf_sum=r))
    ov = pd.DataFrame(rows); q = (ov.z_overlap ** 2).sum()
    tests.add("Serial dependence", "Numbers repeated from the previous draw (mean overlap, lag 1)", ov.z_overlap[0], ov.p_overlap[0])
    tests.add("Serial dependence", f"Overlap portmanteau, lags 1-{lags}", q, stats.chi2.sf(q, lags), lags)
    for m in (10, 20, 50):
        q = n * (n + 2) * sum(ov.acf_sum[k - 1] ** 2 / (n - k) for k in range(1, m + 1))
        tests.add("Serial dependence", f"Ljung-Box on the sum, {m} lags", q, stats.chi2.sf(q, m), m)
    med = F["sum"] > F["sum"].median(); a, b = med.sum(), (~med).sum(); runs = 1 + (med != med.shift()).iloc[1:].sum()
    m0 = 1 + 2 * a * b / n; v0 = 2 * a * b * (2 * a * b - n) / (n * n * (n - 1)); zz = (runs - m0) / np.sqrt(v0)
    tests.add("Serial dependence", "Runs test: sum above/below median", zz, 2 * stats.norm.sf(abs(zz)))
    # transitions i(t) -> j(t+1)
    T = X[:-1].T.astype(int) @ X[1:]; e = (n - 1) * P * P
    zt = (T - e) / np.sqrt((n - 1) * P * P * (1 - P * P)); pt = stats.binom.sf(T - 1, n - 1, P * P)
    pt = np.minimum(1, 2 * np.minimum(pt, stats.binom.cdf(T, n - 1, P * P)))
    i = np.unravel_index(pt.argmin(), pt.shape)
    tests.add("Serial dependence", f"Most extreme of 1,764 transitions ({i[0]+1} then {i[1]+1})", zt[i],
              min(1, pt[i] * pt.size), note="p Bonferroni-adjusted for 1,764 cells")
    cond = pd.DataFrame(T / X[:-1].sum(0)[:, None], index=range(1, 43), columns=range(1, 43)).rename_axis("previous draw contained")
    # repeats per draw
    o = (X[1:].astype(int) * X[:-1]).sum(1)
    rt = dist_table(o, pd.Series(hyper(M).pmf(np.arange(7))), tests, "Numbers repeated from previous draw")
    # intervals between appearances against the geometric law
    g = np.concatenate([gaps(X[:, k])[0] for k in range(K)]); mx = 60
    ob = np.array([(g == i).sum() for i in range(1, mx)] + [(g >= mx).sum()])
    pr = np.append(P * (1 - P) ** np.arange(mx - 1), (1 - P) ** (mx - 1))
    gt = pd.DataFrame(dict(interval=[*range(1, mx), f"{mx}+"], observed=ob, geometric_expected=len(g) * pr))
    return A, pd.DataFrame(z, index=A.index, columns=A.columns), ov, pd.DataFrame(zt, index=cond.index, columns=cond.columns), cond, rt, gt


def conditional(X, tests):
    """P(number appears | its own past).  Exact martingale null: in each draw the hits of any set of m
    numbers chosen from the past are Hypergeometric(42, 6, m), independently of everything before."""
    n = len(X); cum = np.vstack([np.zeros(K), X.cumsum(0)])
    last = np.full(K, -10 ** 6); gap = np.zeros((n, K), int)
    for t in range(n):
        gap[t] = t - last - 1; last[X[t] == 1] = t
    S = 100; sel = {}                              # skip burn-in so that every state is observable
    r10 = np.array([cum[t] - cum[t - 10] if t >= 10 else np.zeros(K) for t in range(n)])
    for a, b in ((0, 0), (1, 1), (2, 4), (5, 9), (10, 14), (15, 19), (20, 29), (30, 10 ** 5)):
        sel[("Draws since last appearance", f"{a}" if a == b else f"{a}+" if b > 1000 else f"{a}-{b}")] = (gap >= a) & (gap <= b)
    for h in range(5):
        sel[("Appearances in last 10 draws", f"{h}" if h < 4 else "4+")] = r10 == h if h < 4 else r10 >= 4
    rk = np.array([stats.rankdata(-cum[t]) for t in range(n)])
    for nm, m in (("6 most drawn so far", rk <= 6.5), ("6 least drawn so far", rk > 36.5)):
        sel[("All-time ranking before the draw", nm)] = m
    rows = []
    for (kind, lab), m in sel.items():
        m = m[S:]; s = m.sum(1); hit = (m * X[S:]).sum(); N = s.sum()
        v = (s * P * (1 - P) * (K - s) / (K - 1)).sum(); z = (hit - N * P) / np.sqrt(v)
        rows.append(dict(condition=kind, value=lab, cases=N, hits=hit, conditional_probability=hit / N, theoretical=P,
                         ci_low=hit / N - 1.96 * np.sqrt(v) / N, ci_high=hit / N + 1.96 * np.sqrt(v) / N, z=z, p=2 * stats.norm.sf(abs(z))))
        tests.add("Conditional probability", f"{kind}: {lab}", z, rows[-1]["p"])
    t = pd.DataFrame(rows); t["p_holm"] = adjust(t.p, "holm")
    return t


# ---------------------------------------------------------------- Bayesian model
def esp(W, k=M):
    """Elementary symmetric polynomials e_0..e_k of weights W (..., K)."""
    e = np.zeros(W.shape[:-1] + (k + 1,)); e[..., 0] = 1
    for i in range(W.shape[-1]):
        e[..., 1:] = e[..., 1:] + W[..., i:i + 1] * e[..., :-1]
    return e


def incl(W):
    """Inclusion probabilities under P(S) ~ prod of weights (exponential-family urn)."""
    e = esp(W); r = np.ones(W.shape)               # r_k = e_k(all but i), by recursion
    for k in range(1, M):
        r = e[..., k:k + 1] - W * r
    return W * r / e[..., M:M + 1]


def bayes(X, tests, rng, taus=(.01, .02, .03, .05, .075, .1, .15, .2, .3)):
    """H0: all balls equal.  H1: log-weight of each ball ~ N(0, tau^2).  Laplace marginal likelihoods."""
    n, O = len(X), X.sum(0).astype(float); rows, post = [], []
    ll = lambda th: O @ th - n * np.log(esp(np.exp(th))[M])
    l0 = ll(np.zeros(K))
    H0 = n * P * (1 - P) * K / (K - 1) * (np.eye(K) - 1 / K)
    for tau in taus:
        th = np.zeros(K); Hp = H0 + np.eye(K) / tau ** 2
        for _ in range(100):                       # quasi-Newton; curvature barely moves near 0
            g = O - n * incl(np.exp(th)) - th / tau ** 2; th = th + np.linalg.solve(Hp, g)
            if abs(g).max() < 1e-8: break
        lm = ll(th) - th @ th / (2 * tau ** 2) - .5 * np.linalg.slogdet(Hp * tau ** 2)[1]
        rows.append(dict(tau=tau, typical_bias_pct=100 * tau * (1 - P), log_BF10=lm - l0, BF10=np.exp(lm - l0)))
        post.append(incl(np.exp(rng.multivariate_normal(th, np.linalg.inv(Hp), 4000))))
    bf = pd.DataFrame(rows); w = bf.BF10 / bf.BF10.sum(); BF = bf.BF10.mean(); p0 = 1 / (1 + BF)
    d = np.vstack([p[rng.random(4000) < x / w.max()] for p, x in zip(post, w)])
    t = pd.DataFrame(dict(number=range(1, K + 1), post_mean_if_biased=d.mean(0), ci_low_if_biased=np.quantile(d, .025, 0),
                          ci_high_if_biased=np.quantile(d, .975, 0), model_averaged=p0 * P + (1 - p0) * d.mean(0)))
    return bf, t, dict(BF10_averaged=BF, prob_fair_from_50_50=p0)


def breaks(df, X, tests):
    n = len(X); c = X.cumsum(0); tot = c[-1]; m = np.arange(1, n + 1); f = m / n
    cs = (c - f[:, None] * tot) / np.sqrt(n * P * (1 - P)); rows = []
    for k in range(K):
        i = abs(cs[:, k]).argmax(); rows.append(dict(number=k + 1, max_abs_cusum=abs(cs[i, k]), at_draw=i + 1, date=df.date[i].date(),
                                                     p_asymptotic=stats.kstwobign.sf(abs(cs[i, k])), rate_before=c[i, k] / (i + 1),
                                                     rate_after=(tot[k] - c[i, k]) / max(1, n - i - 1)))
    t = pd.DataFrame(rows); t["p_holm"] = adjust(t.p_asymptotic, "holm")
    lo = 100; idx = np.arange(lo - 1, n - lo)
    s = ((c[idx] - f[idx, None] * tot) ** 2).sum(1) / (n * f[idx] * (1 - f[idx]) * P * (1 - P)) * (K - 1) / K
    return t, pd.DataFrame(dict(date=df.date[idx].dt.date.to_numpy(), draw=idx + 1, split_chi2=s)), pd.DataFrame(cs, columns=range(1, 43))


def entropy(X):
    c = X.sum(0); q = c / c.sum(); h = -(q * np.log2(q)).sum(); N = c.sum()
    return dict(entropy_bits=h, maximum_bits=np.log2(K), efficiency=h / np.log2(K), KL_bits=np.log2(K) - h,
                miller_madow_bits=h + (K - 1) / (2 * N * np.log(2)), combination_entropy_bits=np.log2(5245786))


def power(n):
    """What could this many draws have detected?  80% power, 5% level."""
    rows = []; sd = np.sqrt(P * (1 - P) / n)
    for nm, a in (("One number fixed in advance", .05), ("Any of 42 numbers (Bonferroni)", .05 / 42)):
        d = (stats.norm.isf(a / 2) + stats.norm.isf(.2)) * sd
        rows.append(dict(question=nm, detectable_shift_pct_points=100 * d, detectable_relative_bias_pct=100 * d / P))
    from scipy.optimize import brentq
    nc = brentq(lambda x: stats.ncx2.sf(stats.chi2.isf(.05, 41), 41, x) - .8, 1, 200)
    r = np.sqrt(nc / 41 * (1 - P) * P / n) ; rows.append(dict(question="Overall chi-square: typical (RMS) bias across numbers",
                 detectable_shift_pct_points=100 * r, detectable_relative_bias_pct=100 * r / P))
    return pd.DataFrame(rows)


def run(df, reps=20000, seed=SEED, shared=None):
    rng = np.random.default_rng(seed); T = Tests(); R = {}
    draws, X = matrices(df); n = len(df); F = features(draws); ex, ncomb = shared["exact"] if shared else exact_draw_distributions()
    x2, d, p = corrected_chi2(X.sum(0), n); T.add("Overall uniformity", "Chi-square goodness of fit, 42 numbers", x2, p, d)
    R["numbers"] = number_table(df, X); R["windows"] = windows_table(X, T, rng)
    for s, nm in ((2, "pairs"), (3, "triplets"), (4, "quadruplets")):
        R[nm], R[nm + "_multiplicity"], c = combos(draws, s)
        if s == 2:
            pm = np.zeros((K, K)); [pm.__setitem__((a - 1, b - 1), v) or pm.__setitem__((b - 1, a - 1), v) for (a, b), v in c.items()]
            np.fill_diagonal(pm, np.nan); R["pair_matrix"] = pd.DataFrame(pm, index=range(1, 43), columns=range(1, 43)).rename_axis("number")
    for k, nm in (("sum", "Sum of the six numbers"), ("odd", "Odd numbers per draw"), ("low", "Low numbers (1-21) per draw"),
                  ("consec_pairs", "Adjacent consecutive pairs"), ("range", "Highest minus lowest")):
        R["dist_" + k] = dist_table(F[k], ex[k], T, nm)
    mu = (np.arange(len(ex["sum"])) * ex["sum"]).sum(); sd = np.sqrt(((np.arange(len(ex["sum"])) - mu) ** 2 * ex["sum"]).sum())
    z = (F["sum"].mean() - mu) / sd * np.sqrt(n); T.add("Shape of combinations", "Mean of the sum", z, 2 * stats.norm.sf(abs(z)))
    cal, R["calendar_summary"] = calendar(df, X, F, T)
    for k, v in cal.items(): R["cells_" + k] = v
    R["lucky"], R["lucky_transitions"] = lucky(df, X, T)
    R["acf"], R["acf_z"], R["overlap_by_lag"], R["transition_z"], R["transition_prob"], R["dist_repeats"], R["interval_dist"] = serial(X, F, T)
    R["conditional"] = conditional(X, T)
    R["correlation"] = pd.DataFrame(np.corrcoef(X.T), index=range(1, 43), columns=range(1, 43)).rename_axis("number")
    R["bayes_factors"], R["bayes_posterior"], bay = bayes(X, T, rng)
    R["breaks"], R["split_scan"], R["cusum"] = breaks(df, X, T)
    # Monte Carlo: complete fair histories
    cdf = ex["sum"].cumsum().to_numpy(); obs = dict(zip(mc.STATS, mc.history_stats(draws.astype(np.int64), cdf, 100)))
    null, S, H = shared["null"] if shared else mc.simulate(reps, n, cdf, 100, seed); R["mc_tests"] = mc.mc_table(obs, null); R["_null"] = null
    names = dict(max_count="Most drawn number's count", min_count="Least drawn number's count", pair_chi2="All 861 pair counts vs uniform",
                 max_pair="Most frequent pair", max_triplet="Most frequent triplet", max_quad="Most frequent quadruplet", repeat_combos="Identical six-number draws",
                 max_gap="Longest absence of any number", max_current_gap="Longest current absence", entropy="Entropy of number frequencies",
                 max_cusum="Structural break: largest CUSUM over numbers", max_split_chi2="Structural break: best split date, all numbers",
                 trans_chi2="All 1,764 transitions vs independence", consec_share="Share of draws with consecutive numbers")
    for k, nm in names.items():
        r = R["mc_tests"].set_index("statistic").loc[k]; T.add("Monte Carlo (whole history)", nm, r.observed, r.p_mc, note=f"{r.tail}; {reps:,} simulated histories")
    gid, sz = mc.calendar_ids(df); so = mc.scan_stats(draws.astype(np.int64), gid, sz)
    sn = shared["scan"] if shared else mc.simulate_scans(reps, df, seed); rows = []
    labs = ["84 number-by-weekday cells", "168 number-by-season cells", "504 number-by-month cells", f"{42*int((sz[3]>0).sum())} number-by-year cells"] + [f"rolling {w}-draw windows, any number and date" for w in mc.SCAN_W]
    for i, lb in enumerate(labs):
        q = (1 + (sn[:, i] >= so[i] - 1e-9).sum()) / (1 + len(sn)); T.add("Searches over cells and windows", f"Most extreme of {lb}", so[i], q, note=f"simulated, {len(sn):,} fair histories; already allows for the search")
        rows.append(dict(search=lb, largest_abs_z=so[i], fair_median=np.median(sn[:, i]), fair_95pct_limit=np.quantile(sn[:, i], .95), p_mc=q))
    R["scan_tests"] = pd.DataFrame(rows)
    nd = reps * n; sim = []
    for nm, th, cnt in (("odd", ex["odd"], S[:7]), ("low", ex["low"], S[7:14]), ("consec_pairs", ex["consec_pairs"], S[14:20]), ("sum", ex["sum"], H[:len(ex["sum"])])):
        for v, (a, b) in enumerate(zip(th, cnt)):
            if a > 0: sim.append(dict(feature=nm, value=v, exact_probability=a, simulated_share=b / nd, simulated_draws=int(b)))
    R["mc_vs_exact"] = pd.DataFrame(sim); R["entropy"] = pd.DataFrame([entropy(X)]); R["power"] = power(n); R["tests"] = T.table()
    R["_meta"] = dict(n=n, first=str(df.date.iloc[0].date()), last=str(df.date.iloc[-1].date()), reps=reps, simulated_draws=nd, enumerated=ncomb, sum_mean=mu, sum_sd=sd, chi2=x2, chi2_p=p, **bay)
    R["_X"] = X
    R["features"] = pd.concat([df[["date"]], F], axis=1)
    # Phase 5
    N = R["numbers"]; b = R["bayes_posterior"]
    R["next_draw"] = pd.DataFrame(dict(number=N.number, hist_count=N["count"], hist_freq=N.rel_freq, recent_freq_50=N.last_50 / 50, recent_freq_100=N.last_100 / 100,
        draws_since_last=N.draws_since_last, ci95_low=N.wilson_low, ci95_high=N.wilson_high, z=N.z, p_exact=N.p_exact, p_holm=N.p_holm, p_BH=N.p_BH, theoretical=P,
        bayes_if_biased=b.post_mean_if_biased, bayes_ci_low=b.ci_low_if_biased, bayes_ci_high=b.ci_high_if_biased, bayes_model_averaged=b.model_averaged))
    return R
