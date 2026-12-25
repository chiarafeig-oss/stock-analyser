"""Phase 4: walk-forward forecasting experiment.

Design, fixed before any real draw was looked at:
  * chronological split 50% training / 20% validation / 30% test;
  * hyper-parameters are chosen on validation log-loss only; the test block is scored once;
  * every forecast for draw t uses draws < t; ML models are refitted every REFIT draws on all earlier draws;
  * every model outputs 42 probabilities summing to 6 and a 6-number pick (its top 6; ties random);
  * baseline: 1/7 for every number.
Because a fair draw is independent of the past, the hits of any past-based pick are exactly
Hypergeometric(42,6,6) per draw - the significance test for hits needs no approximation."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from .core import *

import os
JOBS = int(os.environ.get("LOTTO_JOBS", os.cpu_count()))
SPLIT, REFIT, BURN = (.5, .7), 50, 100
LAGS, WIN, HL = 5, (10, 25, 50, 100, 250), (10, 50)


def normalise(q):
    """Logit shift so that the 42 probabilities sum to 6."""
    q = np.clip(q, 1e-4, 1 - 1e-4); l = np.log(q / (1 - q)); f = lambda c: (1 / (1 + np.exp(-l - c))).sum() - M
    return 1 / (1 + np.exp(-l - brentq(f, -15, 15)))


def ewma(X, h):
    a = .5 ** (1 / h); out = np.full(X.shape, P); s = np.full(K, P)
    for t in range(len(X)):
        out[t] = s; s = a * s + (1 - a) * X[t]
    return out


def panel(X, dates):
    """Feature tensor (draw, number, feature); row t sees draws < t only."""
    n = len(X); c = np.vstack([np.zeros(K), X.cumsum(0)]); f, names = [], []
    def add(nm, v): names.append(nm); f.append(np.broadcast_to(v, (n, K)).astype(np.float32))
    t = np.arange(n)
    add("freq_all", (c[:n] + 10 * P) / (t[:, None] + 10))
    for w in WIN:
        s = np.maximum(t - w, 0); add(f"freq_{w}", (c[t] - c[s] + 5 * P) / ((t - s)[:, None] + 5))
    for h in HL: add(f"ewma_{h}", ewma(X, h))
    for L in range(1, LAGS + 1): add(f"lag_{L}", np.vstack([np.full((L, K), P), X[:-L]]))
    gap = np.zeros((n, K)); last = np.full(K, -1)
    for i in range(n): gap[i] = i - last - 1; last[X[i] == 1] = i
    add("log_gap", np.log1p(gap))
    pv = np.vstack([np.zeros(K), X[:-1]]); add("neighbour_prev", np.pad(pv, ((0, 0), (1, 1)))[:, 2:] + np.pad(pv, ((0, 0), (1, 1)))[:, :-2])
    add("prev_sum", ((pv * np.arange(1, K + 1)).sum(1) - 129)[:, None] / 28)
    add("saturday", (dates.dt.dayofweek.to_numpy() == 5)[:, None]); m = 2 * np.pi * dates.dt.dayofyear.to_numpy() / 365.25
    add("season_sin", np.sin(m)[:, None]); add("season_cos", np.cos(m)[:, None]); add("number", (np.arange(1, K + 1) / K)[None])
    return np.stack(f, -1), names


# --- statistical models: function(X, t, parameter) -> 42 probabilities ---------------------------------
def m_freq(X, t, a): return (X[:t].sum(0) + a * P) / (t + a)
def m_recent(X, t, w): s = max(0, t - w); return (X[s:t].sum(0) + 5 * P) / (t - s + 5)
def m_ewma(X, t, h):
    w = .5 ** (np.arange(t - 1, -1, -1) / h); return (w @ X[:t] + 5 * P) / (w.sum() + 5)
def m_bayes(X, t, _):
    """Beta-binomial shrinkage; prior strength re-estimated from the past alone by empirical Bayes."""
    c = X[:t].sum(0); r = c / t; ex = r.var() - P * (1 - P) * (K / (K - 1)) / t * (K - 1) / K
    k = min(P * (1 - P) / max(ex, 1e-9) - 1, 1e7); return (c + k * P) / (t + k)
def m_markov(X, t, a):
    """P(j | numbers of the last draw), averaged over them, shrunk towards 1/7 with strength a."""
    prev = np.flatnonzero(X[t - 1]); T = X[:t - 1][:, prev].T.astype(float) @ X[1:t]
    return ((T + a * P) / (X[:t - 1][:, prev].sum(0)[:, None] + a)).mean(0)
def m_overdue(X, t, h):
    """'Due number' folklore: probability rises with the current absence."""
    g = np.array([t - 1 - np.flatnonzero(X[:t, k])[-1] if X[:t, k].any() else t for k in range(K)])
    return P * np.exp(np.clip(g / h, 0, 3))


STAT = {"Historical frequency": (m_freq, (10, 100, 1000)), "Recent frequency": (m_recent, (10, 25, 50, 100, 250)),
        "Weighted recent (EWMA)": (m_ewma, (10, 25, 50, 100, 250)), "Bayesian shrinkage": (m_bayes, (None,)),
        "Markov chain": (m_markov, (50, 500, 5000)), "Overdue numbers": (m_overdue, (10, 30, 100))}


def ml_specs(seed, fast=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = 60 if fast else 200
    return {"Logistic regression": (lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)), (1e-4, 1e-2, 1)),
            "Random forest": (lambda l: RandomForestClassifier(T, min_samples_leaf=l, max_features=.4, max_samples=.5, n_jobs=JOBS, random_state=seed), (100, 1000)),
            "Gradient boosting": (lambda r: HistGradientBoostingClassifier(learning_rate=r, max_iter=80, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=10, early_stopping=False, random_state=seed), (.01, .05)),
            "Neural network": (lambda a: make_pipeline(StandardScaler(), MLPClassifier((16,), alpha=a, batch_size=512, learning_rate_init=1e-3, max_iter=8, random_state=seed)), (1, 30))}


def walk_ml(make, par, F, X, a, b):
    out = np.zeros((b - a, K))
    for s in range(a, b, REFIT):
        e = min(s + REFIT, b); tr = slice(BURN, s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = make(par).fit(F[tr].reshape(-1, F.shape[-1]), X[tr].ravel())
        q = mod.predict_proba(F[s:e].reshape(-1, F.shape[-1]))[:, 1].reshape(-1, K)
        out[s - a:e - a] = [normalise(r) for r in q]
    return out


def score(Q, Y, rng):
    ll = -(Y * np.log(Q) + (1 - Y) * np.log(1 - Q)).mean(1); br = ((Q - Y) ** 2).mean(1)
    pick = np.argsort(-(Q + 1e-9 * rng.random(Q.shape)), 1)[:, :M]
    return ll, br, np.take_along_axis(Y, pick, 1).sum(1)


def hits_pvalue(total, n):
    """Exact P(total hits >= observed) for n fair draws, by repeated convolution."""
    base = hyper(M).pmf(np.arange(M + 1)); pmf = np.array([1.])
    for bit in bin(n)[2:]:
        pmf = np.convolve(pmf, pmf)
        if bit == "1": pmf = np.convolve(pmf, base)
    return pmf[total:].sum()


def auc(Q, Y):
    r = stats.rankdata(Q.ravel()); y = Y.ravel() == 1; n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def run(df, seed=SEED, fast=False, progress=lambda *_: None):
    rng = np.random.default_rng(seed); _, X = matrices(df); n = len(X); F, names = panel(X, df.date)
    v0, t0 = int(SPLIT[0] * n), int(SPLIT[1] * n); Y = X.astype(float)
    u_ll = -(P * np.log(P) + (1 - P) * np.log(1 - P)); u_br = P * (1 - P)
    preds, tune = {}, []
    for nm, (fn, grid) in STAT.items():
        w = lambda par, a, b: np.array([normalise(fn(X, t, par)) for t in range(a, b)])
        val = {par: score(w(par, v0, t0), Y[v0:t0], rng) for par in grid}
        preds[nm] = _pick(nm, val, tune, u_ll), w
    for nm, (mk, grid) in ml_specs(seed, fast).items():
        w = lambda par, a, b, mk=mk: walk_ml(mk, par, F, X, a, b)
        val = {par: score(w(par, v0, t0), Y[v0:t0], rng) for par in grid}
        preds[nm] = _pick(nm, val, tune, u_ll), w; progress(nm)
    rows, series, Q = [], {}, {}; N = n - t0; half = N // 2
    fns = {nm: fn for nm, (fn, _) in STAT.items()}; specs = {nm: mk for nm, (mk, _) in ml_specs(seed, fast).items()}
    for nm, (par, _) in preds.items():
        q = (np.array([normalise(fns[nm](X, t, par)) for t in range(t0, n)]) if nm in fns else walk_ml(specs[nm], par, F, X, t0, n))
        progress(nm + " test"); Q[nm] = q; ll, br, h = score(q, Y[t0:], rng); d = u_ll - ll
        se = d.std(ddof=1) / np.sqrt(N); tstat = d.mean() / se if se > 0 else 0
        b = d[rng.integers(0, N, (5000, N))].mean(1)
        series[nm] = h
        rows.append(dict(model=nm, chosen_parameter=str(par), test_draws=N, log_loss=ll.mean(), log_loss_gain_vs_uniform=d.mean(),
            gain_ci_low=np.quantile(b, .025), gain_ci_high=np.quantile(b, .975), brier=br.mean(), brier_gain_vs_uniform=u_br - br.mean(), auc=auc(q, Y[t0:]),
            hits=int(h.sum()), hits_per_draw=h.mean(), expected_hits=M * P, hits_ci_low=h.mean() - 1.96 * hyper(M).std() / np.sqrt(N),
            hits_ci_high=h.mean() + 1.96 * hyper(M).std() / np.sqrt(N), draws_with_3plus=int((h >= 3).sum()),
            p_hits=hits_pvalue(int(h.sum()), N), p_log_loss=stats.t.sf(tstat, N - 1), hits_first_half=h[:half].mean(), hits_second_half=h[half:].mean(),
            gain_first_half=d[:half].mean(), gain_second_half=d[half:].mean(), mean_abs_deviation_from_1_7=abs(q - P).mean()))
    r = pd.DataFrame(rows); pp = adjust(np.r_[r.p_hits, r.p_log_loss], "holm"); r["p_hits_holm"], r["p_log_loss_holm"] = pp[:len(r)], pp[len(r):]
    r["beats_uniform"] = np.where((r[["p_hits_holm", "p_log_loss_holm"]].min(axis=1) < .05) & (r.log_loss_gain_vs_uniform > 0) &
                                  (r.gain_first_half > 0) & (r.gain_second_half > 0), "yes", "no")
    base = dict(model="Uniform baseline", chosen_parameter="-", test_draws=N, log_loss=u_ll, log_loss_gain_vs_uniform=0, brier=u_br, brier_gain_vs_uniform=0,
                auc=.5, hits_per_draw=M * P, expected_hits=M * P, hits=round(N * M * P, 1), draws_with_3plus=round(N * hyper(M).sf(2), 1), beats_uniform="-")
    r = pd.concat([pd.DataFrame([base]), r], ignore_index=True)
    H = pd.DataFrame(series); H.insert(0, "date", df.date[t0:].dt.date.to_numpy())
    # the best of ten correlated useless models still looks good: simulate that "winner" under a fair lottery
    picks = {nm: np.argsort(-(q + 1e-9 * rng.random(q.shape)), 1)[:, :M] for nm, q in Q.items()}; best = np.zeros(4000)
    Pk = np.stack(list(picks.values()))                       # models x draws x 6
    for i in range(4000):
        S = rng.random((N, K)).argpartition(M, 1)[:, :M]; Z = np.zeros((N, K), np.int8); np.put_along_axis(Z, S, 1, 1)
        best[i] = Z[np.arange(N)[None, :, None], Pk].sum((1, 2)).max() / N
    split = pd.DataFrame([dict(block=b, first_draw=str(df.date[i].date()), last_draw=str(df.date[j - 1].date()), draws=j - i)
                          for b, i, j in (("Training", 0, v0), ("Validation", v0, t0), ("Test", t0, n))])
    obs = r.hits_per_draw[1:].max()
    return dict(models=r, tuning=pd.DataFrame(tune), hits=H, split=split, lucky_models=lucky_models(df, t0),
                best_model=dict(observed=obs, model=r.model[1 + r.hits_per_draw[1:].argmax()], null_mean=best.mean(), null_95=np.quantile(best, .95), p=(1 + (best >= obs - 1e-12).sum()) / 4001),
                probs={k: v for k, v in Q.items()}, feature_names=names)


def _pick(nm, val, tune, u):
    best = min(val, key=lambda k: val[k][0].mean())
    for k, (ll, br, h) in val.items():
        tune.append(dict(model=nm, parameter=str(k), validation_log_loss=ll.mean(), validation_gain_vs_uniform=u - ll.mean(), validation_hits_per_draw=h.mean(), chosen="yes" if k == best else ""))
    return best


def lucky_models(df, t0):
    y = df.lucky.to_numpy(int) - 1; n = len(y); rows = []
    def f(nm, fn):
        q = np.array([fn(t) for t in range(t0, n)]); ok = (q.argmax(1) == y[t0:]).sum(); N = n - t0
        g = np.log(q[np.arange(N), y[t0:]]) - np.log(1 / B); s = g.std(ddof=1)
        rows.append(dict(model=nm, test_draws=N, correct=int(ok), hit_rate=ok / N, expected=1 / B, p_hits=stats.binom.sf(ok - 1, N, 1 / B),
                         log_loss_gain_vs_uniform=g.mean(), p_log_loss=stats.t.sf(g.mean() / s * np.sqrt(N), N - 1) if s > 1e-12 else 1))
    cnt = lambda a: np.bincount(a, minlength=B)
    f("Historical frequency", lambda t: (cnt(y[:t]) + 1) / (t + B))
    f("Recent frequency (50)", lambda t: (cnt(y[t - 50:t]) + 2) / (50 + 2 * B))
    f("Markov chain", lambda t: (cnt(y[1:t][y[:t - 1] == y[t - 1]]) + 1) / ((y[:t - 1] == y[t - 1]).sum() + B))
    r = pd.DataFrame(rows); r["p_holm"] = adjust(np.minimum(r.p_hits, r.p_log_loss) * 2, "holm").clip(max=1); return r
