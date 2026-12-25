"""All figures (static PNG, one visual system)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from .core import *

INK, INK2, GRID, BLUE, ORANGE, AQUA, PALE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894", "#b6d5f8"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#338ced", "#efefef", "#ec4647", "#9a1f20"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 190, "legend.frameon": False})
REF = dict(color=INK2, lw=1.5, ls=(0, (6, 4)))


def make(R, Mo, outdir, dates):
    outdir.mkdir(parents=True, exist_ok=True); meta = R["_meta"]; n = meta["n"]; N = R["numbers"]; x = np.arange(1, 43)
    def save(f, name): f.savefig(outdir / f"{name}.png", bbox_inches="tight", facecolor="white"); plt.close(f)
    def heat(ax, a, cmap, v0, v1, lab, f):
        im = ax.imshow(a, cmap=cmap, vmin=v0, vmax=v1, aspect="auto"); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
        c = f.colorbar(im, ax=ax, fraction=.03, pad=.015); c.outline.set_visible(False); c.set_label(lab)

    f, ax = plt.subplots(figsize=(10, 3.9)); e = n * P; s1 = np.sqrt(n * P * (1 - P)); q = stats.norm.isf(.025 / 42)
    ax.axhspan(e - q * s1, e + q * s1, color="#f1f1f1", lw=0, label="Range containing all 42 fair counts 95% of the time"); ax.axhspan(e - 1.96 * s1, e + 1.96 * s1, color="#e2e2e2", lw=0, label="95% range for one number")
    ax.bar(x, N["count"], .68, color=BLUE, label="Times drawn"); ax.axhline(e, **REF, label=f"Expected {e:.0f}")
    for i in (N["count"].idxmax(), N["count"].idxmin()): ax.text(i + 1, N["count"][i] + 3, N["count"][i], ha="center", fontsize=9)
    ax.set(xticks=x, xlim=(.3, 42.7), ylim=(0, 300), xlabel="Number", ylabel="Times drawn"); ax.tick_params(axis="x", labelsize=7.5); ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.2), fontsize=8.5); save(f, "01_number_frequencies")

    Y = R["cells_year"].pivot(index="group", columns="number", values="z"); f, ax = plt.subplots(figsize=(10, 3.8)); heat(ax, Y, DIV, -3.5, 3.5, "z score", f)
    ax.set(xticks=range(42), xticklabels=x, yticks=range(len(Y)), yticklabels=Y.index, xlabel="Number"); ax.tick_params(axis="x", labelsize=7.5); save(f, "02_heatmap_number_by_year")

    from .analysis import WINDOWS
    W = np.array([(N[f"last_{w}"] - w * P) / np.sqrt(w * P * (1 - P)) for w in WINDOWS]); f, ax = plt.subplots(figsize=(10, 2.7)); heat(ax, W, DIV, -3.5, 3.5, "z score", f)
    ax.set(xticks=range(42), xticklabels=x, yticks=range(len(WINDOWS)), yticklabels=[f"Last {w}" for w in WINDOWS], xlabel="Number"); ax.tick_params(axis="x", labelsize=7.5); save(f, "03_heatmap_recent_windows")

    for nm, a, cm, lo, hi, lab, xl, yl in (("04_heatmap_pairs", R["pair_matrix"].to_numpy(), SEQ, 10, 42, "Times drawn together", "Number", "Number"),
            ("05_correlation_matrix", np.where(np.eye(42) > 0, np.nan, R["correlation"].to_numpy()), DIV, -.1, .1, "Correlation", "Number", "Number"),
            ("06_heatmap_transitions", R["transition_z"].to_numpy(), DIV, -4, 4, "z score", "Number in next draw", "Number in current draw")):
        f, ax = plt.subplots(figsize=(7.2, 6)); heat(ax, a, cm, lo, hi, lab, f); t = [0, *range(4, 42, 5), 41]
        ax.set(xticks=t, yticks=t, xticklabels=[i + 1 for i in t], yticklabels=[i + 1 for i in t], xlabel=xl, ylabel=yl); save(f, nm)

    f, axs = plt.subplots(2, 3, figsize=(10.5, 5.8))
    for ax, (k, t) in zip(axs.flat, (("sum", "Sum of the six numbers"), ("odd", "Odd numbers"), ("low", "Low numbers (1-21)"), ("consec_pairs", "Consecutive pairs"), ("repeats", "Repeated from previous draw"), ("range", "Highest minus lowest"))):
        D = R["dist_" + k]
        if k == "sum":
            g = D.groupby(D.value // 10 * 10)[["obs_share", "theory_share"]].sum(); X_, o, th, wd = g.index + 5, g.obs_share, g.theory_share, 8
        else: X_, o, th, wd = D.value, D.obs_share, D.theory_share, .7 if k != "range" else .75
        ax.bar(X_, 100 * o, wd, color=BLUE, label="Observed"); ax.plot(X_, 100 * th, color=ORANGE, lw=2, marker="o", ms=5 if k != "range" else 3, mec="white", label="Exact theory"); ax.set_title(t); ax.set_ylabel("% of draws")
    axs[0, 0].legend(fontsize=8); f.tight_layout(); save(f, "07_distributions_vs_theory")

    f, axs = plt.subplots(2, 4, figsize=(11, 5)); T = R["mc_tests"].set_index("statistic")
    for ax, (k, t) in zip(axs.flat, (("chi2", "Chi-square, 42 numbers"), ("max_count", "Most drawn number"), ("min_count", "Least drawn number"), ("max_pair", "Most frequent pair"),
            ("max_triplet", "Most frequent triplet"), ("max_gap", "Longest absence (draws)"), ("overlap_mean", "Mean repeats per draw"), ("max_split_chi2", "Best structural split"))):
        v = R["_null"][k]; u = np.unique(v)
        b = np.arange(u[0] - .5, u[-1] + 1) if np.allclose(u, u.round()) and len(u) < 90 else 40
        ax.hist(v, b, color=PALE); ax.axvline(T.observed[k], color=ORANGE, lw=2); ax.set_title(t, pad=18); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.text(0, 1.03, f"observed {T.observed[k]:.4g}, p = {T.p_mc[k]:.2f}", transform=ax.transAxes, fontsize=8, color=INK2)
    f.tight_layout(); save(f, "08_monte_carlo")

    O = R["overlap_by_lag"]; f, axs = plt.subplots(1, 2, figsize=(10.5, 3.2)); b = 1.96 / np.sqrt(n)
    axs[0].axhspan(-1.96, 1.96, color="#ececec", lw=0); axs[0].bar(O.lag, O.z_overlap, .7, color=BLUE); axs[0].set(title="Numbers shared with the draw k back", xlabel="Lag k (draws)", ylabel="z score", ylim=(-4, 4))
    axs[1].axhspan(-b, b, color="#ececec", lw=0); axs[1].bar(O.lag, O.acf_sum, .7, color=BLUE); axs[1].set(title="Autocorrelation of the sum", xlabel="Lag k (draws)", ylabel="Autocorrelation", ylim=(-.12, .12)); f.tight_layout(); save(f, "09_serial_dependence")

    C = R["conditional"]; f, axs = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
    for ax, k in zip(axs, ("Draws since last appearance", "Appearances in last 10 draws")):
        c = C[C.condition == k]; i = np.arange(len(c)); y = 100 * c.conditional_probability
        ax.errorbar(i, y, yerr=[y - 100 * c.ci_low, 100 * c.ci_high - y], fmt="o", ms=8, color=BLUE, lw=2, mec="white", label="Observed, 95% interval"); ax.axhline(100 * P, **REF, label="Theory 14.29%"); ax.set(xticks=i, xticklabels=c.value, title=k, ylim=(8, 22)); ax.yaxis.grid(True)
    axs[0].set_ylabel("% drawn next time"); axs[0].legend(fontsize=8, loc="upper left"); f.tight_layout(); save(f, "10_conditional_probability")

    G = R["interval_dist"].iloc[:40]; f, ax = plt.subplots(figsize=(10, 3.1)); ax.bar(range(1, 41), G.observed, .7, color=BLUE, label="Observed intervals"); ax.plot(range(1, 41), G.geometric_expected, color=ORANGE, lw=2, label="Geometric law, p = 1/7")
    ax.set(xlabel="Draws between two appearances of the same number", ylabel="Cases"); ax.legend(); save(f, "11_interval_distribution")

    f, axs = plt.subplots(1, 2, figsize=(10.5, 3.4)); cs = R["cusum"].to_numpy(); axs[0].plot(dates, cs, color="#c4c4c4", lw=.7); k = abs(cs).max(0).argmax(); axs[0].plot(dates, cs[:, k], color=BLUE, lw=2)
    q95 = np.quantile(R["_null"].max_cusum, .95); [axs[0].axhline(v, **REF) for v in (q95, -q95)]; axs[0].text(dates.iloc[5], q95 + .06, f"95% limit for the largest of 42: {q95:.2f}", fontsize=8, color=INK2); axs[0].set(title=f"CUSUM of every number (largest: {k+1})", ylabel="Standardised CUSUM", ylim=(-2.3, 2.3))
    sc = R["split_scan"]; q95 = np.quantile(R["_null"].max_split_chi2, .95); axs[1].plot(dates.iloc[sc.draw - 1], sc.split_chi2, color=BLUE, lw=2); axs[1].axhline(q95, **REF); axs[1].text(dates.iloc[110], q95 + 1, f"95% limit for the best split: {q95:.0f}", fontsize=8, color=INK2); axs[1].set(title="Before/after difference at every split date", ylabel="Chi-square", ylim=(0, q95 + 12)); f.tight_layout(); save(f, "12_structural_breaks")

    L = R["lucky"]; f, ax = plt.subplots(figsize=(5.6, 3.1)); ax.bar(L.lucky, L["count"], .5, color=BLUE); ax.axhline(n / 6, **REF); ax.text(6.95, n / 6, f"Expected {n/6:.0f}", fontsize=8, color=INK2, va="center"); [ax.text(a, b - 32, b, ha="center", color="white") for a, b in zip(L.lucky, L["count"])]; ax.set(xlabel="Glückszahl", ylabel="Times drawn", ylim=(0, 300), xlim=(.4, 6.9)); save(f, "13_glueckszahl")

    p = np.sort(R["tests"].p_value); i = (np.arange(1, len(p) + 1) - .5) / len(p); f, ax = plt.subplots(figsize=(4.6, 4.2)); ax.plot([0, 1], [0, 1], **REF); ax.plot(i, p, "o", ms=6, color=BLUE, mec="white"); ax.set(xlabel="Expected if every lottery property is fair", ylabel="Observed p-value", xlim=(0, 1.02), ylim=(0, 1.02)); save(f, "14_p_value_plot")

    b = R["bayes_factors"]; f, ax = plt.subplots(figsize=(5.6, 3.4)); ax.plot(b.typical_bias_pct, b.log_BF10 / np.log(10), color=BLUE, lw=2, marker="o", ms=7, mec="white"); ax.axhline(0, **REF); ax.text(25.7, .4, "Data neutral", ha="right", fontsize=8, color=INK2); ax.set(xlabel="Assumed typical bias of a ball (%)", ylabel="log10 Bayes factor for bias"); ax.yaxis.grid(True); save(f, "15_bayes_factor")

    m = Mo["models"].iloc[1:].iloc[::-1]; i = np.arange(len(m)); f, axs = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    axs[0].errorbar(m.hits_per_draw, i, xerr=m.hits_per_draw - m.hits_ci_low, fmt="o", ms=8, color=BLUE, mec="white", lw=2); axs[0].axvline(M * P, **REF); axs[0].set(yticks=i, yticklabels=m.model, title="Correct numbers per draw (random: 0.857)", xlabel="Hits per 6-number pick, 95% interval")
    g = 1e3 * m.log_loss_gain_vs_uniform; axs[1].errorbar(g, i, xerr=[g - 1e3 * m.gain_ci_low, 1e3 * m.gain_ci_high - g], fmt="o", ms=8, color=BLUE, mec="white", lw=2); axs[1].axvline(0, **REF); axs[1].set(title="Probability forecast vs uniform (left is worse)", xlabel="Log-loss gain x 1,000, 95% interval"); f.tight_layout(); save(f, "16_model_comparison")

    f, ax = plt.subplots(figsize=(10, 3.5)); y = 100 * N.rel_freq; ax.errorbar(x, y, yerr=[y - 100 * N.wilson_low, 100 * N.wilson_high - y], fmt="o", ms=7, color=BLUE, mec="white", lw=1.5, label="Historical frequency, 95% interval"); ax.axhline(100 * P, **REF, label="Next-draw probability of every number: 14.29%")
    ax.set(xticks=x, xlim=(.3, 42.7), xlabel="Number", ylabel="% of draws", ylim=(9, 20)); ax.tick_params(axis="x", labelsize=7.5); ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.16)); save(f, "17_next_draw")

    from .core import matrices
    f, axs = plt.subplots(1, 2, figsize=(10.5, 3.3)); X = R["_X"]; c = X.cumsum(0) / np.arange(1, n + 1)[:, None] * 100; axs[0].plot(dates, c, color="#b9b9b9", lw=.6); axs[0].axhline(100 * P, **REF); axs[0].set(ylim=(4, 26), title="Cumulative frequency of all 42 numbers", ylabel="% of draws")
    for w, col in ((100, AQUA), (500, BLUE)):
        r = (X.cumsum(0)[w:] - X.cumsum(0)[:-w]) / w * 100; axs[1].plot(dates.iloc[w:], r.max(1), color=col, lw=2, label=f"{w}-draw window"); axs[1].plot(dates.iloc[w:], r.min(1), color=col, lw=2)
    axs[1].axhline(100 * P, **REF); axs[1].legend(ncol=2, fontsize=8, loc="upper right"); axs[1].set(ylim=(0, 32), title="Hottest and coldest number in a rolling window"); f.tight_layout(); save(f, "18_rolling_frequencies")
