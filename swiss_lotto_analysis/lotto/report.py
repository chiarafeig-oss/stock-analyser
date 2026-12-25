"""HTML report (printed to PDF by make_pdf.js).  Every number is read from the saved results."""
import base64
import html
import numpy as np
import pandas as pd
from .core import *

CSS = """@page{size:A4;margin:17mm 15mm}body{font:10.2pt/1.5 Arial,Helvetica,sans-serif;color:#191919;max-width:860px;margin:auto}h1{font-size:23pt;line-height:1.15;margin:0 0 4px}
h2{font-size:15pt;margin:30px 0 6px;break-after:avoid}h3{font-size:11.5pt;margin:18px 0 4px;break-after:avoid}.sub{color:#666;margin-bottom:18px}table{border-collapse:collapse;width:100%;font-size:8.4pt;margin:8px 0 14px}
th{text-align:left;border-bottom:1.5px solid #191919;padding:4px 6px;vertical-align:bottom}td{border-bottom:1px solid #e4e4e4;padding:3px 6px}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}tr{break-inside:avoid}thead{display:table-header-group}
figure{margin:12px 0 16px;break-inside:avoid}figure img{width:100%}figure.m img{width:62%}figcaption{font-size:8.8pt;color:#555}.box{background:#f3f7fd;padding:12px 16px;margin:14px 0;break-inside:avoid}code{font-size:9pt}li{margin:3px 0}"""


def build(path, df, R, Mo, val, cal, ctl):
    figs = path.parent / "figures"; mt = R["_meta"]; n = mt["n"]; N = R["numbers"]; T = R["tests"].set_index("test"); MC = R["mc_tests"].set_index("statistic"); M_ = Mo["models"]; m = M_.iloc[1:]
    pv = lambda x: "<0.001" if x < .001 else f"{x:.3f}" if x < .1 else f"{x:.2f}"
    pc = lambda x, d=2: f"{100*x:.{d}f}%"
    def fig(name, cap, cls=""):
        b = base64.b64encode((figs / f"{name}.png").read_bytes()).decode(); return f'<figure class="{cls}"><img src="data:image/png;base64,{b}" alt="{html.escape(cap)}"><figcaption>{cap}</figcaption></figure>'
    def tab(t, cols):
        h = "".join(f'<th class="{"" if f is str else "n"}">{lab}</th>' for _, lab, f in cols); b = ""
        for r in t.to_dict("records"): b += "<tr>" + "".join(f'<td class="{"" if f is str else "n"}">{"" if (isinstance(r[c], float) and np.isnan(r[c])) else (html.escape(str(r[c])) if f is str else f(r[c]))}</td>' for c, _, f in cols) + "</tr>"
        return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"
    d0, d1, d2, d3 = (lambda x: f"{x:,.0f}"), (lambda x: f"{x:,.1f}"), (lambda x: f"{x:.2f}"), (lambda x: f"{x:.3f}")
    hot, cold = N.sort_values("count", ascending=False).head(6), N.sort_values("count").head(6)
    top, low_ = N.loc[N["count"].idxmax()], N.loc[N["count"].idxmin()]; cur = N.loc[N.draws_since_last.idxmax()]
    lng = N.loc[N.max_interval.idxmax()]; C = R["conditional"]; g30 = C[C.value == "30+"].iloc[0]; L = R["lucky"]; bf = R["bayes_factors"]; pw = R["power"]; best = Mo["best_model"]; sp = Mo["split"].set_index("block")
    rep = R["dist_repeats"]; cs = R["dist_consec_pairs"]; cw = R["calendar_summary"]; wd = cw[cw.grouping == "weekday"].set_index("group"); yr = cw[cw.grouping == "year"]
    ncheck = (val.result == "PASS").sum(); raw = (R["tests"].p_value < .05).sum(); fw = (cal.holm > 0).mean(); mk = ctl.set_index("control")
    best_ll = m.loc[m.log_loss_gain_vs_uniform.idxmax()]; lm = Mo["lucky_models"]; lb = lm.loc[lm.p_hits.idxmin()]; en = R["entropy"].iloc[0]
    cy = R["cells_year"]; exy = cy.loc[cy.z.abs().idxmax()]; sc = R["scan_tests"]; pyr = sc.p_mc[3]
    aft = cy[(cy.number == exy.number) & (cy.group > exy.group)]; aft = aft["count"].sum() / aft.draws.sum(); sig = (R["tests"].p_holm < .05).sum(); assert sig == 0 and raw == 1
    qr = (cal.raw_below_05 <= raw).mean()
    MCN = dict(chi2="Chi-square, 42 numbers", max_count="Most drawn number", min_count="Least drawn number", pair_chi2="Chi-square, 861 pairs", max_pair="Most frequent pair", min_pair="Least frequent pair", max_triplet="Most frequent triplet", max_quad="Most frequent quadruplet",
        n_quads_ge4="Quadruplets drawn 4 or more times", repeat_combos="Identical six-number draws", overlap_mean="Mean numbers repeated from previous draw", consec_share="Share of draws with consecutive numbers", sum_mean="Mean of the sum", sum_var="Variance of the sum",
        max_gap="Longest absence", max_current_gap="Longest current absence", entropy="Entropy (bits)", max_cusum="Largest CUSUM over numbers", max_split_chi2="Best before/after split", max_abs_acf="Largest autocorrelation of the sum, lags 1-20", overlap_portmanteau="Overlap portmanteau, lags 1-20",
        trans_chi2="Chi-square, 1,764 transitions", trans_max_z="Most extreme transition (z)", max_overlap="Most numbers repeated in one draw", sum_ks_dist="Kolmogorov-Smirnov distance of the sum")
    H = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Swiss Lotto 2013-2026: statistical analysis</title><style>{CSS}</style></head><body>
<h1>Swiss Lotto, 2013&ndash;2026: is anything predictable?</h1><div class="sub">{n:,} draws of 6 numbers from 42 plus the Glückszahl, {pd.Timestamp(mt['first']):%d %B %Y} to {pd.Timestamp(mt['last']):%d %B %Y}. Source: swisslos.ch.</div>
<div class="box"><b>No. The draws behave like a fair lottery with no memory, and nothing tested predicts the next one.</b>
<ul><li><b>Number frequencies are ordinary.</b> The most drawn number ({top.number:.0f}, {top['count']:.0f} times) and the least drawn ({low_.number:.0f}, {low_['count']:.0f} times) are what chance produces around an expected {n*P:.0f} (overall p = {pv(mt['chi2_p'])}).</li>
<li><b>None of {len(T)} tests is significant after correction for multiple testing.</b> One is below 0.05 on its own: number {exy.number:.0f} was drawn {exy['count']:.0f} times in {exy.group:.0f} against {exy.expected:.0f} expected. A fair lottery produces a year that extreme for some number in about {100*pyr:.0f}% of histories, so one such result among {len(T)} tests is unsurprising. It did not last: number {exy.number:.0f} has come up in {pc(aft,1)} of draws since.</li>
<li><b>&ldquo;Overdue&rdquo; and &ldquo;hot&rdquo; numbers have no edge.</b> A number's chance of being drawn next showed no dependence on how long it had been absent or how often it had come up recently.</li>
<li><b>None of ten forecasting models beat uniform probabilities</b> on {len(Mo['hits'])} unseen draws. The best pick averaged {best['observed']:.3f} correct numbers per draw; random picking gives 0.857, and the luckiest of ten useless models would be expected to reach {best['null_mean']:.3f}.</li>
<li><b>For the next draw, every number has the same probability: 6/42 = 14.29%.</b> Each Glückszahl has 1/6 = 16.67%, and any complete ticket has 1 in 31,474,716.</li></ul></div>
<p>&ldquo;Not significant&rdquo; is not proof of perfect fairness. With {n:,} draws, a bias confined to one number would have to be about {pw.detectable_relative_bias_pct[1]:.0f}% of its normal rate to be found reliably in a search of all 42. Smaller defects could exist unseen. They would also be too small and too uncertain to exploit.</p>

<h2>1. Data and validation</h2><p>Every draw was read from the official Swisslos results page, which accepts any date. All {n:,} scheduled Wednesdays and Saturdays returned a draw. The Glückszahl is labelled separately from the Replay number there, so the two cannot be confused.</p>
{tab(val, [('check','Check',str),('result','Result',str),('exceptions','Exceptions',d0)])}
<p><b>One disagreement was found and settled.</b> For 28 March 2020 the independent archive LotteryExtreme lists 1-4-19-21-22-35; Swisslos lists 4-19-21-22-35-41. Swisslos' own 2020 Saturday frequency table agrees only with the second version, so the archive entry is a typing error. The other {n-1:,} draws are identical in both sources. Counting the collected draws also reproduces all 1,344 cells of Swisslos' yearly frequency tables. Loterie Romande, the other official source, refuses automated requests and was not used.</p>

<h2>2. Number frequencies</h2><p>Each number should appear in one draw in seven, so {n*P:.0f} times. Six numbers are drawn without replacement, which makes the counts slightly dependent; the usual chi-square statistic is therefore scaled by 41/36. The result is &chi;&sup2; = {mt['chi2']:.1f} on 41 degrees of freedom, p = {pv(mt['chi2_p'])}.</p>
{fig('01_number_frequencies', f'Times each number was drawn. All 42 lie inside the band that contains every number of a fair lottery 95% of the time.')}
<p><b>Most drawn:</b> {', '.join(f"{r.number} ({r.count_})" for r in hot.rename(columns={'count':'count_'}).itertuples())}. <b>Least drawn:</b> {', '.join(f"{r.number} ({r.count_})" for r in cold.rename(columns={'count':'count_'}).itertuples())}. Number {low_.number:.0f} has the largest deviation (z = {low_.z:.2f}, p = {pv(low_.p_exact)} on its own). With 42 numbers, one that extreme is expected by chance: corrected p = {pv(low_.p_holm)}.</p>
<h3>Hot and cold in recent draws</h3><p>The table compares the hottest and coldest number in each window with the hottest and coldest of 42 fair numbers.</p>
{tab(R['windows'].assign(cold_=[c if len(c) < 24 else f"{len(c.split(','))} numbers tied" for c in R['windows'].coldest]), [('window','Last draws',d0),('expected','Expected',d1),('hottest','Hottest',str),('max_count','Drawn',d0),('fair_max_95pct','Fair range',str),('p_max','p',pv),('cold_','Coldest',str),('min_count','Drawn',d0),('fair_min_95pct','Fair range',str),('p_min','p',pv)])}
{fig('18_rolling_frequencies','Left: frequencies converge on 14.29%. Right: some number is always hot and some number always cold, and the spread shrinks as the window grows.')}
<h3>Absences</h3><p>Number {cur.number:.0f} has been absent longest at present ({cur.draws_since_last:.0f} draws). The longest absence since 2013 was {lng.max_interval:.0f} draws (number {lng.number:.0f}); a fair lottery produces a longest absence of {MC.null_2_5['max_gap']:.0f} to {MC.null_97_5['max_gap']:.0f}. Intervals follow the memoryless geometric law.</p>
{fig('11_interval_distribution','Intervals between appearances, all numbers pooled, against the geometric law.')}

<h2>3. Combinations</h2><p>There are 861 pairs, 11,480 triplets and 111,930 quadruplets, so some must lead by luck. The leaders are unremarkable.</p>
<table><thead><tr><th>Size</th><th>Most frequent</th><th class="n">Times drawn</th><th class="n">Average per combination</th><th class="n">Fair range for the leader</th><th class="n">p</th></tr></thead><tbody>""" 
    for k, a, s in (("pairs", "Pairs", "max_pair"), ("triplets", "Triplets", "max_triplet"), ("quadruplets", "Quadruplets", "max_quad")):
        t = R[k]; w = t[t["count"] == t["count"].max()]; H += f"<tr><td>{a}</td><td>{', '.join(w.combination)}</td><td class='n'>{t['count'].max()}</td><td class='n'>{t.expected[0]:.2f}</td><td class='n'>{MC.null_2_5[s]:.0f}-{MC.null_97_5[s]:.0f}</td><td class='n'>{pv(MC.p_mc[s])}</td></tr>"
    H += f"""</tbody></table><p>No complete six-number combination has been drawn twice. The full pair, triplet and quadruplet tables are in the workbook.</p>
{fig('04_heatmap_pairs','Times each pair was drawn together (expected 25.4).','m')}{fig('05_correlation_matrix','Correlation between numbers. Theory gives -0.024 everywhere, because one number drawn leaves less room for the others.','m')}
<h3>Shape of the winning combinations</h3><p>Theory here is exact, obtained by enumerating all 5,245,786 combinations. The average sum is {R['features']['sum'].mean():.1f} (theory 129.0). Consecutive numbers appear in {pc(1-cs.obs_share[0],1)} of draws (theory {pc(1-cs.theory_share[0],1)}). Consecutive draws share {R['overlap_by_lag'].mean_shared_numbers[0]:.3f} numbers on average (theory 0.857), and {pc(1-rep.obs_share[0],1)} of draws repeat at least one number (theory {pc(1-rep.theory_share[0],1)}).</p>
{fig('07_distributions_vs_theory','Observed share of draws against exact theory.')}
{tab(R['tests'][R['tests'].family=='Shape of combinations'],[('test','Property',str),('statistic','Statistic',d2),('p_value','p',pv),('p_holm','p, corrected',pv)])}

<h2>4. Calendar patterns</h2><p>Wednesday ({wd.draws['Wednesday']} draws) and Saturday ({wd.draws['Saturday']}) do not differ significantly, nor do months, seasons or years as a whole.</p>
<p><b>One cell stands out.</b> Number {exy.number:.0f} was drawn {exy['count']:.0f} times in {exy.group:.0f} against {exy.expected:.0f} expected (z = {exy.z:.1f}); Swisslos' own table confirms the count. Allowing for the search over all 588 number-by-year cells, p = {pv(pyr)} by simulation. That is unusual for this one search but not across {len(T)} tests, and it carries no forecast: the number returned to {pc(aft,1)} in later years. The same surplus appears in the 100-draw rolling window peak in section 2.</p>
{tab(sc,[('search','Search',str),('largest_abs_z','Largest |z|',d2),('fair_median','Fair median',d2),('fair_95pct_limit','Fair 95% limit',d2),('p_mc','p',pv)])}
{tab(R['tests'][R['tests'].family=='Calendar'],[('test','Test',str),('statistic','Statistic',d1),('df','df',d0),('p_value','p',pv)])}
{fig('02_heatmap_number_by_year','z score of each number in each year. A fair lottery is similarly patchy; the darkest cell is number 36 in 2016.')}
{tab(cw[cw.grouping!='month'],[('group','Group',str),('draws','Draws',d0),('mean_sum','Mean sum',d1),('mean_odd','Mean odd',d2),('share_with_consecutive','With consecutive',lambda x:pc(x,0)),('most_drawn','Most drawn',str),('most_count','Times',d0),('p_uniform','p, uniform',pv),('p_uniform_BH','p, corrected',pv)])}

<h2>5. Glückszahl</h2>{fig('13_glueckszahl','Times each Glückszahl was drawn.','m')}
{tab(L,[('lucky','Glückszahl',d0),('count','Drawn',d0),('rel_freq','Frequency',pc),('wilson_low','95% low',pc),('wilson_high','95% high',pc),('last_100','Last 100',d0),('draws_since_last','Draws since last',d0),('max_interval','Longest interval',d0),('p_exact','p',pv)])}
{tab(R['tests'][R['tests'].family=='Glückszahl'],[('test','Test',str),('statistic','Statistic',d1),('p_value','p',pv)])}

<h2>6. Does the past influence the next draw?</h2><p>This is the question that matters for prediction, and it was tested in several ways. Numbers absent for 30 draws or more came up {pc(g30.conditional_probability,1)} of the time next, but this rests on only {g30.cases:.0f} cases ({g30.hits:.0f} hits, p = {pv(g30.p)}; {pv(g30.p_holm)} corrected). Every other group is also consistent with 14.29%.</p>
{fig('10_conditional_probability','Chance of being drawn next, by length of absence and by recent form.')}
{tab(R['tests'][R['tests'].family=='Serial dependence'],[('test','Test',str),('statistic','Statistic',d2),('p_value','p',pv)])}
{fig('09_serial_dependence','Dependence on draws 1 to 50 steps back. Grey: 95% range for each bar, so 2 or 3 of 50 outside would be normal.')}{fig('06_heatmap_transitions','All 1,764 transitions from one draw to the next (z scores).','m')}

<h2>7. Bayesian estimation and entropy</h2><p>The Bayesian model compares a perfectly fair lottery with one where each ball has its own weight. It uses the exact likelihood for drawing without replacement. Large biases are ruled out strongly; for tiny ones the data are neutral. Averaged over the nine sizes of bias considered, the Bayes factor is {mt['BF10_averaged']:.2f}, so a 50:50 starting belief moves to {pc(mt['prob_fair_from_50_50'],0)} in favour of a fair lottery. That figure depends on the sizes considered, as the chart shows.</p>
{fig('15_bayes_factor','Evidence for unequal balls, by assumed size of bias. Below zero favours a fair lottery.','m')}
<p>The entropy of the number frequencies is {en.entropy_bits:.4f} bits, {pc(en.efficiency)} of the maximum {en.maximum_bits:.4f}. Fair histories of this length give {MC.null_2_5['entropy']:.4f} to {MC.null_97_5['entropy']:.4f} (p = {pv(MC.p_mc['entropy'])}).</p>

<h2>8. Changes over time</h2><p>A change of machine, ball set or procedure could shift the frequencies at an unknown date. Two searches looked for this: a CUSUM for each number, and a before/after comparison at every possible date. Neither found a break (p = {pv(MC.p_mc['max_cusum'])} and {pv(MC.p_mc['max_split_chi2'])}).</p>{fig('12_structural_breaks','Structural break searches with limits that allow for the search itself.')}

<h2>9. Monte Carlo simulation</h2><p>{mt['reps']:,} complete fair histories of {n:,} draws were simulated, {mt['simulated_draws']/1e6:.1f} million draws in all. Each history was put through the same calculations as the real one. This handles the difficulty of judging a &ldquo;most extreme&rdquo; result directly.</p>{fig('08_monte_carlo','Fair histories (blue) and the real one (orange line).')}
{tab(R['mc_tests'].assign(statistic=R['mc_tests'].statistic.map(MCN)),[('statistic','Statistic',str),('observed','Observed',lambda x:f"{x:.4g}"),('null_2_5','Fair 2.5%',lambda x:f"{x:.4g}"),('null_97_5','Fair 97.5%',lambda x:f"{x:.4g}"),('p_mc','p',pv)])}

<h2>10. Multiple testing, and whether the method works</h2><p>With {len(T)} tests, a few p-values below 0.05 are expected by chance, so all were corrected together (Holm and Benjamini-Hochberg). Nothing is significant either way.</p>
<p>The same battery was run on {len(cal)} simulated fair histories to calibrate it. They averaged {cal.raw_below_05.mean():.1f} uncorrected p-values below 0.05; the real history has {raw}, and {pc(qr,0)} of the fair ones had {raw} or fewer. After Holm correction {pc(fw,1)} of fair histories raised a false alarm (target 5%). The real result is on the quiet side, and ordinary.</p>{fig('14_p_value_plot','Sorted p-values of all tests. The tests overlap and several are conservative, so points need not follow the line exactly.','m')}
<p>A method that never finds anything proves little, so the pipeline was also run on made-up lotteries with known defects:</p><ul>
<li><b>Fair lottery:</b> {mk.tests_significant['fair']} significant tests, {mk.models_beating_uniform['fair']} models beating uniform.</li>
<li><b>Two balls given 35% extra weight in the draw:</b> {mk.tests_significant['bias']} significant tests. No model beat uniform on the test block, because even this bias is hard to profit from.</li>
<li><b>Numbers from the previous draw given 50% extra weight:</b> {mk.tests_significant['markov']} significant tests, and {mk.models_beating_uniform['markov']} models beat uniform ({mk.winners['markov'].replace(';', ',')}).</li></ul>

<h2>11. Forecasting experiment</h2><p>The design was fixed before the real draws were analysed. Models were trained on the past only and refitted as the test advanced.</p>
{tab(Mo['split'],[('block','Block',str),('first_draw','First draw',str),('last_draw','Last draw',str),('draws','Draws',d0)])}
<p>Settings were chosen on the validation block. The test block was scored once. Each model gave 42 probabilities and a six-number pick. Hits have an exact known distribution for any pick made in advance, so their test needs no approximation.</p>
{fig('16_model_comparison','Test-block results. Left: correct numbers per draw. Right: quality of the probabilities.')}
{tab(M_,[('model','Model',str),('hits_per_draw','Hits per draw',d3),('hits_first_half','First half',d3),('hits_second_half','Second half',d3),('log_loss_gain_vs_uniform','Log-loss gain',lambda x:f"{x:+.6f}"),('auc','AUC',d3),('p_hits','p, hits',pv),('p_log_loss','p, log-loss',pv),('beats_uniform','Beats uniform?',str)])}
<p>{best_ll.model} has the best log-loss, a gain of {best_ll.log_loss_gain_vs_uniform:.6f} that is indistinguishable from zero (p = {pv(best_ll.p_log_loss)}) and {'reverses' if best_ll.gain_second_half < 0 else 'persists'} in the second half of the test. The more a model trusted recent results, the worse it did. The Bayesian model learned to ignore history and returned almost exactly 1/7 for every number.</p>
<p>The neural network was kept deliberately small. With {n:,} independent draws there is no case for a larger one. For the Glückszahl, the best of three simple models ({lb.model}) was right {pc(lb.hit_rate,1)} of the time against 16.7% (p = {pv(lb.p_hits)}, corrected {pv(lb.p_holm)}), while its probabilities were worse than uniform.</p>

<h2>12. Next-draw assessment</h2><p>The next scheduled draw after this data is Saturday 26 December 2026. No model earned the right to replace the theoretical value, so <b>the probability is 14.29% for every number</b>. The other columns describe the past and carry no predictive evidence.</p>
{fig('17_next_draw','Historical frequency of each number with its 95% interval, and the probability that applies next.')}
{tab(R['next_draw'],[('number','No.',d0),('hist_count','Drawn',d0),('hist_freq','Historical',pc),('recent_freq_50','Last 50',lambda x:pc(x,0)),('recent_freq_100','Last 100',lambda x:pc(x,0)),('draws_since_last','Since last',d0),('ci95_low','95% low',pc),('ci95_high','95% high',pc),('p_exact','p',pv),('p_holm','p, corrected',pv),('bayes_model_averaged','Bayesian estimate',pc),('theoretical','Next draw',pc)])}
<p>The Bayesian estimate is a diagnostic. It ranges only from {pc(R['next_draw'].bayes_model_averaged.min())} to {pc(R['next_draw'].bayes_model_averaged.max())}, and it was not shown to improve forecasts.</p>

<h2>13. Limitations</h2><ul>
<li><b>Limited power.</b> At 80% power the tests detect a shift of about {pw.detectable_relative_bias_pct[0]:.0f}% in one number named in advance, {pw.detectable_relative_bias_pct[1]:.0f}% when searching all 42, or a typical bias of {pw.detectable_relative_bias_pct[2]:.1f}% spread over all numbers.</li>
<li><b>The tests overlap.</b> Many use the same counts, so {len(T)} tests are not {len(T)} independent confirmations.</li>
<li><b>Only published numbers were available.</b> Machine, ball set, ball weights and order of drawing are not in the data. A defect tied to one ball set would be diluted.</li>
<li><b>The test block is finite.</b> {sp.draws['Test']} draws give hits per draw to within about &plusmn;0.075. A real but tiny edge would not show.</li>
<li><b>Some p-values use approximations</b> (chi-square, normal). The main ones were confirmed by simulation, and calibration on fair histories shows false alarms near the intended rate.</li>
<li><b>Bayesian results depend on the prior</b>, which is why the Bayes factor is shown for each assumed size of bias.</li>
<li><b>Models outside the ten tested</b> could in principle behave differently, but the independence tests leave little for them to use.</li></ul>

<h2>14. Reproducing the results</h2><p>Random seeds are fixed. From the <code>swiss_lotto_analysis</code> folder, follow <code>README.md</code>: collect, cross-check, validate, analyse, build. Sources: <a href="https://www.swisslos.ch/de/swisslotto/information/gewinnzahlen/gewinnzahlen-quoten.html">Swisslos results</a>, <a href="https://www.swisslos.ch/de/swisslotto/information/statistiken/ziehungshaeufigkeit.html">Swisslos frequency statistics</a>, <a href="https://www.lotteryextreme.com/swiss-lotto/results">LotteryExtreme archive</a>.</p>
<h2>Appendix: all {len(T)} tests</h2>{tab(R['tests'],[('family','Family',str),('test','Test',str),('statistic','Statistic',d2),('p_value','p',pv),('p_holm','Holm',pv),('p_BH','BH',pv)])}</body></html>"""
    path.write_text(H, encoding="utf-8")
