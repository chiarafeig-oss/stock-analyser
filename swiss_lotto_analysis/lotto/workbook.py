"""Excel workbook.  Counts, gaps and z scores are live formulas on the Draws sheet; model, simulation and
exact-test output is written as values and labelled as such."""
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L
from .core import *
from .analysis import WINDOWS

F = "Arial"; HEAD = PatternFill("solid", fgColor="1757AC")


def build(path, df, R, Mo, val, cal, ctl):
    wb = Workbook(); wb.remove(wb.active); n = len(df); last = n + 1; idx = []
    def sheet(name, title, note, about):
        ws = wb.create_sheet(name); ws["A1"] = title; ws["A1"].font = Font(name=F, size=14, bold=True); ws["A2"] = note; ws["A2"].font = Font(name=F, size=9, italic=True, color="666666")
        ws.sheet_view.showGridLines = False; idx.append((name, about)); return ws
    def head(ws, r, cols, c0=1):
        for j, c in enumerate(cols):
            x = ws.cell(r, c0 + j, str(c)); x.font = Font(name=F, size=10, bold=True, color="FFFFFF"); x.fill = HEAD; x.alignment = Alignment(wrap_text=True, vertical="center")
    def fmt(name, v):
        k = str(name).lower()
        if isinstance(v, (int, np.integer)): return "0"
        if any(s in k for s in ("freq", "share", "prob", "theoretical", "rate", "low", "high", "bayes", "posterior", "efficiency", "model_averaged", "ci")) and abs(v) <= 1.5 and "gain" not in k: return "0.00%"
        if k.startswith("p_") or k in ("p", "min_p") or "loss" in k or "gain" in k: return "0.0000" if abs(v) >= 1e-4 or v == 0 else "0.00E+00"
        return "0.000" if abs(v) < 10 else "0.0"
    def put(ws, r, t, c0=1, index=False, f=None):
        t = t.reset_index() if index else t; head(ws, r, [str(c).replace("_", " ") for c in t.columns], c0)
        for i, row in enumerate(t.itertuples(index=False), r + 1):
            for j, v in enumerate(row):
                if isinstance(v, (bool, np.bool_)): v = "yes" if v else "no"
                elif isinstance(v, np.integer): v = int(v)
                elif isinstance(v, (float, np.floating)): v = None if not np.isfinite(v) else float(v)
                elif v is None or v is pd.NaT: v = None
                elif isinstance(v, pd.Timestamp): v = v.date()
                c = ws.cell(i, c0 + j, v); c.font = Font(name=F, size=10)
                if hasattr(v, "year"): c.number_format = "dd.mm.yyyy"
                elif isinstance(v, (int, float)): c.number_format = f or fmt(t.columns[j], v)
        return r + len(t) + 2
    def width(ws, w=None, first=None):
        for j in range(1, ws.max_column + 1): ws.column_dimensions[L(j)].width = w or 12.5
        if first: ws.column_dimensions["A"].width = first
    def scale(ws, rng, div=True, lo=-3, hi=3):
        ws.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=lo, start_color="338CED", mid_type="num", mid_value=(lo + hi) / 2, mid_color="FFFFFF", end_type="num", end_value=hi, end_color="EC4647") if div
            else ColorScaleRule(start_type="min", start_color="FFFFFF", end_type="max", end_color="2370CD"))
    def simple(name, title, note, about, tabs, first=None, w=None, index=False):
        ws = sheet(name, title, note, about); r = 4
        for lab, t in tabs:
            if lab: ws.cell(r, 1, lab).font = Font(name=F, size=11, bold=True); r += 1
            r = put(ws, r, t, index=index) + 1
        width(ws, w, first); ws.freeze_panes = "B5" if len(tabs) == 1 else None; return ws

    # ---- Draws: headers in row 1 so that the sheet can be filtered and re-used
    ws = wb.create_sheet("Draws"); idx.append(("Draws", "All draws; sum, odd, low, consecutive and repeat columns are formulas"))
    head(ws, 1, ["Draw no", "Date", "Weekday", "N1", "N2", "N3", "N4", "N5", "N6", "Glückszahl", "Sum", "Odd numbers", "Low (1-21)", "Consecutive pairs", "Repeated from previous draw", "Source"])
    for i, r in enumerate(df.itertuples(), 2):
        for j, v in enumerate([i - 1, r.date.date(), r.weekday, r.n1, r.n2, r.n3, r.n4, r.n5, r.n6, r.lucky], 1): ws.cell(i, j, v)
        ws.cell(i, 11, f"=SUM(D{i}:I{i})"); ws.cell(i, 12, f"=SUMPRODUCT(MOD(D{i}:I{i},2))"); ws.cell(i, 13, f'=COUNTIF(D{i}:I{i},"<=21")'); ws.cell(i, 14, f"=SUMPRODUCT(--(E{i}:I{i}-D{i}:H{i}=1))")
        if i > 2: ws.cell(i, 15, f"=SUMPRODUCT(COUNTIF(D{i-1}:I{i-1},D{i}:I{i}))")
        ws.cell(i, 16, r.source); ws.cell(i, 2).number_format = "dd.mm.yyyy"
        for j in range(1, 17): ws.cell(i, j).font = Font(name=F, size=10)
    ws.freeze_panes = "D2"; ws.auto_filter.ref = f"A1:P{last}"; width(ws, 11)
    A = f"Draws!$D$2:$I${last}"; NO = f"Draws!$A$2:$A${last}"

    N = R["numbers"]; ws = sheet("Number frequencies", "Frequency of every number from 1 to 42", "Columns B to I are live formulas on Draws. Exact p-values, corrections and Wilson intervals are computed in Python.", "Counts, deviation from expectation, gaps, corrected p-values")
    ws["A3"], ws["C3"], ws["E3"] = "Draws", "Chi-square (corrected)", "p-value"; ws["B3"] = "=COUNT(Draws!A:A)"; ws["D3"] = "=SUMPRODUCT((B6:B47-C6:C47)^2/C6:C47)*41/36"; ws["F3"] = "=CHIDIST(D3,41)"; ws["D3"].number_format = "0.00"; ws["F3"].number_format = "0.000"
    head(ws, 5, ["Number", "Times drawn", "Expected", "Difference", "Relative frequency", "Theoretical", "z score", "Rank", "Draws since last", "Last date", "Mean interval", "Longest interval", "p exact", "p Holm", "p Benjamini-Hochberg", "95% low", "95% high"])
    for i, r in enumerate(N.itertuples(), 6):
        row = [r.number, f"=COUNTIF({A},A{i})", "=$B$3*6/42", f"=B{i}-C{i}", f"=B{i}/$B$3", "=6/42", f"=D{i}/SQRT($B$3*(6/42)*(36/42))", f"=RANK(B{i},$B$6:$B$47)", f"=$B$3-SUMPRODUCT(MAX(({A}=A{i})*{NO}))",
               r.last_date, r.mean_interval, r.max_interval, r.p_exact, r.p_holm, r.p_BH, r.wilson_low, r.wilson_high]
        for j, (v, f) in enumerate(zip(row, ["0", "0", "0.0", "0.0", "0.00%", "0.00%", "0.00", "0", "0", "dd.mm.yyyy", "0.00", "0", "0.000", "0.000", "0.000", "0.00%", "0.00%"]), 1):
            c = ws.cell(i, j, v if not isinstance(v, np.generic) else v.item()); c.number_format = f
    ws["A48"], ws["B48"] = "Total", "=SUM(B6:B47)"; ws["A49"] = "Chi-square is Pearson's statistic x 41/36, because six numbers are drawn without replacement; it has 41 degrees of freedom."
    scale(ws, "G6:G47"); width(ws, 12); ws.freeze_panes = "B6"

    ws = sheet("Rolling windows", "Times drawn in the latest 5 to 500 draws", "Live formulas on Draws. Colour shows the z score block on the right.", "Recent counts for windows of 5, 10, 25, 50, 100, 250 and 500 draws")
    head(ws, 4, ["Number"] + [f"Last {w}" for w in WINDOWS] + [""] + [f"z, last {w}" for w in WINDOWS])
    for i in range(5, 47):
        ws.cell(i, 1, i - 4)
        for j, w in enumerate(WINDOWS):
            ws.cell(i, 2 + j, f"=COUNTIF(Draws!$D${last-w+1}:$I${last},$A{i})"); c = ws.cell(i, 10 + j, f"=({L(2+j)}{i}-{w}/7)/SQRT({w}*6/49)"); c.number_format = "0.00"
    ws["A47"] = "Expected"; [ws.cell(47, 2 + j, w / 7) for j, w in enumerate(WINDOWS)]; [setattr(ws.cell(47, 2 + j), "number_format", "0.0") for j in range(7)]
    scale(ws, "J5:P46"); put(ws, 50, R["windows"]); width(ws, 12); ws.freeze_panes = "B5"

    simple("Pairs triplets quads", "Most frequent pairs, triplets and quadruplets", "p unadjusted ignores that all combinations were searched; use p Bonferroni.", "Top 25 of each, and how many combinations appeared 0, 1, 2 ... times",
           [(f"{a} (top 25)", R[k]) for k, a in (("pairs", "Pairs"), ("triplets", "Triplets"), ("quadruplets", "Quadruplets"))] + [(f"{a}: times drawn", R[k + "_multiplicity"]) for k, a in (("pairs", "Pairs"), ("triplets", "Triplets"), ("quadruplets", "Quadruplets"))], 16)
    for nm, k, t, d, f, lo, hi in (("Pair matrix", "pair_matrix", "Times each pair was drawn together (expected 25.4)", False, "0", 0, 0), ("Correlation matrix", "correlation", "Correlation between number indicators (theory: -1/41 = -0.024)", True, "0.000", -.1, .1),
            ("Transitions P", "transition_prob", "P(column number in next draw | row number in this draw); theory 14.29%", True, "0.0%", .05, .24), ("Transitions z", "transition_z", "z scores of the 1,764 transitions", True, "0.0", -4, 4)):
        ws = sheet(nm, t, "Computed in Python from Draws.", t); put(ws, 4, R[k].reset_index(), f=f); width(ws, 6.5, 14); scale(ws, "B5:AQ46", d, lo, hi); ws.freeze_panes = "B5"
        for i in range(5, 47): ws.cell(i, 1).number_format = "0"

    ws = sheet("Distributions", "Shape of the winning combinations", "Observed counts are live formulas; theory comes from enumerating all 5,245,786 combinations.", "Sum, odd/even, low/high, consecutive, repeats, range against exact theory"); c0 = 1
    for k, col, t in (("odd", "L", "Odd numbers"), ("low", "M", "Low numbers (1-21)"), ("consec_pairs", "N", "Consecutive pairs"), ("repeats", "O", "Repeated from previous"), ("sum", "K", "Sum"), ("range", None, "Highest minus lowest")):
        D = R["dist_" + k]; ws.cell(4, c0, t).font = Font(name=F, size=11, bold=True); head(ws, 5, ["Value", "Observed", "Expected", "Theory share"], c0)
        for i, r in enumerate(D.itertuples(), 6):
            v = [r.value, f"=COUNTIF(Draws!${col}$2:${col}${last},{L(c0)}{i})" if col else r.observed, r.expected, r.theory_share]
            for j, (x, f) in enumerate(zip(v, ["0", "0", "0.0", "0.00%"])): c = ws.cell(i, c0 + j, x); c.number_format = f
        c0 += 5
    width(ws, 10.5)

    simple("Intervals", "Intervals between appearances of the same number", "All 42 numbers pooled; geometric law with p = 1/7.", "Interval lengths against the geometric law", [("", R["interval_dist"].astype({"interval": str}))])
    simple("Calendar", "Wednesday/Saturday, monthly, seasonal and annual patterns", "p uniform tests each group against equal frequencies; BH corrects over all groups.", "Summary per weekday, month, season, year", [("", R["calendar_summary"])], 14)
    ws = sheet("Calendar cells", "z score of every number in every group", "Values beyond +/-3.9 would be needed for significance over the 588 number-by-year cells.", "Number-by-group z scores"); r = 4
    for k in ("weekday", "season", "month", "year"):
        t = R["cells_" + k].pivot(index="group", columns="number", values="z").rename_axis(k); r0 = r; r = put(ws, r, t.reset_index(), f="0.0"); scale(ws, f"B{r0+1}:AQ{r-2}")
        for i in range(r0 + 1, r - 1): ws.cell(i, 1).number_format = "0"
    width(ws, 6, 13)

    ws = sheet("Glueckszahl", "Glückszahl (1 to 6)", "Counts are live formulas on Draws; tests are computed in Python.", "Frequencies, intervals, transitions and simple forecasts"); y = R["lucky"]
    head(ws, 4, ["Glückszahl", "Times drawn", "Expected", "Relative frequency", "Theoretical", "95% low", "95% high", "p exact", "p Holm", "Last 50", "Last 100", "Draws since last", "Mean interval", "Longest interval"])
    for i, r in enumerate(y.itertuples(), 5):
        for j, (v, f) in enumerate(zip([r.lucky, f"=COUNTIF(Draws!$J$2:$J${last},A{i})", f"=COUNT(Draws!$J$2:$J${last})/6", f"=B{i}/COUNT(Draws!$J$2:$J${last})", "=1/6", r.wilson_low, r.wilson_high, r.p_exact, r.p_holm, f"=COUNTIF(Draws!$J${last-49}:$J${last},A{i})", f"=COUNTIF(Draws!$J${last-99}:$J${last},A{i})", r.draws_since_last, r.mean_interval, r.max_interval],
                ["0", "0", "0.0", "0.00%", "0.00%", "0.00%", "0.00%", "0.000", "0.000", "0", "0", "0", "0.00", "0"]), 1): c = ws.cell(i, j, v); c.number_format = f
    ws["A12"] = "Transitions: previous Glückszahl (row) to next (column)"; r = put(ws, 13, R["lucky_transitions"].reset_index(), f="0"); ws.cell(r, 1, "Forecasting test, same test block as the main models"); put(ws, r + 1, Mo["lucky_models"]); width(ws, 12, 22)

    simple("Serial dependence", "Overlap with earlier draws and autocorrelation of the sum", "Lags 1 to 50.", "Repeat counts and autocorrelation by lag", [("", R["overlap_by_lag"])])
    ws = sheet("Autocorrelations", "Autocorrelation of each number's appearance indicator", "Rows: lag in draws. Columns: number.", "42 numbers x 50 lags"); put(ws, 4, R["acf"].reset_index(), f="0.000"); width(ws, 7); scale(ws, "B5:AQ54", True, -.1, .1)
    for i in range(5, 55): ws.cell(i, 1).number_format = "0"
    simple("Conditional probability", "Does a number's past change its chance?", "Exact variance for sampling without replacement; first 100 draws are burn-in.", "P(drawn next) given absence, recent form, all-time rank", [("", R["conditional"])], 34)
    simple("Bayes and entropy", "Bayesian estimation and entropy", "BF10 above 1 favours unequal balls, below 1 favours a fair lottery.", "Bayes factors, posterior probabilities, entropy, statistical power", [("Bayes factor by assumed size of bias", R["bayes_factors"]), ("Entropy of number frequencies (bits)", R["entropy"]), ("Smallest bias detectable with 80% power", R["power"]), ("Posterior probability per number", R["bayes_posterior"])], 46)
    simple("Structural breaks", "CUSUM per number and best split date", "p asymptotic is per number; p holm corrects for 42 numbers.", "Change-point search", [("", R["breaks"])])
    simple("Monte Carlo", f"Observed history against {R['_meta']['reps']:,} simulated fair histories ({R['_meta']['simulated_draws']:,} draws)", "p mc is the share of fair histories at least as extreme.", "Null distributions of whole-history statistics", [("", R["mc_tests"]), ("Searches over calendar cells and rolling windows", R["scan_tests"]), ("Simulated draws against exact theory (checks the simulator)", R["mc_vs_exact"][R["mc_vs_exact"].feature != "sum"])], 24)
    simple("All tests", "Every hypothesis test, with multiplicity corrections", "Holm controls the chance of any false alarm; Benjamini-Hochberg controls the false discovery rate.", "Complete test register", [("", R["tests"])], 30)
    ws = wb["All tests"]; ws.column_dimensions["B"].width = 66; ws.column_dimensions["F"].width = 40
    simple("Calibration", "How the whole procedure behaves on lotteries of known type", "Synthetic lotteries, used only to test the method.", "False-alarm rate and positive controls", [("Known fair, biased and sequence-dependent lotteries", ctl), ("Fair histories: number of tests flagged in each", cal)], 20)
    m = Mo["models"]; simple("Model comparison", "Forecasting models on the untouched test block", "Uniform baseline: 1/7 for every number. Positive log-loss gain would mean better than uniform.", "Out-of-sample results of ten models", [("Chronological split", Mo["split"]), ("Test block results", m), ("Hyper-parameters, chosen on the validation block only", Mo["tuning"])], 26)
    simple("Test block hits", "Correct numbers per draw for every model's six-number pick", "Random expectation 0.857 per draw.", "Draw-by-draw backtest", [("", Mo["hits"])])

    ws = sheet("Next draw", "Next-draw probability assessment", "Probability used is 1/7 for every number: no test or model justified anything else. Historical columns are descriptive, not predictive.", "Phase 5 table for all 42 numbers")
    head(ws, 4, ["Number", "Times drawn", "Historical frequency", "Frequency, last 50", "Frequency, last 100", "Draws since last", "95% low", "95% high", "z score", "p exact", "p Holm", "Significant?", "Theoretical probability", "Bayesian estimate (diagnostic)", "Probability to use for next draw"])
    for i, r in enumerate(R["next_draw"].itertuples(), 5):
        q = i + 1
        for j, (v, f) in enumerate(zip([r.number, f"='Number frequencies'!B{q}", f"='Number frequencies'!E{q}", f"='Rolling windows'!E{i}/50", f"='Rolling windows'!F{i}/100", f"='Number frequencies'!I{q}", r.ci95_low, r.ci95_high, f"='Number frequencies'!G{q}", r.p_exact, r.p_holm, f'=IF(K{i}<0.05,"yes","no")', "=6/42", r.bayes_model_averaged, f"=M{i}"],
                ["0", "0", "0.00%", "0.0%", "0.0%", "0", "0.00%", "0.00%", "0.00", "0.000", "0.000", "@", "0.00%", "0.00%", "0.00%"]), 1): c = ws.cell(i, j, v); c.number_format = f
    width(ws, 13); ws.freeze_panes = "B5"
    simple("Validation", "Data validation", "Sources: swisslos.ch results page and frequency tables; lotteryextreme.com archive.", "Checks on completeness and accuracy", [("", val)], 70); wb["Validation"].column_dimensions["D"].width = 100

    ws = wb.create_sheet("Read me", 0); meta = R["_meta"]; ws.sheet_view.showGridLines = False
    lines = [("Swiss Lotto 6/42 + Glückszahl: statistical workbook", ""), (f"{n:,} draws, {meta['first']} to {meta['last']}. Source: swisslos.ch, cross-checked.", ""), ("Result: no test is significant after correction across the full register, and no model beat uniform probabilities. One oddity (number 36 in 2016) is on the Calendar cells and All tests sheets.", ""), ("Counts, z scores and gaps are live formulas on the Draws sheet. Simulation, exact-test and model results are values computed by the Python code in this folder.", ""), ("", ""), ("Sheet", "Contents")] + idx
    for i, (a, b) in enumerate(lines, 1): ws.cell(i, 1, a); ws.cell(i, 2, b)
    ws.column_dimensions["A"].width = 26; ws.column_dimensions["B"].width = 90
    for s in wb.worksheets:
        for row in s.iter_rows():
            for c in row:
                if c.value is not None and c.font.name != F: c.font = Font(name=F, size=10)
    ws["A1"].font = Font(name=F, size=14, bold=True); [setattr(ws.cell(6, j), "font", Font(name=F, size=10, bold=True)) for j in (1, 2)]
    order = ["Read me", "Next draw", "Draws", "Validation"]; wb._sheets = [wb[s] for s in order] + [s for s in wb._sheets if s.title not in order]
    wb.save(path)
