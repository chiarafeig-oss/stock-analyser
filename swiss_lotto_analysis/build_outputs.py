"""Phase 6 - figures, workbook and report from saved results.
usage: python build_outputs.py STATS.pkl MODELS.pkl [figures] [workbook] [report]"""
import pickle, sys
from pathlib import Path
import pandas as pd
from lotto import core
R, Mo = (pickle.load(open(f, "rb")) for f in sys.argv[1:3]); what = sys.argv[3:] or ["figures", "workbook", "report"]
df = core.load("dataset/swiss_lotto_draws.csv"); out = Path("results"); out.mkdir(exist_ok=True)
val, cal, ctl = (pd.read_csv(f) for f in ("dataset/validation_report.csv", out / "calibration_fair_lotteries.csv", out / "controls.csv"))
if "figures" in what:
    from lotto import figures; figures.make(R, Mo, out / "figures", df.date)
if "workbook" in what:
    from lotto import workbook; workbook.build(out / "Swiss_Lotto_Analysis.xlsx", df, R, Mo, val, cal, ctl)
if "report" in what:
    from lotto import report; report.build(out / "Swiss_Lotto_Report.html", df, R, Mo, val, cal, ctl)
tabs = out / "tables"; tabs.mkdir(exist_ok=True)
for src in (R, {f"model_{k}": v for k, v in Mo.items()}):
    for k, v in src.items():
        if isinstance(v, pd.DataFrame) and not k.startswith("_"):
            v.to_csv(tabs / f"{k}.csv", index=v.index.name is not None, float_format="%.6g")
