# Swiss Lotto 6/42 + Glückszahl: statistical analysis

Every draw from 12 January 2013 to 23 December 2026 (1,456 draws), taken from swisslos.ch.

**Result:** the draws are consistent with a fair lottery without memory. No test is significant after
correction for multiple testing, and none of ten forecasting models beats uniform probabilities.
The next-draw probability of every number is 6/42 = 14.29%.

| File | Contents |
|---|---|
| `results/Swiss_Lotto_Report.pdf` (and `.html`) | Full report |
| `results/Swiss_Lotto_Analysis.xlsx` | Workbook with live formulas on the draws |
| `dataset/swiss_lotto_draws.csv` | Clean dataset |
| `dataset/validation_report.csv` | Validation checks |
| `results/figures/` | 18 figures |
| `results/tables/` | Every result table as CSV |

## Reproduce

```bash
pip install -r requirements.txt
END=2026-12-25
python collect.py cache/main dataset/swisslos_raw.csv $END      # polite, resumable, about 5 minutes
python collect_crosscheck.py cache/cross dataset                # archive + official frequency tables
python validate.py dataset
mkdir -p work results
python run_analysis.py stats  dataset/swiss_lotto_draws.csv work/stats.pkl 20000   # about 1 minute
python run_analysis.py models dataset/swiss_lotto_draws.csv work/models.pkl        # about 2 minutes
python calibrate.py 100 1 work/cal_1.csv dataset/swiss_lotto_draws.csv             # known-fair lotteries
python tests/make_synthetic.py work/bias.csv bias && python tests/run_control.py bias work/bias.csv work/ctl_bias.csv
python build_outputs.py work/stats.pkl work/models.pkl          # figures, workbook, report, tables
node make_pdf.js results/Swiss_Lotto_Report.html results/Swiss_Lotto_Report.pdf    # needs Playwright
```

The saved calibration and control results are in `results/`; `build_outputs.py` reads them from there. To replace them,
concatenate the `cal_*.csv` and `ctl_*.csv` files into `results/calibration_fair_lotteries.csv` and `results/controls.csv`.
Open the workbook in Excel or LibreOffice once after rebuilding so that the formulas are calculated.
Synthetic lotteries in `tests/` only test the code and never enter the results. When extending the period, change
`END` and the final year and month in `collect_crosscheck.py`.

Random seeds are fixed. Models: `lotto/models.py`; tests: `lotto/analysis.py`; simulation: `lotto/montecarlo.py`.
