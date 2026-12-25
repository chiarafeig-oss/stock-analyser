"""Positive/negative controls: the full pipeline on a SYNTHETIC lottery of known type.
usage: python tests/run_control.py {fair|bias|markov} SYNTH.csv OUT.csv"""
import sys; sys.path.insert(0, ".")
import pandas as pd
from lotto import analysis, core, models
kind, d = sys.argv[1], core.load(sys.argv[2])
t = analysis.run(d, 4000)["tests"]; m = models.run(d, fast=True)["models"]
s = t[t.p_holm < .05].sort_values("p_holm")
pd.DataFrame([dict(control=kind, tests_significant=len(s), strongest="; ".join(s.test[:3]), models_beating_uniform=(m.beats_uniform == "yes").sum(),
                   winners="; ".join(m.model[m.beats_uniform == "yes"]), best_hits=m.hits_per_draw[1:].max())]).to_csv(sys.argv[3], index=False)
