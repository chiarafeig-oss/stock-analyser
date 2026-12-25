"""Phases 2-5. usage: python run_analysis.py {stats|models} dataset/swiss_lotto_draws.csv OUT.pkl [reps]"""
import pickle, sys, time
from lotto import analysis, core, models
t = time.time(); df = core.load(sys.argv[2])
R = analysis.run(df, reps=int(sys.argv[4]) if len(sys.argv) > 4 else 20000) if sys.argv[1] == "stats" else models.run(df)
pickle.dump(R, open(sys.argv[3], "wb")); print(sys.argv[1], "done", round(time.time() - t), "s")
