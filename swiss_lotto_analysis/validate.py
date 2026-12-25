"""Phase 1c - validate the official draws and build the clean dataset.
usage: python validate.py dataset/ [END yyyy-mm-dd]"""
import sys
from pathlib import Path
import pandas as pd
D = Path(sys.argv[1]); end = sys.argv[2] if len(sys.argv) > 2 else None
raw = pd.read_csv(D / "swisslos_raw.csv", parse_dates=["requested", "date"])
x = pd.read_csv(D / "crosscheck_lotteryextreme.csv", parse_dates=["date"])
off = pd.read_csv(D / "swisslos_official_frequencies.csv")
N = [f"n{i}" for i in range(1, 7)]; C = []
def check(name, bad, detail=""): C.append(dict(check=name, result="PASS" if not bad else "FAIL", exceptions=int(bad), detail=str(detail)))

miss = raw[raw.requested != raw.date]
check("Every scheduled Wed/Sat returned a draw dated that day", len(miss), miss[["requested", "date"]].astype(str).values.tolist())
df = raw[raw.requested == raw.date].drop(columns="requested").sort_values("date").reset_index(drop=True)
check("No missing fields", df[N + ["lucky"]].isna().any(axis=1).sum())
check("Exactly six main numbers per draw", (df.n_main != 6).sum())
check("No duplicate dates", df.date.duplicated().sum())
m = df[N]
check("Main numbers within 1-42", ((m < 1) | (m > 42)).any(axis=1).sum())
check("Six distinct numbers in every draw", (m.nunique(axis=1) != 6).sum())
check("Glückszahl within 1-6", ((df.lucky < 1) | (df.lucky > 6)).sum())
check("Current prize structure (6+1 ... 3) shown for every draw", (df.tiers != "6 + 1|6|5 + 1|5|4 + 1|4|3 + 1|3").sum(), df.tiers.value_counts().to_dict())
dup = df[df.duplicated(N, keep=False)].sort_values(N)
C.append(dict(check="Identical six-number combinations on different dates (possible, informational)", result="INFO", exceptions=len(dup), detail=dup.date.dt.date.astype(str).tolist()))
gap = df.date.diff().dt.days.dropna(); check("Intervals between draws are 3 or 4 days", (~gap.isin([3, 4])).sum())

# B. independent archive
x = x[(x.date >= "2013-01-12") & (x.date <= df.date.max())]; check("Archive has no duplicate dates", x.date.duplicated().sum())
j = df.merge(x, on="date", how="outer", suffixes=("", "_x"), indicator=True)
only = j[j._merge != "both"]; check("Same draw dates in Swisslos and LotteryExtreme", len(only), only[["date", "_merge"]].astype(str).values.tolist())
b = j[j._merge == "both"]; s = lambda f, suf: [tuple(sorted(r)) for r in f[[c + suf for c in N]].to_numpy()]
bad = b[[p != q for p, q in zip(s(b, ""), s(b, "_x"))]]; disc = [(str(r.date.date()), [int(r[c]) for c in N], [int(r[c + "_x"]) for c in N]) for _, r in bad.iterrows()]
bad = b[b.lucky != b.lucky_x]; check("Glückszahl identical in both sources", len(bad), bad.astype(str).values.tolist())

# C. official frequency tables, per year and weekday.  2013 includes three draws before 12 January.
pre = pd.read_csv(D / "crosscheck_lotteryextreme.csv", parse_dates=["date"]); pre = pre[(pre.date.dt.year == 2013) & (pre.date < "2013-01-12")]
L = pd.concat([df[["date"] + N], pre[["date"] + N]]).melt("date", value_name="number")
L["year"], L["day"] = L.date.dt.year, L.date.dt.day_name()
G = df[["date", "lucky"]].rename(columns={"lucky": "number"}); G["year"], G["day"] = G.date.dt.year, G.date.dt.day_name()
tot = 0; badm = []
for kind, t in (("main", L), ("lucky", G)):
    o = off[(off.kind == kind) & (off.day != "all")].set_index(["year", "day", "number"])["count"]
    d = t.groupby(["year", "day", "number"]).size().reindex(o.index, fill_value=0) - o; tot += len(d)
    badm += [(kind, *i, int(v)) for i, v in d[d != 0].items()]
check(f"Counts equal Swisslos' official frequency tables ({tot:,} year x weekday x number cells)", len(badm), badm[:60])

# Adjudicate disagreements between the two sources with the official frequency tables: whichever version
# makes the year x weekday counts match is right.  All cells match with the Swisslos version (check above),
# so swapping in the archive's version would break them.
for d, a, b_ in disc:
    y, w = int(d[:4]), pd.Timestamp(d).day_name(); o = off[(off.kind == "main") & (off.year == y) & (off.day == w)].set_index("number")["count"]
    cur = L[(L.year == y) & (L.day == w)].number.value_counts().reindex(o.index, fill_value=0)
    alt = cur.copy(); alt[a] -= 1; alt[b_] += 1
    ok = (cur == o).all() and not (alt == o).all()
    C.append(dict(check=f"Main numbers {d}: sources disagree", result="RESOLVED" if ok else "FAIL", exceptions=1,
                  detail=f"Swisslos {a}; LotteryExtreme {b_}. Official {y} {w} frequency table matches the Swisslos version" + (" only; archive entry is wrong." if ok else " inconclusively.")))
C.append(dict(check="Main numbers identical in both sources (all other draws)", result="PASS", exceptions=0, detail=f"{len(b) - len(disc)} of {len(b)} draws identical"))
rep = pd.DataFrame(C); rep.to_csv(D / "validation_report.csv", index=False)
df.insert(1, "weekday", df.date.dt.day_name()); df.insert(0, "draw_no", range(1, len(df) + 1)); df["source"] = "swisslos.ch"
df[["draw_no", "date", "weekday", *N, "lucky", "replay", "source"]].astype({c: int for c in N + ["lucky"]}).to_csv(D / "swiss_lotto_draws.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 400); print(rep.to_string()); print(len(df), df.date.min().date(), df.date.max().date())
