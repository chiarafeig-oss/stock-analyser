"""Phase 1b - two independent checks on the draws collected by collect.py.
 A. LotteryExtreme month pages: a separately maintained archive of the same draws.
 B. Swisslos' own per-year, per-weekday number frequency tables.
usage: python collect_crosscheck.py CACHE_DIR dataset/"""
import json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
import pandas as pd

cache, out = Path(sys.argv[1]), Path(sys.argv[2])
cache.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) statistics-research"}


def post(url, data, f):
    if not f.exists():
        for k in range(4):
            try:
                f.write_text(urllib.request.urlopen(urllib.request.Request(
                    url, urllib.parse.urlencode(data).encode(), UA), timeout=40).read().decode("utf-8", "replace"))
                time.sleep(.4); break
            except Exception as e:
                err = e; time.sleep(3 * 2 ** k)
        else:
            raise RuntimeError(f"{f.name}: {err}")
    return f.read_text()


freq = []
for y in range(2013, 2027):
    for day in (0, 1, 2):
        j = json.loads(post("https://www.swisslos.ch/swisslotto/rest/statistics/numbersfrequency",
                            {"sort-criterion": "numbers", "drawing-days": day, "drawing-period": y},
                            cache / f"freq_{y}_{day}.json"))
        freq.append((y, day, j))
if "--peek" in sys.argv:
    print(json.dumps(freq[0][2])[:3000]); sys.exit()
names = {0: "all", 1: "Wednesday", 2: "Saturday"}
rows = []
for y, d, j in freq:
    labels = [(k, int(c)) for k, g in zip(("main", "lucky"), j["xaxis"]["categories"]) for c in g["categories"]]
    data = j["chartData"][0]["data"]
    assert len(labels) == len(data) == 48
    rows += [dict(year=y, day=names[d], kind=k, number=c, count=v) for (k, c), v in zip(labels, data)]
pd.DataFrame(rows).to_csv(out / "swisslos_official_frequencies.csv", index=False)

rows = []
for ym in pd.period_range("2013-01", "2026-12", freq="M"):
    t = post("https://www.lotteryextreme.com/swiss-lotto/results", {"mode": "month", "year_month": str(ym)},
             cache / f"lx_{ym}.html")
    for m in re.finditer(r"class='cx'>(\d\d)\.(\d\d)\.(\d{4}).*?</tr>(.*?)(?=class='cx'|</TABLE>|\Z)", t, re.S):
        b = [int(x) for x in re.findall(r"<li>(\d+)", m.group(4))]
        rows.append(dict(date=f"{m.group(3)}-{m.group(2)}-{m.group(1)}",
                         **{f"n{i+1}": b[i] if len(b) > i else None for i in range(6)},
                         lucky=b[6] if len(b) > 6 else None))
pd.DataFrame(rows).to_csv(out / "crosscheck_lotteryextreme.csv", index=False)
print("months done; draws", len(rows))
