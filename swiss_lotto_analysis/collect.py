"""Phase 1a - download every Swiss Lotto draw from the official Swisslos results page.

The page takes a date and shows that day's draw; for a day without a draw it shows the previous one.
We request every scheduled day (Wed/Sat) and store the date the PAGE reports, never the one we asked for.
Raw result fragments are cached so that parsing can be audited and downloads resumed.
usage: python collect.py CACHE_DIR dataset/swisslos_raw.csv [END yyyy-mm-dd]"""
import datetime as dt, re, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

URL = "https://www.swisslos.ch/de/swisslotto/information/gewinnzahlen/gewinnzahlen-quoten.html"
UA = "Mozilla/5.0 (X11; Linux x86_64) statistics-research"
cache, out = Path(sys.argv[1]), Path(sys.argv[2])
end = dt.date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else dt.date.today()
cache.mkdir(parents=True, exist_ok=True)


def fetch(day):
    f = cache / f"{day}.html"
    if f.exists():
        return
    s = day.strftime("%d.%m.%Y")
    body = urllib.parse.urlencode({"formattedFilterDate": s, "filterDate": s,
                                   "currentDate": end.strftime("%d.%m.%Y")}).encode()
    for k in range(4):
        try:
            t = urllib.request.urlopen(urllib.request.Request(URL, body, {"User-Agent": UA}),
                                       timeout=40).read().decode("utf-8", "replace")
            i, j = t.index('id="swissLottoStatisticsQuotesForm"'), t.index("quotes__extra-game-table")
            f.write_text(t[i:j]); time.sleep(.15)
            return
        except Exception as e:
            err = e; time.sleep(3 * 2 ** k)
    print("FAILED", day, err, flush=True)


def parse(day):
    t = (cache / f"{day}.html").read_text()
    shown = re.search(r'id="formattedFilterDate" value="(\d\d)\.(\d\d)\.(\d{4})"', t)
    get = lambda c: [int(x) for x in re.findall(
        r'actual-numbers__number___' + c + r'">\s*<span[^>]*>\s*(\d+)\s*<', t)]
    main, lucky, replay = get("normal"), get("lucky"), get("replay")
    tiers = "|".join(re.findall(r'class="correct-number">\s*([^<]+?)\s*<', t))
    return dict(requested=day, date="-".join(shown.groups()[::-1]) if shown else None,
                **{f"n{i+1}": main[i] if i < len(main) else None for i in range(6)},
                n_main=len(main), lucky=lucky[0] if lucky else None,
                replay=replay[0] if replay else None, tiers=tiers)


days = [d for d in (dt.date(2013, 1, 12) + dt.timedelta(i) for i in range((end - dt.date(2013, 1, 12)).days + 1))
        if d.weekday() in (2, 5)]
with ThreadPoolExecutor(3) as ex:
    list(ex.map(fetch, days))
rows = [parse(d) for d in days if (cache / f"{d}.html").exists()]
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print("requested", len(days), "parsed", len(rows))
