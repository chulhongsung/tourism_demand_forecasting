"""Collect daily passenger-arrival flight counts at Hong Kong International Airport.

Source: the Airport Authority's open-data flight information API (listed on data.gov.hk as
"Flight Information", dataset aahk-team1-flight-info). It only serves dates from 91 days before
to 14 days after today, so history has to be collected going forward; the data.gov.hk historical
archive keeps no versions of it (checked on 2026-12-02). Future dates are the published schedule.

Run from the repository root (needs network access to www.hongkongairport.com):
    python -m scripts.fetch_hkia_flights [--days-back 90] [--days-ahead 14]
Raw JSON goes to data/external/hkia_raw/ (one file per date, existing files are kept, so re-runs
only fetch new dates; the last 3 days and the future are always refreshed), and the daily summary
to data/external/hkia_arrivals_daily.csv.
"""
import argparse
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

import pandas as pd

URL = "https://www.hongkongairport.com/flightinfo-rest/rest/flights/past?date={}&lang=en&cargo=false&arrival=true"
RAW = Path("data/external/hkia_raw")
OUT = Path("data/external/hkia_arrivals_daily.csv")
# Mainland China airports seen among HKG passenger arrivals (IATA codes)
MAINLAND = {"PEK", "PKX", "PVG", "SHA", "CAN", "SZX", "CTU", "TFU", "CKG", "HGH", "XMN", "KMG", "WUH", "NKG",
            "TAO", "TSN", "XIY", "CSX", "FOC", "SYX", "HAK", "NNG", "KWE", "CGO", "DLC", "SHE", "HRB", "TNA",
            "NGB", "WNZ", "HFE", "KWL", "ZUH", "SWA", "JJN", "LHW", "URC", "TYN", "SJW", "CGQ", "YNT", "NTG",
            "ZHA", "HET", "INC", "XNN"}


def fetch(day: dt.date, refresh: bool) -> None:
    path = RAW / f"arr_{day}.json"
    if path.exists() and not refresh:
        return
    # curl rather than urllib: the server refuses Python's default client (HTTP 403)
    res = subprocess.run(["curl", "-s", "-m", "30", "-o", str(path), "-w", "%{http_code}", URL.format(day)],
                         capture_output=True, text=True)
    if res.stdout != "200":
        path.unlink(missing_ok=True)
        print(f"{day}: HTTP {res.stdout}")
    time.sleep(1)


def summarise() -> pd.DataFrame:
    rows = []
    for path in sorted(RAW.glob("arr_*.json")):
        day = path.stem[4:]
        for block in json.loads(path.read_text()):
            if block["date"] != day:
                continue
            for f in block["list"]:  # one entry per physical flight (code-shares are listed inside it)
                status = f.get("status") or ""
                origin = (f.get("origin") or [""])[0]
                rows.append({"date": day, "cancelled": "cancel" in status.lower(),
                             "from_mainland": origin in MAINLAND})
    f = pd.DataFrame(rows)
    daily = f.groupby("date").agg(flights=("cancelled", "size"), cancelled=("cancelled", "sum"))
    daily["operated"] = daily["flights"] - daily["cancelled"]
    daily["operated_from_mainland"] = f[~f["cancelled"]].groupby("date")["from_mainland"].sum()
    return daily


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days-back", type=int, default=90)
    ap.add_argument("--days-ahead", type=int, default=14)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    for k in range(-args.days_back, args.days_ahead + 1):
        fetch(today + dt.timedelta(days=k), refresh=k >= -3)
    daily = summarise()
    daily.to_csv(OUT)
    print(f"wrote {OUT}: {len(daily)} days, {daily.index.min()} .. {daily.index.max()}")


if __name__ == "__main__":
    main()
