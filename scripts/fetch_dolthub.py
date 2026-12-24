"""Pull end-of-day option chains from DoltHub's public SQL API into data/sample.

    python scripts/fetch_dolthub.py MU 2026-11-20 [2026-11-21 ...]

One request per symbol and date, four seconds apart. The data is CC BY-SA 4.0;
keep the attribution in data/README.md if you redistribute it.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
COLS = ["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask",
        "vol", "delta", "gamma", "theta", "vega", "rho"]
OUT = Path(__file__).resolve().parents[1] / "data" / "sample"


def fetch(symbol: str, date: str) -> list[dict]:
    if not re.fullmatch(r"[A-Z][A-Z.]{0,5}", symbol) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ValueError(f"bad symbol or date: {symbol!r} {date!r}")
    sql = (f"SELECT {', '.join('`' + c + '`' for c in COLS)} FROM option_chain "
           f"WHERE act_symbol = '{symbol}' AND date = '{date}' ORDER BY expiration, strike, call_put")
    req = urllib.request.Request(f"{API}?q={urllib.parse.quote(sql)}", headers={"User-Agent": "options-vol-surface"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.load(r)
    if body.get("query_execution_status") != "Success":
        raise RuntimeError(body.get("query_execution_message"))
    return body["rows"]


def main(symbol: str, dates: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(dates):
        if i:
            time.sleep(4)
        rows = fetch(symbol.upper(), d)
        path = OUT / f"{symbol.upper()}_{d}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, COLS)
            w.writeheader()
            w.writerows({c: r.get(c) for c in COLS} for r in rows)
        print(f"{path.name}: {len(rows)} rows")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
