"""Loading end-of-day option chains.

The sample files in ``data/sample`` come from DoltHub's ``post-no-preference/options``
database (CC BY-SA 4.0). One row per contract: date, act_symbol, expiration,
strike, call_put, bid, ask, plus the vendor's own vol and greeks, kept only
for comparison.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NUMERIC = ["strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]


def load_chain(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"date": str, "expiration": str})
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["is_call"] = df["call_put"].str.lower().str.startswith("c")
    return df.sort_values(["expiration", "strike", "is_call"]).reset_index(drop=True)


def year_fraction(asof: str, expiry: str) -> float:
    """Calendar-day clock, close to close. Both dates are treated as 16:00 New York."""
    return (pd.Timestamp(expiry) - pd.Timestamp(asof)).days / 365.0
