"""Summarise one end-of-day chain from the command line.

    python -m volsurface data/sample/MU_2026-11-20.csv --rates data/tbill_13wk.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import build_surface
from .data import load_chain
from .rates import load_tbill_csv, rate_on


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m volsurface", description="Fit a surface to one option chain.")
    ap.add_argument("chain", help="CSV with date, act_symbol, expiration, strike, call_put, bid, ask")
    ap.add_argument("--rates", required=True, help="CSV of 13-week T-bill discount yields (date, discount_pct)")
    a = ap.parse_args(argv)
    chain = load_chain(a.chain)
    date = str(chain["date"].iloc[0])
    surf = build_surface(chain, rate_on(date, load_tbill_csv(a.rates)))
    out = surf.summary()
    for c in ("atm", "rr25", "bf25", "vol_25c", "vol_25p"):
        out[c] = 100 * out[c]
    with pd.option_context("display.width", 160, "display.float_format", "{:.2f}".format):
        print(f"{surf.symbol} on {date}, r = {100 * surf.r:.3f}% (vols in points)")
        print(out.drop(columns=["within_spread"]).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
