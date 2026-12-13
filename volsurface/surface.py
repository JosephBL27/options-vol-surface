"""A whole surface from one end-of-day chain.

Per expiry: parity forward, Black-76 IVs on bid, mid and ask, quote filters,
then an SVI fit on the out-of-the-money side weighted by the inverse IV
spread, so tight quotes count more than wide ones. Across expiries: the
calendar check. The ``Surface`` object answers vol, delta-strike and skew
questions from the fitted smiles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import black76
from .data import year_fraction
from .forward import parity_forward
from .svi import calendar_check, fit_svi, svi_w

FILTERS = dict(min_bid=0.05, max_rel_spread=0.6, max_iv_spread=0.15, min_otm_delta=0.02, min_days=2)


@dataclass
class Surface:
    symbol: str
    asof: str
    r: float
    forwards: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    quotes: pd.DataFrame | None = None
    calendar: list = field(default_factory=list)

    @property
    def expiries(self):
        return sorted(self.fits)

    def vol(self, expiry, K=None, k=None):
        f = self.fits[expiry]
        if k is None:
            k = np.log(np.asarray(K, float) / self.forwards[expiry]["F"])
        return np.sqrt(np.maximum(svi_w(f["params"], k), 0.0) / f["T"])

    def atm_vol(self, expiry):
        return float(self.vol(expiry, k=0.0))

    def strike_for_delta(self, expiry, delta, call=True):
        """Strike whose undiscounted forward delta equals ``delta`` on this smile."""
        F, T = self.forwards[expiry]["F"], self.fits[expiry]["T"]

        def f(k):
            s = math.sqrt(max(float(svi_w(self.fits[expiry]["params"], k)), 1e-12))
            d1 = -k / s + 0.5 * s
            nd = 0.5 * math.erfc(-(d1 if call else -d1) / math.sqrt(2))
            return nd - delta
        lo, hi = (-0.01, 3.0) if call else (-3.0, 0.01)
        try:
            return F * math.exp(brentq(f, lo, hi))
        except ValueError:
            return float("nan")

    def skew(self, expiry):
        """ATM vol, 25-delta risk reversal and butterfly, all in decimal vol."""
        atm = self.atm_vol(expiry)
        vc = float(self.vol(expiry, K=self.strike_for_delta(expiry, 0.25, True)))
        vp = float(self.vol(expiry, K=self.strike_for_delta(expiry, 0.25, False)))
        return dict(atm=atm, rr25=vc - vp, bf25=0.5 * (vc + vp) - atm, vol_25c=vc, vol_25p=vp)

    def summary(self) -> pd.DataFrame:
        rows = []
        for e in self.expiries:
            f, fw = self.fits[e], self.forwards[e]
            rows.append(dict(expiry=e, days=round(f["T"] * 365), F=fw["F"], n=f["n"], **self.skew(e),
                             rmse_volpts=f["rmse_volpts"], within_spread=f.get("within_spread"),
                             butterfly_ok=f["butterfly_ok"]))
        return pd.DataFrame(rows)


def build_surface(chain: pd.DataFrame, r: float, filters: dict | None = None) -> Surface:
    fl = {**FILTERS, **(filters or {})}
    asof = str(chain["date"].iloc[0])
    sym = str(chain["act_symbol"].iloc[0])
    surf = Surface(symbol=sym, asof=asof, r=r)
    parts = []
    for expiry, g in chain.groupby("expiration"):
        T = year_fraction(asof, expiry)
        if T * 365 < fl["min_days"]:
            continue
        calls = g[g.is_call].set_index("strike")
        puts = g[~g.is_call].set_index("strike")
        Ks = calls.index.intersection(puts.index)
        if len(Ks) < 4:
            continue
        fw = parity_forward(Ks.values, calls.loc[Ks, "bid"], calls.loc[Ks, "ask"],
                            puts.loc[Ks, "bid"], puts.loc[Ks, "ask"], T, r)
        if fw is None:
            continue
        surf.forwards[expiry] = fw
        q = g.copy()
        q["T"], q["F"], q["DF"] = T, fw["F"], fw["DF"]
        q["mid"] = 0.5 * (q.bid + q.ask)
        for col, px in (("iv_bid", q.bid), ("iv_mid", q.mid), ("iv_ask", q.ask)):
            q[col] = black76.implied_vol(px.values, fw["F"], q.strike.values, T, fw["DF"], q.is_call.values)
        q["k"] = np.log(q.strike / fw["F"])
        q["otm"] = np.where(q.is_call, q.strike >= fw["F"], q.strike < fw["F"])
        fd = black76.greeks(fw["F"], q.strike.values, T, q.iv_mid.fillna(0.3).values, fw["DF"], q.is_call.values)["fwd_delta"]
        q["otm_delta"] = np.minimum(np.abs(fd), 1 - np.abs(fd))
        q["clean"] = ((q.bid >= fl["min_bid"]) & (q.ask > q.bid) & ((q.ask - q.bid) / q.mid <= fl["max_rel_spread"])
                      & q.iv_mid.notna() & ((q.iv_ask - q.iv_bid) <= fl["max_iv_spread"]))
        q["use_fit"] = q.clean & q.otm & (q.otm_delta >= fl["min_otm_delta"])
        s = q[q.use_fit]
        if len(s) >= 6:
            spread = (s.iv_ask - s.iv_bid).clip(lower=0.005)
            fit = fit_svi(s.k.values, s.iv_mid.values ** 2 * T, T, weights=1.0 / spread.values,
                          iv_bid=s.iv_bid.values, iv_ask=s.iv_ask.values)
            surf.fits[expiry] = fit
            q["iv_svi"] = np.sqrt(np.maximum(svi_w(fit["params"], q.k.values), 0.0) / T)
        parts.append(q)
    surf.quotes = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    surf.calendar = calendar_check(surf.fits)
    return surf
