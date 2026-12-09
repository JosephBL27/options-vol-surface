"""Black-76 prices, implied volatility and greeks on the forward.

Everything here works on the forward F and the discount factor DF, never on
spot with an assumed dividend yield. The forward comes from put-call parity
(see ``forward.py``), so dividends, borrow and funding all sit inside F.

Units: prices and greeks are per share. ``vega`` is per one vol point
(0.01 in decimal vol), ``theta`` is per calendar day with the forward held
fixed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

CAL_DAYS = 365.0


def _npdf(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def black_undiscounted(F, K, s, is_call):
    """Undiscounted Black price for total standard deviation s = sigma * sqrt(T)."""
    F, K, s = (np.asarray(a, float) for a in (F, K, s))
    is_call = np.asarray(is_call, bool)
    with np.errstate(all="ignore"):
        ss = np.where(s > 0, s, 1.0)
        d1 = np.log(F / K) / ss + 0.5 * ss
        d2 = d1 - ss
        call = F * ndtr(d1) - K * ndtr(d2)
        put = K * ndtr(-d2) - F * ndtr(-d1)
    out = np.where(is_call, call, put)
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    return np.where(s > 0, out, intrinsic)


def price(F, K, T, sigma, DF, is_call):
    """Discounted Black-76 price. T and sigma must be on the same clock."""
    s = np.asarray(sigma, float) * np.sqrt(np.maximum(np.asarray(T, float), 0.0))
    return np.asarray(DF, float) * black_undiscounted(F, K, s, is_call)


def implied_total_std(px, F, K, DF, is_call, tol=1e-12, maxit=200):
    """Total std s = sigma * sqrt(T) that reproduces a European Black-76 price.

    Vectorised Newton with a bisection fallback. It solves on the out-of-the-money
    equivalent price (via parity), which keeps the root well conditioned on both
    wings. Newton starts at the inflection point s = sqrt(2|ln F/K|), where the
    price is convex on one side of the root and concave on the other, so the
    iteration cannot overshoot out of the bracket. Returns NaN where the price is
    outside (intrinsic, upper bound).
    """
    px, F, K, DF = (np.asarray(a, float) for a in np.broadcast_arrays(px, F, K, DF))
    is_call = np.broadcast_to(np.asarray(is_call, bool), px.shape)
    p = px / DF
    omega = np.where(is_call, 1.0, -1.0)
    use_call = K >= F
    p_otm = np.where(is_call == use_call, p, p - omega * (F - K))
    upper = np.where(use_call, F, K)
    ok = np.isfinite(p_otm) & (p_otm > 0) & (p_otm < upper * (1 - 1e-14)) & (F > 0) & (K > 0)
    lo = np.full(p.shape, 1e-10)
    hi = np.full(p.shape, 30.0)
    x = np.log(F / K)
    s_atm = np.clip(math.sqrt(2 * math.pi) * p_otm / np.sqrt(F * K), 1e-4, 3.0)
    s = np.maximum(np.sqrt(2 * np.abs(x)), s_atm)
    s = np.where(ok, s, 1.0)
    done = ~ok
    for _ in range(maxit):
        f = black_undiscounted(F, K, s, use_call) - p_otm
        d1 = x / s + 0.5 * s
        vega = F * _npdf(d1)
        hi = np.where(f > 0, s, hi)
        lo = np.where(f <= 0, s, lo)
        done = done | (np.abs(f) <= tol * np.maximum(p_otm, 1e-300))
        with np.errstate(all="ignore"):
            s_new = s - f / vega
        bad = ~np.isfinite(s_new) | (s_new <= lo) | (s_new >= hi)
        s_new = np.where(bad, np.sqrt(lo * hi), s_new)
        s = np.where(done, s, s_new)
        if done.all() or np.all(done | (hi / lo < 1 + 1e-15)):
            break
    s = np.where(ok, s, np.nan)
    return np.where(s > 29.0, np.nan, s)


def implied_vol(px, F, K, T, DF, is_call):
    """Black-76 implied vol, annualised on the clock of T."""
    s = implied_total_std(px, F, K, DF, is_call)
    with np.errstate(all="ignore"):
        return s / np.sqrt(np.asarray(T, float))


def greeks(F, K, T, sigma, DF, is_call, S=None):
    """Per-share greeks.

    With ``S`` given, delta and gamma are with respect to spot, holding the
    carry F/S fixed (what a stock hedge needs). Without it they are with
    respect to the forward.
    """
    F, K, T, sigma, DF = (np.asarray(a, float) for a in np.broadcast_arrays(F, K, T, sigma, DF))
    is_call = np.broadcast_to(np.asarray(is_call, bool), F.shape)
    S = F if S is None else np.broadcast_to(np.asarray(S, float), F.shape)
    omega = np.where(is_call, 1.0, -1.0)
    s = sigma * np.sqrt(np.maximum(T, 0.0))
    alive = (T > 0) & (s > 0)
    ss = np.where(alive, s, 1.0)
    with np.errstate(all="ignore"):
        d1 = np.log(F / K) / ss + 0.5 * ss
        nd = _npdf(d1)
        carry = F / S                      # dF/dS with carry held fixed
        pv = DF * black_undiscounted(F, K, np.where(alive, s, 0.0), is_call)
        delta = np.where(alive, DF * carry * omega * ndtr(omega * d1),
                         np.where(omega * (F - K) > 0, DF * carry * omega, 0.0))
        gamma = np.where(alive, DF * carry ** 2 * nd / (F * ss), 0.0)
        vega = np.where(alive, DF * F * nd * np.sqrt(np.maximum(T, 0.0)) / 100.0, 0.0)
        # one calendar day of decay with the forward held fixed: V = DF * B(F, K, sigma * sqrt(T)),
        # so dV/dT = DF * F * n(d1) * sigma / (2 sqrt T) - r * V
        r = np.where(T > 0, -np.log(DF) / np.where(T > 0, T, 1.0), 0.0)
        dvdT = np.where(alive, DF * F * nd * sigma / (2 * np.sqrt(np.where(T > 0, T, 1.0))) - r * pv, 0.0)
        theta = -dvdT / CAL_DAYS
    return dict(price=pv, delta=delta, gamma=gamma, vega=vega, theta=theta,
                fwd_delta=np.where(alive, omega * ndtr(omega * d1), np.nan))
