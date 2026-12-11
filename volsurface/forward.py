"""Forwards from put-call parity.

For European options on one expiry, C - P = DF * (F - K). With DF fixed from
the T-bill rate, each strike pair gives one noisy reading of F. The fit uses a
soft-L1 loss with residuals scaled by the average half-spread, so a single
stale or crossed pair cannot drag the forward, and it keeps only strikes near
the money where both quotes are tight.

The free regression y = A - D * K (both A and D unknown) is returned as a
diagnostic. Its standard error on the implied rate is usually several
percentage points at listed tenors, which is why DF is taken from outside.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares


def parity_forward(K, call_bid, call_ask, put_bid, put_ask, T, r, spot_guess=None,
                   k_window=0.10, max_rel_spread=0.5):
    """Fit the forward for one expiry. Inputs are arrays aligned by strike.

    Returns a dict with F, the implied carry ln(F/S)/T when ``spot_guess`` is
    given, the strikes used, the residual RMS in half-spreads, and the free
    regression's implied rate with its standard error.
    """
    K = np.asarray(K, float)
    cb, ca, pb, pa = (np.asarray(x, float) for x in (call_bid, call_ask, put_bid, put_ask))
    cm, pm = 0.5 * (cb + ca), 0.5 * (pb + pa)
    with np.errstate(all="ignore"):
        rel_c = (ca - cb) / cm
        rel_p = (pa - pb) / pm
    good = (cb > 0) & (pb > 0) & (ca > cb) & (pa > pb) & (rel_c <= max_rel_spread) & (rel_p <= max_rel_spread)
    if good.sum() < 3:
        return None
    DF = math.exp(-r * T)
    y_all = cm - pm
    # rough forward from the pair closest to zero time value, then keep the near-the-money window
    F0 = float(np.median((K + y_all / DF)[good]))
    if spot_guess is None:
        spot_guess = F0
    sel = good & (np.abs(np.log(K / F0)) <= k_window)
    if sel.sum() < 4:
        sel = good & (np.abs(np.log(K / F0)) <= max(k_window, 0.2))
    if sel.sum() < 3:
        return None
    Ks, y = K[sel], y_all[sel]
    h = 0.5 * ((ca - cb)[sel] + (pa - pb)[sel])

    def res(x):
        return (y - DF * (x[0] - Ks)) / h

    sol = least_squares(res, [F0], loss="soft_l1", f_scale=1.0)
    F = float(sol.x[0])

    A = np.vstack([np.ones_like(Ks), -Ks]).T / h[:, None]
    coef, *_ = np.linalg.lstsq(A, y / h, rcond=None)
    resid_free = y / h - A @ coef
    s2 = float(np.sum(resid_free ** 2) / max(len(Ks) - 2, 1))
    try:
        se_D = math.sqrt((np.linalg.inv(A.T @ A) * s2)[1, 1])
    except np.linalg.LinAlgError:
        se_D = float("nan")
    D_free = float(coef[1])
    r_free = -math.log(D_free) / T if D_free > 0 else float("nan")
    se_r = se_D / (D_free * T) if D_free > 0 else float("nan")
    return dict(F=F, DF=DF, T=T, r=r, carry=math.log(F / spot_guess) / T, n_strikes=int(sel.sum()),
                resid_rms_halfspreads=float(np.sqrt(np.mean(res(np.array([F])) ** 2))),
                r_free=r_free, r_free_se=se_r)
