"""Raw SVI smiles with butterfly and calendar arbitrage checks.

Total implied variance at log-forward-moneyness k = ln(K/F):

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

The fit minimises IV-space residuals (weighted by the quoted spread) plus three
penalties: Gatheral and Jacquier's butterfly density factor g(k) >= 0 on a grid
wider than the data, a non-negative variance floor, and Roger Lee's moment
bound b * (1 + |rho|) <= 2 on the wing slopes. Starts come from the
quasi-explicit reduction of Zeliade (2009): for fixed (m, sigma) the other
three parameters solve a linear least-squares problem, so a coarse (m, sigma)
grid gives good starting points for the full nonlinear fit.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

BUTTERFLY_TOL = 1e-4


def svi_w(params, k):
    a, b, rho, m, sig = params
    k = np.asarray(k, float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig * sig))


def svi_derivs(params, k):
    """w, dw/dk and d2w/dk2."""
    a, b, rho, m, sig = params
    k = np.asarray(k, float)
    root = np.sqrt((k - m) ** 2 + sig * sig)
    w = a + b * (rho * (k - m) + root)
    w1 = b * (rho + (k - m) / root)
    w2 = b * sig * sig / root ** 3
    return w, w1, w2


def svi_g(params, k):
    """Butterfly density factor g(k). g >= 0 everywhere means no butterfly arbitrage."""
    w, w1, w2 = svi_derivs(params, k)
    with np.errstate(all="ignore"):
        return (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2


def _quasi_explicit(m, sig, k, w, ww):
    """For fixed (m, sigma) solve for (a, b, rho) by weighted linear least squares."""
    y = (k - m) / sig
    A = np.vstack([np.ones_like(y), y, np.sqrt(y * y + 1)]).T
    sw = np.sqrt(ww)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], w * sw, rcond=None)
    a, d, c = coef
    c = max(c, 1e-10)
    d = float(np.clip(d, -0.999 * c, 0.999 * c))
    return np.array([a, c / sig, d / c, m, sig])


def _residuals(k, iv, wts, kg, T, penalty):
    def resid(p):
        wf = svi_w(p, k)
        r_data = np.sqrt(wts) * (np.sqrt(np.maximum(wf, 1e-14) / T) - iv)
        g = svi_g(p, kg)
        g = np.where(np.isfinite(g), g, -1.0)
        a, b, rho, m, sig = p
        w_min = a + b * sig * math.sqrt(max(1 - rho * rho, 0.0))
        pen = penalty * np.concatenate([
            np.maximum(0.0, -g) / math.sqrt(len(kg)),
            [max(0.0, -w_min) * 50.0, max(0.0, b * (1 + abs(rho)) - 2.0)],
        ])
        return np.concatenate([r_data, pen])
    return resid


def fit_svi(k, w_target, T, weights=None, iv_bid=None, iv_ask=None, penalty=50.0, pad=0.5, n_starts=6):
    """Fit raw SVI (a, b, rho, m, sigma) to total variances at log-moneyness k.

    Returns the parameters and diagnostics in vol points (100 x decimal vol):
    RMSE, max error, the share of quotes the fit lands inside the bid-ask IV
    spread, the smallest g(k) over the data, over the data padded by ``pad``
    and over k in [-1.5, 1.5], and the Lee slope.
    """
    k = np.asarray(k, float)
    w_target = np.asarray(w_target, float)
    iv = np.sqrt(w_target / T)
    n = len(k)
    if n < 5:
        raise ValueError(f"need at least 5 quotes for a 5-parameter fit, got {n}")
    wts = np.ones(n) if weights is None else np.asarray(weights, float)
    wts = wts / np.mean(wts)
    kg = np.unique(np.r_[np.linspace(k.min() - pad, k.max() + pad, 121), np.linspace(-1.5, 1.5, 31)])
    ww = wts / (2 * iv * T) ** 2          # IV residual weights mapped into w space
    resid = _residuals(k, iv, wts, kg, T, penalty)

    cands = []
    for m in np.unique(np.r_[np.linspace(k.min(), k.max(), 17), 0.0]):
        for sg in np.geomspace(0.003, 1.5, 16):
            p = _quasi_explicit(m, sg, k, w_target, ww)
            c = float(np.sum(resid(p) ** 2))
            if np.isfinite(c):
                cands.append((c, p))
    cands.sort(key=lambda x: x[0])
    lb = np.array([-1.0, 0.0, -0.999, k.min() - 1.0, 1e-4])
    ub = np.array([2.0, 5.0, 0.999, k.max() + 1.0, 3.0])
    best = None
    for c0, p0 in cands[:n_starts]:
        p0 = np.clip(p0, lb + 1e-9, ub - 1e-9)
        try:
            sol = least_squares(resid, p0, bounds=(lb, ub), method="trf", max_nfev=4000, x_scale="jac")
            c, p = float(np.sum(sol.fun ** 2)), sol.x
        except (ValueError, np.linalg.LinAlgError):
            c, p = c0, p0
        if best is None or c < best[0]:
            best = (c, p)
    p = best[1]

    fit_iv = np.sqrt(np.maximum(svi_w(p, k), 1e-14) / T)
    err = fit_iv - iv
    out = dict(params=p, a=p[0], b=p[1], rho=p[2], m=p[3], sigma=p[4], n=n, T=T,
               rmse_volpts=float(100 * np.sqrt(np.mean(err ** 2))),
               maxabs_volpts=float(100 * np.max(np.abs(err))),
               k_min=float(k.min()), k_max=float(k.max()))
    if iv_bid is not None and iv_ask is not None:
        ib, ia = np.asarray(iv_bid, float), np.asarray(iv_ask, float)
        ok = np.isfinite(ib) & np.isfinite(ia)
        out["within_spread"] = float(np.mean((fit_iv[ok] >= ib[ok] - 1e-9) & (fit_iv[ok] <= ia[ok] + 1e-9))) if ok.any() else np.nan
    out["g_min_data"] = float(np.nanmin(svi_g(p, np.linspace(k.min(), k.max(), 201))))
    out["g_min_padded"] = float(np.nanmin(svi_g(p, np.linspace(k.min() - pad, k.max() + pad, 401))))
    out["g_min_wide"] = float(np.nanmin(svi_g(p, np.linspace(-1.5, 1.5, 601))))
    out["lee_slope"] = float(p[1] * (1 + abs(p[2])))
    # the claim is no butterfly arbitrage over the quoted strikes plus `pad` on each side. The
    # penalty is soft, so leftovers sit around 1e-5; BUTTERFLY_TOL is the line. g_min_wide is a
    # far-wing diagnostic only (|k| <= 1.5 is K/F from 0.22 to 4.5).
    out["butterfly_ok"] = bool(out["g_min_padded"] >= -BUTTERFLY_TOL)
    return out


def calendar_check(fits: dict) -> list[dict]:
    """Total variance must not fall with maturity at fixed k.

    ``fits`` maps expiry -> fit_svi output. One row per consecutive pair with
    the smallest w2 - w1 over the overlapping quoted range and whether it holds.
    """
    rows = []
    es = sorted(fits)
    for e1, e2 in zip(es[:-1], es[1:]):
        lo = max(fits[e1]["k_min"], fits[e2]["k_min"])
        hi = min(fits[e1]["k_max"], fits[e2]["k_max"])
        kg = np.linspace(lo, hi, 301) if hi > lo else np.array([0.0])
        dw = svi_w(fits[e2]["params"], kg) - svi_w(fits[e1]["params"], kg)
        rows.append(dict(exp1=e1, exp2=e2, min_dw=float(dw.min()), k_at_min=float(kg[np.argmin(dw)]),
                         calendar_ok=bool(dw.min() >= 0)))
    return rows
