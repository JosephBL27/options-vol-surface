"""Risk-neutral distributions read off a fitted smile.

Breeden and Litzenberger (1978): the second strike derivative of the
undiscounted call price is the risk-neutral density of the terminal price,
and minus the first derivative is the risk-neutral probability of finishing
above the strike. The derivatives are taken analytically through the SVI
smile, so the density is smooth and its butterfly-arbitrage check is the
same g(k) >= 0 the fitter enforces.

These are priced odds: what the options pay for, not a forecast.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from .svi import svi_derivs


def _d(k, w):
    s = np.sqrt(w)
    d1 = -k / s + 0.5 * s
    return d1, d1 - s


def prob_above(F, K, params):
    """Risk-neutral P(S_T > K), including the skew correction.

    Minus the strike derivative of the undiscounted call, with the smile
    moving as K moves: N(d2) - n(d2) * w'(k) / (2 sqrt(w)). Dropping the
    second term (flat-vol odds) overstates the chance of a large rally on a
    normal equity skew.
    """
    K = np.asarray(K, float)
    k = np.log(K / F)
    w, w1, _ = svi_derivs(params, k)
    _, d2 = _d(k, w)
    n_d2 = np.exp(-0.5 * d2 * d2) / np.sqrt(2 * np.pi)
    return ndtr(d2) - n_d2 * w1 / (2 * np.sqrt(w))


def density(F, K, params):
    """Risk-neutral density of S_T at strikes K (per unit of price).

    Uses the closed form q(K) = n(d2) * g(k) / (K * sqrt(w)), where g is the
    Gatheral-Jacquier butterfly factor; it is non-negative exactly when the
    smile is free of butterfly arbitrage.
    """
    K = np.asarray(K, float)
    k = np.log(K / F)
    w, w1, w2 = svi_derivs(params, k)
    _, d2 = _d(k, w)
    n_d2 = np.exp(-0.5 * d2 * d2) / np.sqrt(2 * np.pi)
    g = (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2
    return n_d2 * g / (K * np.sqrt(w))
