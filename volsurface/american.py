"""Early-exercise premium for American puts.

Listed single-stock options are American; the Black-76 inversion assumes
European exercise. The bias is confined to in-the-money puts, and its size is
measured here as the American-minus-European value on the same
Cox-Ross-Rubinstein tree. Pricing both on one tree cancels most of the tree's
own discretisation error (a control variate), so the difference converges much
faster than either price does.
"""
from __future__ import annotations

import numpy as np


def early_exercise_premium_put(S, K, T, sigma, r, carry, n=250):
    """American minus European put value per share. Continuous carry, no discrete dividends."""
    S, K, T, sigma, carry = (np.asarray(a, float).ravel() for a in np.broadcast_arrays(S, K, T, sigma, carry))
    out = np.zeros(len(S))
    ok = (T > 0) & (sigma > 0) & np.isfinite(sigma)
    if not ok.any():
        return out
    S, K, T, sg, b = S[ok], K[ok], T[ok], sigma[ok], carry[ok]
    dt = T / n
    a = sg * np.sqrt(dt)
    u = np.exp(a)
    d = 1 / u
    p = np.clip((np.exp(b * dt) - d) / (u - d), 1e-9, 1 - 1e-9)
    disc = np.exp(-r * dt)
    j = np.arange(n + 1)
    ST = S[:, None] * np.exp(a[:, None] * (2 * j[None, :] - n))
    Ve = np.maximum(K[:, None] - ST, 0.0)
    Va = Ve.copy()
    for i in range(n - 1, -1, -1):
        Ve = disc[:, None] * (p[:, None] * Ve[:, 1:i + 2] + (1 - p[:, None]) * Ve[:, :i + 1])
        Va = disc[:, None] * (p[:, None] * Va[:, 1:i + 2] + (1 - p[:, None]) * Va[:, :i + 1])
        exercise = K[:, None] - S[:, None] * np.exp(a[:, None] * (2 * np.arange(i + 1)[None, :] - i))
        Va = np.maximum(Va, exercise)
    out[ok] = np.maximum(Va[:, 0] - Ve[:, 0], 0.0)
    return out
