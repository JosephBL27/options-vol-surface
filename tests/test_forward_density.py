import numpy as np

from volsurface import black76
from volsurface.forward import parity_forward
from volsurface.rates import tbill_to_continuous


def test_parity_forward_recovers_the_forward_under_noise():
    rng = np.random.default_rng(3)
    F, T, r = 412.5, 0.12, 0.042
    DF = np.exp(-r * T)
    K = np.arange(360, 466, 5.0)
    c = black76.price(F, K, T, 0.4, DF, True)
    p = black76.price(F, K, T, 0.4, DF, False)
    half = 0.05 + 0.01 * np.abs(K - F) / 10
    cb, ca = c - half + rng.normal(0, 0.01, K.size), c + half
    pb, pa = p - half, p + half + rng.normal(0, 0.01, K.size)
    cb[5] = c[5] + 2.0   # one crossed, stale call quote
    ca[5] = c[5] + 2.2
    out = parity_forward(K, cb, ca, pb, pa, T, r)
    assert abs(out["F"] - F) < 0.05


def test_tbill_conversion():
    # a 4% discount yield is a little above 4% continuously compounded
    r = tbill_to_continuous(4.0)
    assert 0.0405 < r < 0.0410
