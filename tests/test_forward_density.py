import numpy as np
from scipy.integrate import trapezoid

from volsurface import black76
from volsurface.american import early_exercise_premium_put
from volsurface.density import density, prob_above
from volsurface.forward import parity_forward
from volsurface.rates import tbill_to_continuous
from volsurface.svi import svi_w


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


def test_density_integrates_to_one_and_prices_the_forward():
    params = np.array([0.012, 0.09, -0.6, 0.02, 0.15])
    F, T = 100.0, 0.25
    K = np.linspace(20, 260, 20001)
    q = density(F, K, params)
    assert abs(trapezoid(q, K) - 1) < 2e-3
    assert abs(trapezoid(K * q, K) - F) < 0.2
    # P(S_T > K) is the upper tail of the same density
    for k0 in (85.0, 100.0, 115.0):
        tail = trapezoid(q[K >= k0], K[K >= k0])
        assert abs(prob_above(F, k0, params) - tail) < 2e-3


def test_skew_lowers_upside_odds_versus_flat_vol():
    params = np.array([0.012, 0.09, -0.6, 0.0, 0.15])
    F, K = 100.0, 120.0
    w0 = svi_w(params, np.log(K / F))
    d2_flat = -np.log(K / F) / np.sqrt(w0) - 0.5 * np.sqrt(w0)
    from scipy.special import ndtr
    assert prob_above(F, K, params) < ndtr(d2_flat)


def test_early_exercise_premium_is_zero_without_rates_and_positive_deep_itm():
    assert early_exercise_premium_put(100, 100, 0.5, 0.3, 0.0, 0.0)[0] < 1e-10
    prem = early_exercise_premium_put(100, 140, 0.5, 0.3, 0.05, 0.05)[0]
    assert prem > 0.1
