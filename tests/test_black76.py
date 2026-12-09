import numpy as np
import pytest

from volsurface import black76


def test_put_call_parity_holds_exactly():
    F, T, DF, sig = 100.0, 0.5, 0.98, 0.35
    K = np.linspace(50, 160, 23)
    c = black76.price(F, K, T, sig, DF, True)
    p = black76.price(F, K, T, sig, DF, False)
    assert np.allclose(c - p, DF * (F - K), atol=1e-12)


@pytest.mark.parametrize("sigma", [0.05, 0.3, 1.2, 3.0])
def test_implied_vol_round_trip_out_of_the_money(sigma):
    F, T, DF = 250.0, 0.1, 0.995
    K = F * np.exp(np.linspace(-1.0, 0.8, 41))
    for is_call in (True, False):
        otm = K >= F if is_call else K < F
        px = black76.price(F, K, T, sigma, DF, is_call)
        meaningful = otm & (px > 1e-10 * F)   # below that the price itself is noise
        iv = black76.implied_vol(px[meaningful], F, K[meaningful], T, DF, is_call)
        assert np.isfinite(iv).all()
        assert np.allclose(iv, sigma, rtol=1e-9)


def test_in_the_money_inversion_loses_only_what_parity_cancels():
    # deep ITM prices are mostly intrinsic value; the time value left after parity carries
    # fewer significant digits, and the IV error grows with it. That is why fits use OTM quotes.
    F, T, DF, sigma = 250.0, 0.1, 0.995, 0.3
    K = np.array([200.0, 225.0, 240.0])
    iv = black76.implied_vol(black76.price(F, K, T, sigma, DF, True), F, K, T, DF, True)
    assert np.allclose(iv, sigma, rtol=1e-6)


def test_prices_outside_bounds_give_nan():
    F, K, T, DF = 100.0, 90.0, 0.25, 0.99
    below_intrinsic = DF * (F - K) * 0.99
    above_forward = DF * F * 1.01
    iv = black76.implied_vol(np.array([below_intrinsic, above_forward]), F, K, T, DF, True)
    assert np.isnan(iv).all()


def test_greeks_match_finite_differences():
    S, carry, T, sig, r = 120.0, 0.01, 0.3, 0.45, 0.04
    K = np.array([90.0, 110.0, 120.0, 135.0, 160.0])
    DF = np.exp(-r * T)
    for is_call in (True, False):
        def pv(spot, tau=T, vol=sig):
            return black76.price(spot * np.exp(carry * tau), K, tau, vol, np.exp(-r * tau), is_call)
        g = black76.greeks(S * np.exp(carry * T), K, T, sig, DF, is_call, S=S)
        h = 1e-3 * S
        assert np.allclose(g["delta"], (pv(S + h) - pv(S - h)) / (2 * h), rtol=1e-5, atol=1e-8)
        assert np.allclose(g["gamma"], (pv(S + h) - 2 * pv(S) + pv(S - h)) / h ** 2, rtol=1e-4, atol=1e-7)
        assert np.allclose(g["vega"], (pv(S, vol=sig + 1e-4) - pv(S, vol=sig - 1e-4)) / 2e-4 / 100, rtol=1e-6)
        # theta holds the forward fixed: bump time with F frozen
        F = S * np.exp(carry * T)
        dt = 1e-4

        def pv_T(tau):
            return black76.price(F, K, tau, sig, np.exp(-r * tau), is_call)
        per_day = -(pv_T(T + dt) - pv_T(T - dt)) / (2 * dt) / 365
        assert np.allclose(g["theta"], per_day, rtol=1e-6, atol=1e-9)
