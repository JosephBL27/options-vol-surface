import numpy as np

from volsurface.svi import calendar_check, fit_svi, svi_g, svi_w


def test_recovers_known_parameters():
    true = np.array([0.02, 0.12, -0.55, 0.03, 0.18])
    T = 0.25
    k = np.linspace(-0.45, 0.35, 25)
    fit = fit_svi(k, svi_w(true, k), T)
    assert fit["rmse_volpts"] < 1e-3
    kk = np.linspace(-0.4, 0.3, 50)
    assert np.allclose(svi_w(fit["params"], kk), svi_w(true, kk), atol=1e-6)


def test_noisy_quotes_fit_inside_the_spread():
    rng = np.random.default_rng(7)
    true = np.array([0.015, 0.10, -0.6, 0.0, 0.2])
    T = 0.1
    k = np.linspace(-0.4, 0.25, 30)
    iv = np.sqrt(svi_w(true, k) / T)
    half = 0.004
    noisy = iv + rng.uniform(-half, half, size=k.size) * 0.5
    fit = fit_svi(k, noisy ** 2 * T, T, iv_bid=iv - half, iv_ask=iv + half)
    assert fit["within_spread"] == 1.0
    assert fit["butterfly_ok"]


def test_butterfly_factor_flags_an_arbitrage_smile():
    # a steep, nearly kinked smile with tiny variance breaks g(k) >= 0 near the kink
    bad = np.array([-0.05, 2.0, 0.0, 0.0, 0.01])
    assert np.nanmin(svi_g(bad, np.linspace(-0.2, 0.2, 401))) < 0


def test_calendar_check_catches_crossing_term_structure():
    k = np.linspace(-0.3, 0.3, 21)
    near = fit_svi(k, svi_w([0.03, 0.1, -0.5, 0.0, 0.2], k), 0.1)
    far = fit_svi(k, svi_w([0.01, 0.1, -0.5, 0.0, 0.2], k), 0.3)
    rows = calendar_check({"2026-01-16": near, "2026-03-20": far})
    assert rows[0]["calendar_ok"] is False
