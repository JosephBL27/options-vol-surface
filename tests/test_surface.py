import numpy as np


def test_real_chains_build_clean_surfaces(chain, rate):
    from volsurface import build_surface
    for sym in ("MU", "SPY", "NVDA"):
        s = build_surface(chain(sym), rate)
        assert len(s.fits) == 4, sym
        sm = s.summary()
        assert (sm.rmse_volpts < 2.0).all(), sym
        assert sm.butterfly_ok.all(), sym
        assert all(c["calendar_ok"] for c in s.calendar), sym
        # equity skew: puts over calls at 25 delta
        assert (sm.rr25 < 0).all(), sym


def test_forwards_sit_near_each_other_across_expiries(chain, rate):
    from volsurface import build_surface
    s = build_surface(chain("SPY"), rate)
    F = np.array([f["F"] for f in s.forwards.values()])
    assert F.max() / F.min() - 1 < 0.01


def test_own_greeks_agree_with_the_vendor_near_the_money(chain, rate):
    from volsurface import black76, build_surface
    s = build_surface(chain("MU"), rate)
    q = s.quotes[s.quotes.clean & (s.quotes.otm_delta > 0.1)]
    g = black76.greeks(q.F.values, q.strike.values, q["T"].values, q.iv_mid.values, q.DF.values, q.is_call.values)
    ratio = g["gamma"] / q.gamma.values
    assert 0.95 < np.median(ratio) < 1.05
