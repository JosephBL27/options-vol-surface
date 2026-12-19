"""Rebuild every figure in figures/ from the sample data.

    python scripts/make_figures.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import style  # noqa: E402
from volsurface import build_surface  # noqa: E402
from volsurface.data import load_chain  # noqa: E402
from volsurface.density import density, prob_above  # noqa: E402
from volsurface.rates import load_tbill_csv, rate_on  # noqa: E402
from volsurface.svi import svi_w  # noqa: E402

OUT = ROOT / "figures"
RATES = load_tbill_csv(ROOT / "data" / "tbill_13wk.csv")


def surface_for(sym, date="2026-11-20"):
    return build_surface(load_chain(ROOT / "data" / "sample" / f"{sym}_{date}.csv"), rate_on(date, RATES))


def fig_smiles(theme):
    t = style.apply(theme)
    s = surface_for("MU")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, e in zip(axes, s.expiries):
        q = s.quotes[(s.quotes.expiration == e) & s.quotes.use_fit]
        f = s.fits[e]
        x = q.strike / s.forwards[e]["F"]
        ax.vlines(x, 100 * q.iv_bid, 100 * q.iv_ask, color=t["muted"], linewidth=2.2, alpha=0.9)
        kk = np.linspace(q.k.min() - 0.03, q.k.max() + 0.03, 300)
        ax.plot(np.exp(kk), 100 * np.sqrt(svi_w(f["params"], kk) / f["T"]), color=t["s1"])
        days = round(f["T"] * 365)
        ax.set_title(f"{pd.Timestamp(e):%d %b}  ·  {days} days", color=t["ink"])
        ax.text(0.03, 0.04, f"RMSE {f['rmse_volpts']:.2f} vol pts\n{100 * f['within_spread']:.0f}% inside bid-ask",
                transform=ax.transAxes, color=t["ink2"], fontsize=9)
        ax.set_xlabel("strike / forward")
    axes[0].set_ylabel("implied vol (%)")
    axes[0].annotate("bid-ask IV", xy=(0.80, 0.93), xycoords="axes fraction", color=t["muted"], fontsize=9)
    axes[0].annotate("SVI fit", xy=(0.80, 0.86), xycoords="axes fraction", color=t["s1"], fontsize=9)
    fig.suptitle("MU option smiles at the 20 Nov 2026 close: each bar is one quote's bid-ask, the line is the fitted smile",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    style.save(fig, str(OUT / "smiles"), theme)
    plt.close(fig)


def thirty_day(s):
    """ATM vol interpolated to 30 days in total variance, and the 25-delta risk reversal of the nearest expiry."""
    es = s.expiries
    T = np.array([s.fits[e]["T"] for e in es])
    w = np.array([float(svi_w(s.fits[e]["params"], 0.0)) for e in es])
    t30 = 30 / 365
    if T.min() <= t30 <= T.max():
        w30 = np.interp(t30, T, w)
    else:
        w30 = w[np.argmin(np.abs(T - t30))] * t30 / T[np.argmin(np.abs(T - t30))]
    near = es[int(np.argmin(np.abs(T - t30)))]
    return math.sqrt(w30 / t30), s.skew(near)["rr25"]


def fig_history(theme):
    t = style.apply(theme)
    allrows = load_chain(ROOT / "data" / "sample" / "MU_monthly.csv")
    rows = []
    for d, g in allrows.groupby("date"):
        try:
            s = build_surface(g.reset_index(drop=True), rate_on(d, RATES))
            atm, rr = thirty_day(s)
            rows.append(dict(date=pd.Timestamp(d), atm=atm, rr=rr))
        except (ValueError, KeyError):
            continue
    h = pd.DataFrame(rows)
    h.to_csv(OUT / "mu_monthly_skew.csv", index=False, float_format="%.5f")
    # a month the sample lacks breaks the line instead of drawing a straight segment across it
    gap = h.date.diff().dt.days.gt(45)
    hp = pd.concat([h, pd.DataFrame({"date": h.date[gap] - pd.Timedelta(days=1), "atm": np.nan, "rr": np.nan})]).sort_values("date")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(hspace=0.25))
    a1.plot(hp.date, 100 * hp.atm, color=t["s1"], marker="o", markersize=4)
    a1.set_ylabel("30-day ATM vol (%)")
    a2.axhline(0, color=t["axis"], linewidth=0.8)
    a2.plot(hp.date, 100 * hp.rr, color=t["s2"], marker="o", markersize=4)
    a2.set_ylabel("25Δ risk reversal (vol pts)")
    i = int(h.rr.idxmin())
    a2.annotate(f"most put-skewed: {100 * h.rr[i]:.1f}", xy=(h.date[i], 100 * h.rr[i]), xytext=(10, -2),
                textcoords="offset points", color=t["ink2"], fontsize=9, va="center")
    fig.suptitle(f"MU volatility level and skew, one chain a month, {len(h)} surfaces (gaps: months the sample lacks)",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    style.save(fig, str(OUT / "mu_history"), theme)
    plt.close(fig)
    return h


def fig_density(theme):
    t = style.apply(theme)
    s = surface_for("SPY")
    e = s.expiries[1]
    F, f = s.forwards[e]["F"], s.fits[e]
    K = np.linspace(0.7 * F, 1.16 * F, 800)
    q = density(F, K, f["params"])
    atm = s.atm_vol(e)
    sd = atm * math.sqrt(f["T"])
    logn = np.exp(-0.5 * ((np.log(K / F) + 0.5 * sd * sd) / sd) ** 2) / (K * sd * math.sqrt(2 * math.pi))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.fill_between(K, 0, q, color=t["s1"], alpha=0.12, linewidth=0)
    ax.plot(K, q, color=t["s1"], label="from the smile")
    ax.plot(K, logn, color=t["muted"], linestyle=(0, (4, 3)), linewidth=1.6, label="flat vol at ATM")
    for move in (-0.20, 0.10):   # both inside the quoted strikes (k from -0.36 to +0.11)
        Kx = F * (1 + move)
        p_s = prob_above(F, Kx, f["params"]) if move > 0 else 1 - prob_above(F, Kx, f["params"])
        d2 = -math.log(Kx / F) / sd - 0.5 * sd
        p_f = ndtr(d2) if move > 0 else 1 - ndtr(d2)
        ax.axvline(Kx, color=t["axis"], linewidth=0.8)
        word = "above" if move > 0 else "below"
        ax.text(Kx, ax.get_ylim()[1] * 0.92, f"{word} {100 * move:+.0f}%\nsmile {100 * p_s:.1f}%\nflat {100 * p_f:.1f}%  ",
                color=t["ink2"], fontsize=9, va="top", ha="right" if move < 0 else "left")
    ax.set_xlabel(f"SPY at {pd.Timestamp(e):%d %b %Y} expiry")
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.text(F * 0.985, max(q) * 1.03, "from the smile", color=t["s1"], fontsize=9.5, ha="right")
    ax.text(F * 0.86, max(logn) * 0.62, "flat vol at ATM", color=t["muted"], fontsize=9.5, ha="right")
    fig.suptitle("Priced odds for SPY: the skew fattens the far left tail and thins the right one",
                 x=0.01, ha="left", fontsize=12, color=t["ink"])
    style.save(fig, str(OUT / "spy_density"), theme)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for theme in ("light", "dark"):
        fig_smiles(theme)
        fig_density(theme)
        h = fig_history(theme)
    print(h.round(4).to_string(index=False))
