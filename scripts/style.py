"""One look for every figure: light and dark variants for GitHub's two themes.

Colours were checked with a colour-vision-deficiency validator against both
GitHub surfaces (#ffffff and #0d1117). At most three series share a panel.
"""
from __future__ import annotations

import matplotlib as mpl

THEMES = {
    "light": dict(surface="#ffffff", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9",
                  axis="#c3c2b7", s1="#2a78d6", s2="#eb6834", s3="#1baf7a", band="#cde2fb"),
    "dark": dict(surface="#0d1117", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a",
                 axis="#383835", s1="#3987e5", s2="#d95926", s3="#199e70", band="#184f95"),
}


def apply(theme: str) -> dict:
    t = THEMES[theme]
    mpl.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.labelcolor": t["ink2"], "axes.edgecolor": t["axis"], "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": t["muted"], "ytick.color": t["muted"], "xtick.labelcolor": t["ink2"], "ytick.labelcolor": t["ink2"],
        "text.color": t["ink"], "legend.frameon": False, "lines.linewidth": 2.0,
        "svg.fonttype": "none",
    })
    return t


def save(fig, path_stem: str, theme: str):
    fig.savefig(f"{path_stem}-{theme}.png", dpi=200, bbox_inches="tight", pad_inches=0.25,
                metadata={"Software": None})
