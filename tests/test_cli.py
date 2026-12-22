from pathlib import Path

from volsurface.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_prints_one_row_per_expiry(capsys):
    out = main([str(ROOT / "data/sample/SPY_2026-11-20.csv"), "--rates", str(ROOT / "data/tbill_13wk.csv")])
    assert len(out) == 4
    assert "SPY on 2026-11-20" in capsys.readouterr().out
