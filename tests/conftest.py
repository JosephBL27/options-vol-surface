from pathlib import Path

import pytest

from volsurface.data import load_chain
from volsurface.rates import load_tbill_csv, rate_on

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def rate():
    return rate_on("2026-11-20", load_tbill_csv(ROOT / "data" / "tbill_13wk.csv"))


@pytest.fixture(scope="session")
def chain():
    return lambda sym: load_chain(ROOT / "data" / "sample" / f"{sym}_2026-11-20.csv")
