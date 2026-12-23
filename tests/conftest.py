"""Shared data: the offline sample, and one run on it."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from asset_allocation import analysis, load, pipeline
from asset_allocation.market import Market

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(scope="session")
def data_folder() -> Path:
    return DATA


@pytest.fixture(scope="session")
def loaded():
    return load.dataset(DATA)


@pytest.fixture(scope="session")
def results(loaded):
    """The whole sample, every approach."""
    return pipeline.run(loaded[0])


@pytest.fixture(scope="session")
def recent(loaded):
    """The last seven years of the sample, which run much faster."""
    data = loaded[0]
    keep = data.market.dates >= data.market.dates[-1] - pd.DateOffset(years=7)
    market = Market(data.market.funds[keep], data.market.bills[keep], data.market.mix)
    return pipeline.run(replace(data, market=market))


@pytest.fixture(scope="session")
def answers(recent, loaded):
    return analysis.answer(recent, loaded[1], DATA)
