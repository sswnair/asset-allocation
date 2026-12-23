import numpy as np
import pandas as pd
import pytest

from asset_allocation import policy


def test_the_policy_in_force_depends_on_the_date(data_folder):
    # Policy effective October 1, 2022, page 5: 49% equities, plus or minus 5 points.
    now = policy.policies(data_folder, "2026-12-22")[1]
    assert now.target.tolist() == [0.49, 0.23, 0.05, 0.20, 0.03, 0.0]
    assert now.low == pytest.approx([0.44, 0.18, 0.02, 0.15, 0.0, 0.0])
    assert now.high == pytest.approx([0.54, 0.28, 0.08, 0.25, 0.06, 0.02])
    # The 2022 study, page 12, shows the targets before the change.
    before = policy.policies(data_folder, "2022-09-30")[1]
    assert before.target.tolist() == [0.59, 0.25, 0.05, 0.08, 0.03, 0.0]


def test_all_targets_add_up_to_one(data_folder):
    for when in policy.changes(data_folder):
        for p in policy.policies(data_folder, when).values():
            assert p.target.sum() == pytest.approx(1.0)


def test_a_breach_is_a_weight_outside_its_range(data_folder):
    p = policy.policies(data_folder, "2026-12-22")[1]
    # Equities at 55% are over the 54% limit; bonds at 17% are under 18%.
    assert p.breaches([0.55, 0.17, 0.05, 0.20, 0.03, 0.0]).tolist() == [True, True, False, False, False, False]
    assert not p.breaches(p.high).any() and not p.breaches(p.low).any()


def test_the_bond_benchmark_changed_with_the_policy(data_folder):
    assert policy.bond_mix(data_folder, "2022-09-30").tolist() == [0.40, 0.30, 0.24, 0.03, 0.03]
    assert policy.bond_mix(data_folder, "2022-10-01").tolist() == [0.22, 0.22, 0.17, 0.17, 0.22]


def test_assumptions_build_the_bond_row_from_its_parts(data_folder):
    a = policy.assumptions(data_folder)
    assert a.as_of == pd.Timestamp("2025-12-31")
    # Study of June 2026, page 39: equities 6.7% compound over 20 years with 16.4% volatility.
    assert a.compound[20][0] == 0.067 and a.volatility[0] == pytest.approx(0.164)
    # CalPERS shows 6.9% for the bond benchmark as a whole; the five parts give 6.8%.
    assert a.volatility[1] == pytest.approx(0.069, abs=0.002)
    # Compound to average: 0.067 + 0.164^2 / 2 = 0.067 + 0.013448 = 0.080448.
    assert a.average(a.compound[20])[0] == pytest.approx(0.080448)
    assert np.linalg.eigvalsh(a.cov).min() > 0


def test_unknown_dates_stop_the_run(data_folder):
    with pytest.raises(ValueError, match="no assumptions"):
        policy.assumptions(data_folder, "2024-01-01")


def test_every_figure_names_its_document(data_folder):
    folder = data_folder / "calpers"
    known = set(pd.read_csv(folder / "documents.csv")["document"])
    for path in folder.glob("*.csv"):
        table = pd.read_csv(path)
        if path.name not in ("documents.csv", "correlations.csv"):
            assert set(table["document"]) <= known, path.name


def test_published_holdings_add_up_to_the_trust(data_folder):
    when, dollars = policy.holdings(data_folder)
    # June 30, 2026 review, page 1, in millions: 13,062.2 + 6,008.8 + 1,307.7 + 5,163.6 + 789.4 + 17.1 = 26,348.8.
    assert when == pd.Timestamp("2026-06-30") and dollars.sum() == pytest.approx(26348.8)
    as_of, size = policy.size(data_folder)
    assert as_of == pd.Timestamp("2026-11-30") and size == 25_794_723_106
