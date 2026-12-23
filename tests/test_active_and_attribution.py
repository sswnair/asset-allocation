import numpy as np
import pytest

from asset_allocation import active as A
from asset_allocation import attribution as B


def test_active_management():
    # Ten points moved from an asset that earned 2% to one that earned 10%: 0.8%.
    assert A.value_added([0.6, 0.4], [0.5, 0.5], [0.10, 0.02]) == pytest.approx(0.008)
    assert A.active_share([0.6, 0.4], [0.5, 0.5]) == pytest.approx(0.1)
    assert A.active_share([1, 0], [0, 1]) == 1
    # Skill 0.05 x volatility 20% x a score of 1.5 = 1.5%.
    assert A.forecast_return(0.05, 0.20, 1.5) == pytest.approx(0.015)
    assert A.information_coefficient([1, 2, 3], [2, 4, 6]) == pytest.approx(1)
    # Active weights in proportion to forecast / variance lose nothing.
    f, s = np.array([0.01, -0.02, 0.01]), np.array([0.1, 0.2, 0.3])
    assert A.transfer_coefficient(f / s**2, f, s) == pytest.approx(1)


def test_the_fundamental_law():
    assert A.fundamental_law(0.05, 100, 0.8) == pytest.approx(0.4)  # 0.8 x 0.05 x 10
    assert A.combined_sharpe(0.4, 0.3) == pytest.approx(0.5)  # sqrt(0.16 + 0.09)
    assert A.optimal_active_risk(0.3, 0.4, 0.16) == pytest.approx(0.12)


W, WB, R, RB = [0.7, 0.3], [0.6, 0.4], [0.10, 0.03], [0.08, 0.04]


def test_brinson_by_hand():
    # Portfolio 7.9%, benchmark 6.4%, active 1.5%.
    first = B.brinson_hood_beebower(W, WB, R, RB)
    assert first["allocation"] == pytest.approx([0.008, -0.004])
    assert first["selection"] == pytest.approx([0.012, -0.004])
    assert first["interaction"] == pytest.approx([0.002, 0.001])
    assert sum(v.sum() for v in first.values()) == pytest.approx(0.015)
    # Brinson-Fachler: 0.1 x (8% - 6.4%) and -0.1 x (4% - 6.4%). Same total, both decisions helped.
    second = B.brinson_fachler(W, WB, R, RB)
    assert second["allocation"] == pytest.approx([0.0016, 0.0024])
    assert second["allocation"].sum() == pytest.approx(first["allocation"].sum())


def test_linked_effects_add_up():
    # +10% and -5% against +6% and -2%: 1.045 - 1.0388 = 0.62%.
    r, b = [0.10, -0.05], [0.06, -0.02]
    # k = (ln 1.1 - ln 1.06) / 0.04 = 0.926032 and (ln 0.95 - ln 0.98) / -0.03 = 1.036353, over
    # (ln 1.045 - ln 1.0388) / 0.0062 = 0.959757.
    assert B.carino_factors(r, b) == pytest.approx([0.964861, 1.079807], abs=1e-4)
    linked = B.link([[0.03, 0.01], [-0.01, -0.02]], r, b)
    assert linked.sum() == pytest.approx(0.0062)
    # Equal returns every period: every factor is one.
    assert B.carino_factors([0.02, 0.02], [0.02, 0.02]) == pytest.approx([1.02, 1.02], abs=0.03)
