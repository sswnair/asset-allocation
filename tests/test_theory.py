import numpy as np
import pytest

from asset_allocation import theory as T


def test_utility_and_the_split_with_treasury_bills():
    # 10% - 0.5 x 4 x 0.2^2 = 2%.
    assert T.utility(0.10, 0.20, 4) == pytest.approx(0.02)
    # (10% - 3%) / (4 x 0.04) = 43.75% in the risky portfolio.
    assert T.risky_share(0.10, 0.03, 0.20, 4) == pytest.approx(0.4375)
    # Half the volatility on the line from 3% to 10%: 3% + 0.07 / 0.2 x 0.1 = 6.5%.
    assert T.capital_allocation_line(0.03, 0.10, 0.20, 0.10) == pytest.approx(0.065)


def test_the_best_split_is_the_best():
    share = T.risky_share(0.10, 0.03, 0.20, 4)

    def u(y):
        return T.utility(0.03 + y * 0.07, y * 0.20, 4)

    assert u(share) > max(u(share - 0.01), u(share + 0.01))


def test_capm_and_the_share_of_market_risk():
    assert T.capm(0.03, 1.2, 0.08) == pytest.approx(0.09)  # 3% + 1.2 x 5%
    r, b = [0.10, -0.05, 0.04, -0.01], [0.06, -0.02, 0.03, -0.03]
    # The correlation squared: 0.0077^2 / (0.0126 x 0.0054).
    assert T.systematic_share(r, b) == pytest.approx(0.0077**2 / (0.0126 * 0.0054))


def test_means_and_spread():
    assert T.geometric_from_arithmetic(0.08, 0.20) == pytest.approx(0.06)  # 8% - 0.04 / 2
    assert T.arithmetic_from_geometric(0.06, 0.20) == pytest.approx(0.08)
    assert T.effective_assets([0.5, 0.25, 0.25]) == pytest.approx(1 / 0.375)
    assert T.effective_assets(np.full(4, 0.25)) == pytest.approx(4)
