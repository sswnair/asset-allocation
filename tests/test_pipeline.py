from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from asset_allocation import pipeline
from asset_allocation.inputs import N, History
from asset_allocation.market import Market, collapse
from asset_allocation.measures import MEASURES, measure


def test_every_approach_is_fully_invested_every_day(results):
    for k, a in results.approaches.items():
        w = a.run.weights
        assert np.abs(w.sum(axis=1) - 1).max() < 1e-9, k
        assert w.min() >= -1e-9, k
        assert a.today.sum() == pytest.approx(1.0) and a.today.min() >= -1e-9, k


def test_optimized_mixes_respect_the_limits_of_the_study(results):
    low, high = results.data.limits
    for goal, chosen in results.solved.items():
        if goal != "parity":
            w = np.array(list(chosen.values()))[:, :N]
            assert (w >= low - 1e-7).all() and (w <= high + 1e-7).all(), goal
            assert not results.approaches[f"long_{goal}"].today[N]
            assert (results.approaches[f"long_{goal}"].today[:N] >= low - 1e-7).all()


def test_tilts_respect_the_trusts_limits_and_sectors_theirs(results):
    p = results.data.policies[1]
    assert not any(p.breaches(t.weights).any() for t in results.tilt_log.values())
    base, _, tilted = results.sector
    assert np.abs(tilted - base).max() <= 0.05 + 1e-9
    assert collapse(results.approaches["sectors"].run.weights[-1]) == pytest.approx(
        collapse(results.approaches["cerbt1"].run.weights[-1]), abs=0.03
    )


def test_no_decision_uses_a_later_price(loaded, results):
    """Runs again with every return after a day scrambled. Up to that day,
    values, weights and estimates must not move, beyond rounding."""
    data = loaded[0]
    cut = int(results.ends[results.ends < results.last - 400][-1])
    funds = data.market.funds.copy()
    later = np.random.default_rng(1).permutation(np.arange(cut + 1, len(funds)))
    funds.iloc[cut + 1 :] = -1.5 * funds.iloc[later].to_numpy()
    sectors = data.sectors.copy()
    sectors.loc[sectors.index > data.market.dates[cut]] = 1.0 / sectors.shape[1]
    other = pipeline.run(replace(data, market=Market(funds, data.market.bills, data.market.mix), sectors=sectors))
    n = cut - results.first + 1
    for k, a in results.approaches.items():
        if a.kind != "Long-term":  # these use today's assumptions by design
            b = other.approaches[k]
            assert np.abs(a.run.value.to_numpy()[:n] - b.run.value.to_numpy()[:n]).max() < 1e-11, k
            assert np.abs(a.run.weights[:n] - b.run.weights[:n]).max() < 1e-11, k
            assert not np.allclose(a.run.value.to_numpy()[n:], b.run.value.to_numpy()[n:]), k
    assert results.known[cut].cov == pytest.approx(other.known[cut].cov, abs=1e-14) and results.known[
        cut
    ].mean == pytest.approx(other.known[cut].mean, abs=1e-12)
    assert results.leader.chosen.loc[: data.market.dates[cut]].equals(other.leader.chosen.loc[: data.market.dates[cut]])


def test_the_leader_only_follows_rules_that_existed(results):
    assert not any(k.startswith("long_") for k in results.leader.chosen)
    assert results.approaches["leader"].today.tolist() == results.approaches[results.leader.today].today.tolist()


def test_active_returns_are_fully_explained(results):
    for k in ("cerbt1", "tilts", "trend", "sectors", "leader", "adaptive_sharpe"):
        e = pipeline.explain(results, k)
        assert e["allocation"].sum() + e["selection"].sum() + e["cost"] == pytest.approx(e["active"], abs=1e-9), k
        run = results.approaches[k].run.value
        assert e["active"] == pytest.approx(run.iloc[-1] - results.benchmark.value.iloc[-1])


def test_strategy_1_and_its_benchmark_differ_only_by_a_day_and_costs(results):
    e = pipeline.explain(results, "cerbt1")
    assert abs(results.table.loc["cerbt1", "annual_return"] - results.table.loc["benchmark", "annual_return"]) < 0.001
    assert e["cost"] < 0


def test_the_table_has_every_measure(results):
    assert list(results.table.columns) == list(MEASURES)
    assert not results.table.drop(index="benchmark").isna().any().any()
    assert (
        results.table.loc["benchmark", "beta"] == pytest.approx(1.0)
        and results.table.loc["benchmark", "tracking_error"] == 0
    )


def test_measures_of_four_months_by_hand():
    r, bench, bills = [-0.10, 0.05, 0.02, -0.01], [-0.08, 0.04, 0.03, -0.02], [0.0] * 4
    m = measure(r, bench, bills, inflation=0.02, required=0.05, turnover=0.4, cost=0.001)
    # 0.90 x 1.05 x 1.02 x 0.99 = 0.954261. The low is the first month, 10% under the start.
    assert m["growth"] == pytest.approx(0.954261) and m["max_drawdown"] == pytest.approx(0.10)
    assert m["longest_drawdown"] == 4 and m["worst_month"] == -0.10
    # Under a year, so the return is not annualized: -4.5739%. After 2% inflation, 0.954261 / 1.02 - 1.
    assert m["annual_return"] == pytest.approx(-0.045739) and m["real_return"] == pytest.approx(0.954261 / 1.02 - 1)
    # Mean -0.01, so -0.12 a year. Ahead of the benchmark in two months of four: +1% in February and +1% in April.
    assert m["average_return"] == pytest.approx(-0.12) and m["batting_average"] == 0.5
    # Active returns -2%, 1%, -1%, 1%: mean -0.25%, -3% a year.
    assert m["active_return"] == pytest.approx(-0.03)
    # Average gain 3.5%, average loss 5.5%.
    assert m["gain_to_loss"] == pytest.approx(0.035 / 0.055)
    assert m["turnover"] == 0.4 and m["cost"] == 0.001


def test_a_rerun_with_another_cost_reuses_the_estimates(loaded, results):
    free = pipeline.run(loaded[0], cost=0.0, reuse=results)
    assert free.known is results.known
    assert (
        (free.table["annual_return"].drop("benchmark") >= results.table["annual_return"].drop("benchmark") - 1e-12)
        .drop("leader")
        .all()
    )
    with pytest.raises(ValueError, match="same data and window"):
        pipeline.run(loaded[0], window=504, reuse=results)


def test_the_window_needs_enough_history(loaded):
    with pytest.raises(ValueError, match="not enough history"):
        History(loaded[0].market).at(500, loaded[0].policies[1].target)


def test_the_boards_returns_fall_when_prices_run_ahead(loaded):
    data = loaded[0]
    last = len(data.market.dates) - 1
    now = pipeline.outlook(data, last, 20)
    since = (1 + data.market.classes[data.market.dates > data.board.as_of]).prod() - 1
    elapsed = (data.market.dates[last] - data.board.as_of).days / 365.25
    for i in range(6):
        ahead = 1 + since.iloc[i] > (1 + data.board.compound[20][i]) ** elapsed
        assert (now[i] < data.board.compound[20][i]) == ahead


def test_the_sample_gives_the_figures_in_the_readme(results):
    t = results.table
    assert results.dates[-1] == pd.Timestamp("2026-12-22") and len(results.monthly) == 185
    for key, annual, risk, fall, sharpe in (
        ("benchmark", 6.85, 11.21, 23.7, 0.50),
        ("cerbt1", 6.89, 11.23, 23.6, 0.50),
        ("sixty_forty", 7.31, 10.30, 23.8, 0.58),
        ("long_return", 8.87, 13.53, 24.1, 0.57),
        ("long_risk", 3.16, 6.72, 19.3, 0.25),
        ("adaptive_return", 7.71, 12.58, 24.1, 0.52),
        ("adaptive_sharpe", 3.30, 8.32, 21.6, 0.23),
        ("long_sharpe", 3.69, 7.19, 20.8, 0.31),
        ("tilts", 6.73, 11.02, 22.3, 0.49),
        ("trend", 4.05, 6.89, 10.9, 0.37),
        ("sectors", 7.30, 11.07, 22.4, 0.54),
        ("ladder", 5.65, 9.88, 21.9, 0.44),
        ("insurance", 4.56, 7.85, 15.9, 0.39),
        ("leader", 5.03, 8.78, 15.3, 0.41),
    ):
        row = t.loc[key]
        assert row["annual_return"] * 100 == pytest.approx(annual, abs=0.006), key
        assert row["volatility"] * 100 == pytest.approx(risk, abs=0.006), key
        assert row["max_drawdown"] * 100 == pytest.approx(fall, abs=0.06), key
        assert row["sharpe"] == pytest.approx(sharpe, abs=0.006), key
