import json

import numpy as np
import pandas as pd
import pytest

from hootafpl.data import SQUAD_SHAPE, generate_players
from hootafpl.optimizer import SQUAD_QUOTAS, verify_squad
from hootafpl.pipeline import run_pipeline


def test_player_pool_shape_and_positions(data):
    players, gameweeks, snapshot = data
    assert len(players) == 460
    assert players["team"].nunique() == 20
    assert players["name"].is_unique
    for position, per_team in SQUAD_SHAPE.items():
        assert (players["position"] == position).sum() == per_team * 20
    assert len(gameweeks) == 460 * 20
    assert len(snapshot) == 460


def test_data_generation_is_reproducible():
    first = generate_players(seed=123)
    second = generate_players(seed=123)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(generate_players(seed=124))


def test_prices_and_fixture_difficulty_are_in_range(data):
    _, _, snapshot = data
    assert snapshot["price"].between(4.0, 14.0).all()
    assert snapshot["next_fixture_difficulty"].between(1, 5).all()
    assert snapshot["fixture_difficulty_next5"].between(1, 5).all()
    assert snapshot["ownership_percent"].between(0, 100).all()
    assert (snapshot["xg"] >= 0).all() and (snapshot["xa"] >= 0).all()


def test_snapshot_has_expected_analytics_columns(data):
    snapshot = data[2]
    for column in ["total_points", "form", "minutes", "goals", "assists",
                   "clean_sheets", "saves", "bonus", "xg", "xa", "xgi",
                   "points_per_million", "points_per_90", "ict_index"]:
        assert column in snapshot.columns
    assert np.allclose(snapshot["xgi"], snapshot["xg"] + snapshot["xa"], atol=0.02)


def test_time_split_has_no_overlap(trained):
    assert trained["train_rows"] == 460 * 15
    assert trained["test_rows"] == 460 * 5
    assert trained["test"]["gameweek"].min() == 16


def test_best_model_beats_both_baselines(trained):
    metrics = {name: item["metrics"] for name, item in trained["results"].items()}
    best = metrics[trained["best_model_name"]]
    assert best["mae"] < metrics["Train mean baseline"]["mae"]
    assert best["mae"] < metrics["Form baseline"]["mae"]
    assert best["r2"] > 0
    assert all(np.isfinite(value) for item in metrics.values() for value in item.values())


def test_ranking_is_sorted_and_value_is_correct(ranked):
    assert ranked["composite_score"].is_monotonic_decreasing
    assert ranked["rank"].tolist() == list(range(1, len(ranked) + 1))
    expected = ranked["expected_points"] / ranked["price"]
    assert np.allclose(ranked["value_score"], expected, atol=0.0001)
    assert (ranked["expected_points"] >= 0).all()


def test_captain_picks_are_sorted_and_doubled(captains):
    assert len(captains) == 5
    assert captains["expected_points"].is_monotonic_decreasing
    assert np.allclose(captains["captain_expected_points"],
                       captains["expected_points"] * 2, atol=0.02)


def test_optimal_squad_passes_every_constraint(squad):
    report = verify_squad(squad, budget=100.0)
    assert report["all_passed"], report["checks"]
    assert report["cost"] <= 100.0
    assert len(squad) == 15
    for position, quota in SQUAD_QUOTAS.items():
        assert (squad["position"] == position).sum() == quota
    assert (squad["team"].value_counts() <= 3).all()
    assert squad["is_starter"].sum() == 11
    assert squad["is_captain"].sum() == 1


def test_captain_is_highest_expected_points_starter(squad):
    starters = squad[squad["is_starter"]]
    captain = squad[squad["is_captain"]].iloc[0]
    assert captain["expected_points"] == pytest.approx(
        starters["expected_points"].max(), abs=0.001)


def test_greedy_baseline_is_legal_but_not_better_than_optimal(squad, greedy):
    optimal = verify_squad(squad)
    baseline = verify_squad(greedy)
    assert baseline["all_passed"]
    assert optimal["objective"] >= baseline["objective"]


def test_tighter_budget_is_respected(ranked):
    from hootafpl.optimizer import optimise_squad
    squad = optimise_squad(ranked, budget=85.0)
    report = verify_squad(squad, budget=85.0)
    assert report["all_passed"]
    assert report["cost"] <= 85.0


def test_pipeline_writes_outputs_and_charts(tmp_path):
    result = run_pipeline(seed=42, root=tmp_path, make_charts=True)
    summary = json.loads((tmp_path / "outputs" / "summary.json").read_text())
    assert summary["players"] == 460
    assert summary["squad"]["all_passed"] is True
    assert result["summary"]["best_model"] == summary["best_model"]
    for relative in ["data/players.csv", "outputs/player-rankings.csv",
                     "outputs/optimal-squad.csv", "outputs/captain-picks.csv",
                     "assets/top-players-value.png",
                     "assets/predicted-vs-actual.png",
                     "assets/optimal-squad-dashboard.png",
                     "assets/price-vs-expected-points.png"]:
        path = tmp_path / relative
        minimum = 10000 if relative.endswith(".png") else 100
        assert path.exists() and path.stat().st_size > minimum
