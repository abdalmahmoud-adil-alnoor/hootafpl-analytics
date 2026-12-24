"""End to end pipeline used by the command line interface and the tests."""

from __future__ import annotations

import json
from pathlib import Path

from . import charts
from .data import generate_all
from .model import predict_next, train_models
from .optimizer import greedy_squad, optimise_squad, verify_squad
from .ranking import captain_picks, rank_players

RANKING_COLUMNS = [
    "rank", "player_id", "name", "team", "position", "price", "total_points",
    "form", "minutes", "goals", "assists", "clean_sheets", "saves", "bonus",
    "xg", "xa", "xgi", "points_per_million", "points_per_90",
    "fixture_difficulty_next5", "next_fixture_difficulty", "next_is_home",
    "ownership_percent", "ict_index", "expected_points",
    "expected_points_next5", "value_score", "composite_score",
]
SQUAD_COLUMNS = [
    "player_id", "name", "team", "position", "price", "expected_points",
    "total_points", "form", "fixture_difficulty_next5", "ownership_percent",
    "is_starter", "is_captain",
]


def run_pipeline(seed: int = 42, budget: float = 100.0,
                 root: Path | None = None, make_charts: bool = True) -> dict:
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    players, gameweeks, snapshot = generate_all(seed=seed)
    trained = train_models(gameweeks, seed=seed)
    predicted = predict_next(snapshot, gameweeks, trained["best_model"])
    ranked = rank_players(predicted)
    squad = optimise_squad(ranked, budget=budget)
    greedy = greedy_squad(ranked, budget=budget)
    report = verify_squad(squad, budget)
    greedy_report = verify_squad(greedy, budget)
    captains = captain_picks(ranked, top_n=5)
    metrics = {name: item["metrics"] for name, item in trained["results"].items()}

    summary = {
        "data_note": "Fully synthetic seeded data. No real player data is used.",
        "seed": seed,
        "players": int(len(players)),
        "teams": int(players["team"].nunique()),
        "gameweeks_simulated": int(gameweeks["gameweek"].nunique()),
        "player_gameweek_rows": int(len(gameweeks)),
        "train_rows": trained["train_rows"],
        "test_rows": trained["test_rows"],
        "test_from_gameweek": trained["test_from_week"],
        "best_model": trained["best_model_name"],
        "metrics": metrics,
        "squad": report,
        "greedy_baseline": greedy_report,
        "objective_gain_over_greedy": round(
            report["objective"] - greedy_report["objective"], 3),
        "top_captain_pick": captains.iloc[0].to_dict(),
        "top_ranked_player": ranked.iloc[0][
            ["name", "team", "position", "price", "expected_points",
             "value_score", "composite_score"]].to_dict(),
    }

    data_dir, output_dir, asset_dir = root / "data", root / "outputs", root / "assets"
    for folder in [data_dir, output_dir, asset_dir]:
        folder.mkdir(parents=True, exist_ok=True)
    ranked[RANKING_COLUMNS].to_csv(data_dir / "players.csv", index=False)
    ranked[RANKING_COLUMNS].to_csv(output_dir / "player-rankings.csv", index=False)
    squad[SQUAD_COLUMNS].to_csv(output_dir / "optimal-squad.csv", index=False)
    greedy[SQUAD_COLUMNS].to_csv(output_dir / "greedy-squad.csv", index=False)
    captains.to_csv(output_dir / "captain-picks.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")

    chart_paths = []
    if make_charts:
        chart_paths = [
            charts.top_players_chart(ranked, asset_dir / "top-players-value.png"),
            charts.predicted_vs_actual_chart(
                trained["test"], metrics[trained["best_model_name"]],
                trained["best_model_name"], asset_dir / "predicted-vs-actual.png"),
            charts.squad_dashboard_chart(
                squad, report, asset_dir / "optimal-squad-dashboard.png"),
            charts.price_value_chart(ranked, asset_dir / "price-vs-expected-points.png"),
        ]
    return {"summary": summary, "ranked": ranked, "squad": squad,
            "greedy": greedy, "captains": captains, "test": trained["test"],
            "chart_paths": [str(p) for p in chart_paths], "root": str(root)}
