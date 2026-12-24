"""Player ranking, value scores and captaincy recommendations."""

from __future__ import annotations

import pandas as pd


def rank_players(snapshot: pd.DataFrame) -> pd.DataFrame:
    """Add value and a transparent composite score, then rank players.

    The composite blends percentile ranks: expected points carries half the
    weight, value per million carries thirty percent, and form plus the
    five week fixture run share the remaining twenty percent.
    """
    ranked = snapshot.copy()
    ranked["value_score"] = (ranked["expected_points"] / ranked["price"]).round(4)
    ranked["season_value"] = (ranked["total_points"] / ranked["price"]).round(2)
    fixture_score = 6 - ranked["fixture_difficulty_next5"]
    # Percentiles are taken within position, so cheap goalkeepers do not
    # crowd every attacker out of the ranking on value alone.
    by_position = ranked.groupby("position")
    ranked["composite_score"] = (
        0.50 * by_position["expected_points"].rank(pct=True)
        + 0.30 * by_position["value_score"].rank(pct=True)
        + 0.10 * ranked["form"].rank(pct=True)
        + 0.10 * fixture_score.rank(pct=True)
    ).mul(100).round(2)
    ranked = ranked.sort_values(
        ["composite_score", "expected_points"], ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


def captain_picks(ranked: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Rank captain options by expected points with a differential note."""
    picks = ranked.sort_values("expected_points", ascending=False).head(top_n).copy()
    picks["captain_expected_points"] = (picks["expected_points"] * 2).round(2)
    picks["differential_score"] = (
        picks["expected_points"] * (1 - picks["ownership_percent"] / 100)).round(3)
    columns = ["name", "team", "position", "price", "expected_points",
               "captain_expected_points", "form", "next_fixture_difficulty",
               "next_is_home", "ownership_percent", "differential_score"]
    return picks[columns].reset_index(drop=True)


def best_by_position(ranked: pd.DataFrame, top_n: int = 5) -> dict[str, pd.DataFrame]:
    return {pos: ranked[ranked["position"] == pos].head(top_n)
            for pos in ["GK", "DEF", "MID", "FWD"]}
