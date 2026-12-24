"""Optimal squad selection under real Fantasy Premier League constraints.

Rules enforced: fifteen players (two goalkeepers, five defenders, five
midfielders, three forwards), a 100 million budget by default, at most three
players from one club, a legal starting formation, and one captain from the
starting eleven whose points count double.

The exact solver is a mixed integer linear program with three binary choices
per player: in the squad, in the starting eleven, and captain. Bench players
carry a quarter weight in the objective so the solver still buys cover with
some upside instead of treating the bench as worthless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy import sparse

SQUAD_QUOTAS = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
FORMATION_LIMITS = {"GK": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}
BENCH_WEIGHT = 0.25


def squad_objective(squad: pd.DataFrame) -> float:
    """Objective value of a selected squad with starter and captain flags."""
    starters = squad[squad["is_starter"]]
    bench = squad[~squad["is_starter"]]
    captain = squad[squad["is_captain"]]
    value = starters["expected_points"].sum() + BENCH_WEIGHT * bench["expected_points"].sum()
    if len(captain):
        value += float(captain["expected_points"].iloc[0])
    return round(float(value), 3)


def verify_squad(squad: pd.DataFrame, budget: float = 100.0) -> dict:
    """Check every constraint and return a plain report dictionary."""
    starters = squad[squad["is_starter"]]
    checks = {
        "squad_size_15": len(squad) == 15,
        "position_quotas": all(
            (squad["position"] == pos).sum() == quota
            for pos, quota in SQUAD_QUOTAS.items()),
        "within_budget": float(squad["price"].sum()) <= budget + 1e-9,
        "max_three_per_team": bool((squad["team"].value_counts() <= 3).all()),
        "starting_eleven": len(starters) == 11,
        "legal_formation": all(
            low <= (starters["position"] == pos).sum() <= high
            for pos, (low, high) in FORMATION_LIMITS.items()),
        "one_captain_in_starters": bool(
            squad["is_captain"].sum() == 1
            and squad.loc[squad["is_captain"], "is_starter"].all()),
        "no_duplicate_players": squad["player_id"].is_unique,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "cost": round(float(squad["price"].sum()), 1),
        "budget": budget,
        "remaining": round(float(budget - squad["price"].sum()), 1) + 0.0,
        "formation": "-".join(
            str(int((starters["position"] == pos).sum()))
            for pos in ["DEF", "MID", "FWD"]),
        "starting_expected_points": round(float(starters["expected_points"].sum()), 2),
        "captain": str(squad.loc[squad["is_captain"], "name"].iloc[0])
        if squad["is_captain"].any() else None,
        "captain_expected_points": round(
            float(squad.loc[squad["is_captain"], "expected_points"].iloc[0]), 2)
        if squad["is_captain"].any() else 0.0,
        "total_expected_points_with_captain": round(
            float(starters["expected_points"].sum()
                  + squad.loc[squad["is_captain"], "expected_points"].sum()), 2),
        "bench_expected_points": round(
            float(squad.loc[~squad["is_starter"], "expected_points"].sum()), 2),
        "objective": squad_objective(squad),
    }


def _finalise(players: pd.DataFrame, squad_idx, starter_idx, captain_idx) -> pd.DataFrame:
    squad = players.iloc[list(squad_idx)].copy()
    squad["is_starter"] = [i in set(starter_idx) for i in squad_idx]
    squad["is_captain"] = [i == captain_idx for i in squad_idx]
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    squad["_pos"] = squad["position"].map(order)
    squad = squad.sort_values(
        ["is_starter", "_pos", "expected_points"],
        ascending=[False, True, False]).drop(columns="_pos")
    return squad.reset_index(drop=True)


def optimise_squad(players: pd.DataFrame, budget: float = 100.0) -> pd.DataFrame:
    """Solve the squad problem exactly with mixed integer programming."""
    players = players.reset_index(drop=True)
    n = len(players)
    xp = players["expected_points"].to_numpy(dtype=float)
    # Variables are squad, starter and captain blocks. Bench weight applies
    # to squad membership, starters gain the remaining weight, captain adds
    # one extra copy of expected points.
    objective = -np.concatenate([BENCH_WEIGHT * xp, (1 - BENCH_WEIGHT) * xp, xp])

    rows, lower, upper = [], [], []

    def add(coefficients: dict[int, float], low: float, high: float):
        row = sparse.lil_matrix((1, 3 * n))
        for index, value in coefficients.items():
            row[0, index] = value
        rows.append(row.tocsr())
        lower.append(low)
        upper.append(high)

    for position, quota in SQUAD_QUOTAS.items():
        idx = np.where(players["position"].to_numpy() == position)[0]
        add({int(i): 1.0 for i in idx}, quota, quota)
    add({int(i): float(players["price"].iloc[i]) for i in range(n)}, 0, budget)
    for team in players["team"].unique():
        idx = np.where(players["team"].to_numpy() == team)[0]
        add({int(i): 1.0 for i in idx}, 0, 3)
    add({n + i: 1.0 for i in range(n)}, 11, 11)
    for position, (low, high) in FORMATION_LIMITS.items():
        idx = np.where(players["position"].to_numpy() == position)[0]
        add({int(n + i): 1.0 for i in idx}, low, high)
    add({2 * n + i: 1.0 for i in range(n)}, 1, 1)
    for i in range(n):
        add({n + i: 1.0, i: -1.0}, -np.inf, 0)          # starter implies squad
        add({2 * n + i: 1.0, n + i: -1.0}, -np.inf, 0)  # captain implies starter

    constraints = LinearConstraint(sparse.vstack(rows), lower, upper)
    result = milp(objective, integrality=np.ones(3 * n),
                  bounds=Bounds(0, 1), constraints=constraints)
    if not result.success:
        raise RuntimeError(f"Squad optimisation failed: {result.message}")
    chosen = np.rint(result.x).astype(int)
    squad_idx = np.where(chosen[:n] == 1)[0]
    starter_idx = np.where(chosen[n:2 * n] == 1)[0]
    captain_idx = int(np.where(chosen[2 * n:] == 1)[0][0])
    squad = _finalise(players, squad_idx, starter_idx, captain_idx)
    report = verify_squad(squad, budget)
    if not report["all_passed"]:
        raise RuntimeError(f"Optimised squad broke a constraint: {report['checks']}")
    return squad


def greedy_squad(players: pd.DataFrame, budget: float = 100.0) -> pd.DataFrame:
    """A simple expected points first baseline that respects every rule."""
    players = players.reset_index(drop=True)
    ranked = players.assign(value=players["expected_points"] / players["price"])
    ranked = ranked.sort_values("expected_points", ascending=False)
    chosen, team_counts = [], {}
    remaining = dict(SQUAD_QUOTAS)
    cheapest = players.groupby("position")["price"].min().to_dict()
    # Reserve the cheapest legal completion cost before each greedy pick,
    # so early premium picks can never make the squad impossible to finish.
    for position, quota in SQUAD_QUOTAS.items():
        pool = ranked[ranked["position"] == position]
        picked = 0
        for idx, player in pool.iterrows():
            if picked >= quota:
                break
            if team_counts.get(player["team"], 0) >= 3:
                continue
            spent = players.loc[chosen, "price"].sum() if chosen else 0.0
            reserve = sum(
                (count - (1 if pos == position else 0)) * cheapest[pos]
                for pos, count in remaining.items())
            if spent + player["price"] + reserve > budget:
                continue
            chosen.append(idx)
            team_counts[player["team"]] = team_counts.get(player["team"], 0) + 1
            remaining[position] -= 1
            picked += 1
        if picked < quota:
            raise RuntimeError(f"Greedy selection could not fill {position}")
    squad_pool = players.loc[chosen]
    starters = []
    # Legal shape first, then the best remaining outfield players.
    for position, minimum in [("GK", 1), ("DEF", 3), ("MID", 2), ("FWD", 1)]:
        starters.extend(squad_pool[squad_pool["position"] == position]
                        .nlargest(minimum, "expected_points").index.tolist())
    rest = squad_pool.drop(index=starters)
    rest = rest[rest["position"] != "GK"].nlargest(11 - len(starters), "expected_points")
    starters.extend(rest.index.tolist())
    captain = squad_pool.loc[starters, "expected_points"].idxmax()
    squad = _finalise(players, chosen, starters, int(captain))
    report = verify_squad(squad, budget)
    if not report["all_passed"]:
        raise RuntimeError(f"Greedy squad broke a constraint: {report['checks']}")
    return squad
