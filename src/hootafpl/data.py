"""Seeded synthetic Fantasy Premier League data generation.

Every player, price and statistic in this project is simulated. Team names
are used only as familiar labels for a twenty team league structure. No real
player data, live feed or official Fantasy Premier League data is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TEAMS = [
    "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich",
    "Leicester", "Liverpool", "Man City", "Man Utd", "Newcastle",
    "Nott'm Forest", "Southampton", "Spurs", "West Ham", "Wolves",
]

FIRST_NAMES = [
    "Alex", "Ben", "Callum", "Daniel", "Ellis", "Felix", "George", "Harry",
    "Isaac", "Jack", "Kai", "Liam", "Mason", "Noah", "Owen", "Ryan",
    "Samuel", "Theo", "Victor", "William", "Yusuf", "Zane", "Andre", "Bruno",
    "Carlos", "Diego", "Emre", "Fabio", "Gabriel", "Hugo", "Ivan", "Jonas",
    "Karim", "Lucas", "Marco", "Nico", "Omar", "Pablo", "Rafael", "Stefan",
]
LAST_NAMES = [
    "Adams", "Baker", "Clark", "Davies", "Evans", "Foster", "Green", "Hall",
    "Hughes", "Ingram", "Jones", "Kelly", "Lewis", "Moore", "Nolan", "Osman",
    "Parker", "Quinn", "Reed", "Smith", "Taylor", "Upton", "Vaughn", "Walker",
    "Young", "Zamora", "Almeida", "Barros", "Costa", "Dubois", "Eriksen",
    "Fontaine", "Garcia", "Herrera", "Iversen", "Jansen", "Kovac", "Larsen",
    "Moreau", "Novak", "Okafor", "Petrov", "Rossi", "Silva", "Tanaka",
    "Urban", "Vidal", "Weber", "Yilmaz", "Zielinski",
]

# Players per team and the price band for each position, in millions.
SQUAD_SHAPE = {"GK": 3, "DEF": 8, "MID": 8, "FWD": 4}
PRICE_BANDS = {"GK": (4.0, 6.0), "DEF": (4.0, 7.5), "MID": (4.5, 13.0), "FWD": (4.5, 14.0)}
GOAL_POINTS = {"GK": 10, "DEF": 6, "MID": 5, "FWD": 4}
CLEAN_SHEET_POINTS = {"GK": 4, "DEF": 4, "MID": 1, "FWD": 0}


def generate_players(seed: int = 42) -> pd.DataFrame:
    """Create the latent player pool. Ability drives price and output."""
    rng = np.random.default_rng(seed)
    team_attack = dict(zip(TEAMS, rng.normal(0, 0.35, len(TEAMS)).round(3)))
    team_defence = dict(zip(TEAMS, rng.normal(0, 0.35, len(TEAMS)).round(3)))
    used_names: set[str] = set()
    rows = []
    player_id = 1
    for team in TEAMS:
        for position, count in SQUAD_SHAPE.items():
            # Sorted ability gives each club clear starters and bench options.
            abilities = np.sort(rng.normal(0, 1, count))[::-1]
            abilities = abilities + 0.35 * team_attack[team]
            for rank, ability in enumerate(abilities):
                while True:
                    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                    if name not in used_names:
                        used_names.add(name)
                        break
                low, high = PRICE_BANDS[position]
                price = low + (high - low) * (1 / (1 + np.exp(-ability))) ** 3
                price = float(np.clip(round(price * 10) / 10, low, high))
                # Realistic depth charts: a second goalkeeper almost never
                # plays, while the fifth defender or midfielder rotates in.
                depth = {
                    "GK": [0.95, 0.07, 0.02],
                    "DEF": [0.95, 0.93, 0.90, 0.85, 0.65, 0.40, 0.20, 0.08],
                    "MID": [0.95, 0.93, 0.90, 0.86, 0.70, 0.45, 0.22, 0.10],
                    "FWD": [0.95, 0.88, 0.55, 0.25],
                }[position][rank]
                start_prob = float(np.clip(depth + rng.normal(0, 0.03), 0.01, 0.98))
                rows.append({
                    "player_id": player_id,
                    "name": name,
                    "team": team,
                    "position": position,
                    "price": price,
                    "ability": round(float(ability), 3),
                    "start_probability": round(start_prob, 3),
                    "team_attack": float(team_attack[team]),
                    "team_defence": float(team_defence[team]),
                    "squad_rank": rank + 1,
                })
                player_id += 1
    return pd.DataFrame(rows)


def _simulate_week(player: pd.Series, opponent_strength: float, is_home: bool,
                   fixture_difficulty: int, rng: np.random.Generator) -> dict:
    position = player["position"]
    played = rng.random() < player["start_probability"]
    minutes = int(rng.integers(55, 91)) if played else int(rng.choice([0, 0, 0, 12, 25]))
    if minutes == 0:
        return {"minutes": 0, "goals": 0, "assists": 0, "clean_sheet": 0,
                "saves": 0, "bonus": 0, "xg": 0.0, "xa": 0.0, "points": 0}

    attack_edge = player["ability"] * 0.35 + player["team_attack"] - opponent_strength
    attack_edge += 0.18 if is_home else -0.10
    attack_edge -= 0.16 * (fixture_difficulty - 3)
    minute_share = minutes / 90.0

    goal_rate = {"GK": 0.002, "DEF": 0.05, "MID": 0.17, "FWD": 0.38}[position]
    assist_rate = {"GK": 0.01, "DEF": 0.08, "MID": 0.20, "FWD": 0.18}[position]
    xg = max(0.0, rng.normal(goal_rate * np.exp(attack_edge), 0.08)) * minute_share
    xa = max(0.0, rng.normal(assist_rate * np.exp(attack_edge * 0.8), 0.07)) * minute_share
    goals = int(rng.poisson(max(xg, 0.001)))
    assists = int(rng.poisson(max(xa, 0.001)))

    clean_prob = 1 / (1 + np.exp(-(-0.85 + player["team_defence"] - opponent_strength
                                   + (0.25 if is_home else 0) - 0.22 * (fixture_difficulty - 3))))
    clean_sheet = int(minutes >= 60 and rng.random() < clean_prob)
    saves = int(rng.poisson(2.4 * minute_share)) if position == "GK" else 0
    bonus = int(rng.choice([0, 0, 0, 1, 2, 3],
                           p=[0.62, 0.10, 0.08, 0.10, 0.06, 0.04])) if (goals or assists or clean_sheet) else 0

    points = (2 if minutes >= 60 else 1)
    points += goals * GOAL_POINTS[position] + assists * 3
    points += clean_sheet * CLEAN_SHEET_POINTS[position]
    points += saves // 3 + bonus
    if position in {"GK", "DEF"} and not clean_sheet and rng.random() < 0.35:
        points -= 1  # conceded two or more
    return {"minutes": minutes, "goals": goals, "assists": assists,
            "clean_sheet": clean_sheet, "saves": saves, "bonus": bonus,
            "xg": round(float(xg), 3), "xa": round(float(xa), 3),
            "points": int(max(points, 0))}


def generate_gameweeks(players: pd.DataFrame, seed: int = 42,
                       n_weeks: int = 20) -> pd.DataFrame:
    """Simulate weekly rows with features known before each match.

    Form, minutes and expected goal involvement features use only earlier
    weeks, so the prediction task has no look ahead leakage.
    """
    rng = np.random.default_rng(seed + 1)
    team_strength = players.groupby("team")[["team_attack", "team_defence"]].first()
    history: dict[int, list[dict]] = {int(pid): [] for pid in players["player_id"]}
    rows = []
    for week in range(1, n_weeks + 1):
        opponents = list(TEAMS)
        rng.shuffle(opponents)
        fixture = {}
        for i in range(0, len(TEAMS), 2):
            home, away = opponents[i], opponents[i + 1]
            fixture[home] = (away, True)
            fixture[away] = (home, False)
        for player in players.itertuples(index=False):
            opponent, is_home = fixture[player.team]
            opp_attack = float(team_strength.loc[opponent, "team_attack"])
            opp_defence = float(team_strength.loc[opponent, "team_defence"])
            difficulty = int(np.clip(round(3 + 2.2 * opp_defence + 1.2 * opp_attack
                                           + (0 if is_home else 0.4)), 1, 5))
            past = history[player.player_id]
            last3 = past[-3:]
            result = _simulate_week(pd.Series(player._asdict()), opp_defence,
                                    is_home, difficulty, rng)
            rows.append({
                "player_id": player.player_id, "name": player.name,
                "team": player.team, "position": player.position,
                "price": player.price, "gameweek": week,
                "opponent": opponent, "is_home": int(is_home),
                "fixture_difficulty": difficulty,
                "form_last3": round(float(np.mean([r["points"] for r in last3])), 3) if last3 else 2.0,
                "minutes_last3": round(float(np.mean([r["minutes"] for r in last3])), 1) if last3 else 60.0,
                "xgi_last3": round(float(np.mean([r["xg"] + r["xa"] for r in last3])), 3) if last3 else 0.25,
                "points_to_date": int(sum(r["points"] for r in past)),
                "team_attack": player.team_attack,
                "team_defence": player.team_defence,
                "opponent_attack": opp_attack,
                "opponent_defence": opp_defence,
                "start_probability": player.start_probability,
                **result,
            })
            history[player.player_id].append(result)
    return pd.DataFrame(rows)


def build_snapshot(players: pd.DataFrame, gameweeks: pd.DataFrame,
                   seed: int = 42) -> pd.DataFrame:
    """Aggregate the simulated season and add next fixture information."""
    rng = np.random.default_rng(seed + 2)
    agg = gameweeks.groupby("player_id").agg(
        total_points=("points", "sum"), minutes=("minutes", "sum"),
        goals=("goals", "sum"), assists=("assists", "sum"),
        clean_sheets=("clean_sheet", "sum"), saves=("saves", "sum"),
        bonus=("bonus", "sum"), xg=("xg", "sum"), xa=("xa", "sum"),
    ).reset_index()
    recent = (gameweeks[gameweeks["gameweek"] > gameweeks["gameweek"].max() - 5]
              .groupby("player_id")["points"].mean().rename("form").reset_index())
    snapshot = players.merge(agg, on="player_id").merge(recent, on="player_id")
    # Forwards earn no clean sheet points, so the snapshot reports none.
    snapshot.loc[snapshot["position"] == "FWD", "clean_sheets"] = 0
    snapshot["xgi"] = (snapshot["xg"] + snapshot["xa"]).round(2)
    snapshot["points_per_million"] = (snapshot["total_points"] / snapshot["price"]).round(2)
    snapshot["points_per_90"] = np.where(
        snapshot["minutes"] > 0,
        (snapshot["total_points"] * 90 / snapshot["minutes"].clip(lower=1)).round(2), 0.0)
    # Next five fixture difficulties share a team level base, as in real FPL.
    team_base = {team: rng.normal(3, 0.7) for team in TEAMS}
    snapshot["fixture_difficulty_next5"] = snapshot["team"].map(
        lambda t: round(float(np.clip(team_base[t] + rng.normal(0, 0.15), 1, 5)), 2))
    snapshot["next_fixture_difficulty"] = snapshot["fixture_difficulty_next5"].round().clip(1, 5).astype(int)
    snapshot["next_is_home"] = rng.integers(0, 2, len(snapshot))
    ownership = 100 / (1 + np.exp(-(snapshot["total_points"] - 105) / 40))
    snapshot["ownership_percent"] = np.clip(
        ownership + rng.normal(0, 1.5, len(snapshot)), 0.1, 72).round(1)
    snapshot["ict_index"] = (
        snapshot["xgi"] * 18 + snapshot["bonus"] * 4 + snapshot["form"] * 9
        + rng.normal(0, 6, len(snapshot))).clip(lower=0).round(1)
    return snapshot.sort_values("total_points", ascending=False).reset_index(drop=True)


def generate_all(seed: int = 42, n_weeks: int = 20):
    """Return players, weekly panel and the aggregated snapshot."""
    players = generate_players(seed)
    gameweeks = generate_gameweeks(players, seed=seed, n_weeks=n_weeks)
    snapshot = build_snapshot(players, gameweeks, seed=seed)
    return players, gameweeks, snapshot
