"""Expected points prediction with a time based train and test split."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    "price", "form_last3", "minutes_last3", "xgi_last3", "points_to_date",
    "fixture_difficulty", "is_home", "team_attack", "team_defence",
    "opponent_attack", "opponent_defence", "start_probability",
]
CATEGORICAL = ["position"]


def _pipeline(model) -> Pipeline:
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def _metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def train_models(gameweeks: pd.DataFrame, test_from_week: int = 16,
                 seed: int = 42) -> dict:
    """Train three models on earlier weeks and score them on later weeks."""
    train = gameweeks[gameweeks["gameweek"] < test_from_week]
    test = gameweeks[gameweeks["gameweek"] >= test_from_week].copy()
    if train.empty or test.empty:
        raise ValueError("Both train and test weeks are required")
    candidates = {
        "Ridge regression": _pipeline(Ridge(alpha=1.0)),
        "Random forest": _pipeline(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=4, n_jobs=-1, random_state=seed)),
        "Gradient boosting": _pipeline(HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)),
    }
    results = {}
    for name, model in candidates.items():
        model.fit(train[FEATURES + CATEGORICAL], train["points"])
        pred = np.clip(model.predict(test[FEATURES + CATEGORICAL]), 0, None)
        results[name] = {"model": model, "metrics": _metrics(test["points"], pred),
                         "predictions": pred}
    baseline_pred = np.full(len(test), train["points"].mean())
    form_pred = test["form_last3"].to_numpy(dtype=float)
    results["Train mean baseline"] = {
        "model": None, "metrics": _metrics(test["points"], baseline_pred),
        "predictions": baseline_pred}
    results["Form baseline"] = {
        "model": None, "metrics": _metrics(test["points"], form_pred),
        "predictions": form_pred}
    # Selection uses RMSE rather than MAE, because a model that badly
    # misses the occasional haul is costly for captaincy decisions even
    # when its typical error looks slightly better.
    best_name = min((n for n in candidates),
                    key=lambda n: results[n]["metrics"]["rmse"])
    test["predicted_points"] = results[best_name]["predictions"].round(3)
    return {"results": results, "best_model_name": best_name,
            "best_model": results[best_name]["model"], "test": test,
            "train_rows": len(train), "test_rows": len(test),
            "test_from_week": test_from_week}


def predict_next(snapshot: pd.DataFrame, gameweeks: pd.DataFrame, model) -> pd.DataFrame:
    """Predict next gameweek points for every player in the snapshot."""
    last_week = gameweeks["gameweek"].max()
    recent = gameweeks[gameweeks["gameweek"] > last_week - 3]
    recent_agg = recent.groupby("player_id").agg(
        form_last3=("points", "mean"), minutes_last3=("minutes", "mean")).reset_index()
    recent_agg["xgi_last3"] = (recent.assign(xgi=recent["xg"] + recent["xa"])
                               .groupby("player_id")["xgi"].mean().to_numpy())
    frame = snapshot.merge(recent_agg, on="player_id", how="left")
    frame["points_to_date"] = frame["total_points"]
    frame["fixture_difficulty"] = frame["next_fixture_difficulty"]
    frame["is_home"] = frame["next_is_home"]
    frame["opponent_attack"] = frame["fixture_difficulty_next5"] - 3
    frame["opponent_defence"] = frame["fixture_difficulty_next5"] - 3
    frame["expected_points"] = np.clip(
        model.predict(frame[FEATURES + CATEGORICAL]), 0, None).round(3)
    # A mild fixture run adjustment for the five week view used in ranking.
    frame["expected_points_next5"] = (
        frame["expected_points"] * 5
        * (1 + 0.06 * (3 - frame["fixture_difficulty_next5"]))).round(2)
    return frame
