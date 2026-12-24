"""Chart generation for the analytics report and dashboard preview."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

POSITION_COLOURS = {"GK": "#f2b705", "DEF": "#1f77b4", "MID": "#2ca02c", "FWD": "#d62728"}
INK = "#17202a"


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def top_players_chart(ranked: pd.DataFrame, path: Path) -> Path:
    top = ranked.nlargest(15, "expected_points").sort_values("expected_points")
    value = ranked.nlargest(15, "value_score").sort_values("value_score")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, frame, column, title, xlabel in [
        (axes[0], top, "expected_points", "Highest expected points", "Expected points next gameweek"),
        (axes[1], value, "value_score", "Best value per million", "Expected points per 1.0m"),
    ]:
        colours = [POSITION_COLOURS[p] for p in frame["position"]]
        ax.barh(frame["name"] + " (" + frame["position"] + ")", frame[column], color=colours)
        ax.set_title(title, fontsize=13, fontweight="bold", color=INK)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.25)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for i, (_, row) in enumerate(frame.iterrows()):
            ax.text(row[column] + 0.03, i, f"{row[column]:.2f}  {row['price']:.1f}m",
                    va="center", fontsize=8)
        ax.set_xlim(0, frame[column].max() * 1.28)
    fig.suptitle("HootaFPL style player rankings on synthetic data",
                 fontsize=15, fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, path)


def predicted_vs_actual_chart(test: pd.DataFrame, metrics: dict, model_name: str,
                              path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for position, group in test.groupby("position"):
        jitter = np.random.default_rng(7).normal(0, 0.12, len(group))
        ax.scatter(group["points"] + jitter, group["predicted_points"],
                   s=18, alpha=0.55, label=position, color=POSITION_COLOURS[position])
    limit = max(test["points"].max(), test["predicted_points"].max()) + 1
    ax.plot([0, limit], [0, limit], color=INK, linestyle="--", linewidth=1.2,
            label="Perfect prediction")
    ax.set_xlim(-0.5, limit)
    ax.set_ylim(-0.5, limit)
    ax.set_xlabel("Actual points in held out gameweeks")
    ax.set_ylabel("Predicted points before the gameweek")
    ax.set_title(f"Predicted versus actual points\n{model_name} on held out weeks",
                 fontsize=14, fontweight="bold", color=INK)
    ax.text(0.03, 0.97,
            f"MAE {metrics['mae']:.3f}   RMSE {metrics['rmse']:.3f}   R squared {metrics['r2']:.3f}\n"
            f"{len(test):,} player gameweeks",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#eef4f8", edgecolor="#b9cbd8"))
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def price_value_chart(ranked: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for position, group in ranked.groupby("position"):
        ax.scatter(group["price"], group["expected_points"], s=34, alpha=0.65,
                   label=position, color=POSITION_COLOURS[position])
    labelled = ranked.nlargest(8, "composite_score")
    for _, row in labelled.iterrows():
        ax.annotate(row["name"], (row["price"], row["expected_points"]),
                    fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Price in millions")
    ax.set_ylabel("Expected points next gameweek")
    ax.set_title("Price against expected points", fontsize=14,
                 fontweight="bold", color=INK)
    ax.grid(alpha=0.22)
    ax.legend(title="Position", frameon=False)
    fig.tight_layout()
    return _save(fig, path)


def squad_dashboard_chart(squad: pd.DataFrame, report: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.add_patch(Rectangle((2, 18), 96, 68, facecolor="#1d7a3a", edgecolor="#145c2b", linewidth=2))
    for y in [32, 48, 64, 78]:
        ax.plot([2, 98], [y, y], color="white", alpha=0.35, linewidth=1)
    ax.add_patch(Rectangle((34, 18), 32, 10, fill=False, edgecolor="white", alpha=0.6))
    ax.add_patch(Rectangle((34, 76), 32, 10, fill=False, edgecolor="white", alpha=0.6))
    ax.text(50, 95, "Optimal squad dashboard preview", ha="center", fontsize=17,
            fontweight="bold", color=INK)
    ax.text(50, 91.5,
            f"Formation {report['formation']}   Cost {report['cost']:.1f}m of {report['budget']:.1f}m   "
            f"Expected {report['total_expected_points_with_captain']:.2f} points with captain",
            ha="center", fontsize=11, color="#34495e")
    rows = {"GK": 23, "DEF": 40, "MID": 58, "FWD": 76}
    starters = squad[squad["is_starter"]]
    for position, y in rows.items():
        group = starters[starters["position"] == position]
        xs = np.linspace(14, 86, len(group)) if len(group) > 1 else [50]
        for x, (_, player) in zip(xs, group.iterrows()):
            captain = "  C" if player["is_captain"] else ""
            label = (f"{player['name']}{captain}\n{player['team']}\n"
                     f"{player['expected_points']:.2f} xPts  {player['price']:.1f}m")
            ax.add_patch(FancyBboxPatch(
                (x - 8.5, y - 5.5), 17, 11,
                boxstyle="round,pad=0.4,rounding_size=1.2",
                facecolor="#fff8d6" if player["is_captain"] else "white",
                edgecolor=POSITION_COLOURS[position], linewidth=2))
            ax.text(x, y, label, ha="center", va="center", fontsize=7.4, color=INK)
    bench = squad[~squad["is_starter"]]
    ax.text(50, 14.5, "Bench", ha="center", fontsize=11, fontweight="bold", color=INK)
    xs = np.linspace(16, 84, len(bench))
    for x, (_, player) in zip(xs, bench.iterrows()):
        label = (f"{player['name']}\n{player['position']}  {player['team']}\n"
                 f"{player['expected_points']:.2f} xPts  {player['price']:.1f}m")
        ax.add_patch(FancyBboxPatch(
            (x - 9, 2), 18, 10, boxstyle="round,pad=0.4,rounding_size=1.2",
            facecolor="#eef4f8", edgecolor=POSITION_COLOURS[player["position"]], linewidth=1.6))
        ax.text(x, 7, label, ha="center", va="center", fontsize=7.4, color=INK)
    fig.tight_layout()
    return _save(fig, path)
