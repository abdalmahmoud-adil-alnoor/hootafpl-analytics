#!/usr/bin/env python3
"""Command line entry point for the HootaFPL style analytics project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from hootafpl.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run synthetic Fantasy Premier League analytics, "
                    "expected points prediction and optimal squad selection.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the synthetic data (default 42)")
    parser.add_argument("--budget", type=float, default=100.0,
                        help="Squad budget in millions (default 100.0)")
    parser.add_argument("--output-root", type=Path, default=None,
                        help="Folder that receives data, outputs and assets")
    parser.add_argument("--no-charts", action="store_true",
                        help="Skip chart generation")
    args = parser.parse_args()

    result = run_pipeline(seed=args.seed, budget=args.budget,
                          root=args.output_root, make_charts=not args.no_charts)
    summary = result["summary"]
    squad = summary["squad"]
    print("HootaFPL style analytics on fully synthetic seeded data")
    print(f"Players {summary['players']} across {summary['teams']} teams, "
          f"{summary['player_gameweek_rows']:,} player gameweek rows")
    print(f"Best model: {summary['best_model']}")
    for name, metrics in summary["metrics"].items():
        print(f"  {name}: MAE {metrics['mae']:.4f}, RMSE {metrics['rmse']:.4f}, "
              f"R squared {metrics['r2']:.4f}")
    print("\nTop ten by composite rank")
    columns = ["rank", "name", "team", "position", "price", "expected_points",
               "value_score", "composite_score"]
    print(result["ranked"][columns].head(10).to_string(index=False))
    print("\nCaptain picks")
    print(result["captains"].to_string(index=False))
    print(f"\nOptimal squad: formation {squad['formation']}, cost {squad['cost']:.1f}m "
          f"of {squad['budget']:.1f}m, expected "
          f"{squad['total_expected_points_with_captain']:.2f} points with captain "
          f"{squad['captain']}")
    print(result["squad"][["name", "team", "position", "price", "expected_points",
                            "is_starter", "is_captain"]].to_string(index=False))
    print(f"\nAll squad constraints passed: {squad['all_passed']}")
    print(f"Objective gain over the greedy baseline: "
          f"{summary['objective_gain_over_greedy']:.3f}")
    if result["chart_paths"]:
        print("Charts written:")
        for path in result["chart_paths"]:
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
