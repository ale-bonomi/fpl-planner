"""Backtest the matchup forecast against FPL's published expected points.

The official number is the ``xP`` column in the vaastav gameweek files. Weeks
where that column was not captured (every value zero) are left out of the
official comparison. The current projector, refit on earlier gameweeks only,
is reported beside it.

    python scripts/backtest_matchup.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fplplanner.market import closing_lambdas
from fplplanner.matchup_forecast import forecast, scoring_for_past_season

CACHE = Path.home() / ".cache" / "fpl-planner" / "backtest"
FIRST_GW = 6
SEASONS = {
    "2024/25": (
        "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2024-25/gws/merged_gw.csv",
        "https://www.football-data.co.uk/mmz4281/2425/E0.csv",
    ),
    "2025/26": (
        "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2025-26/gws/merged_gw.csv",
        "https://www.football-data.co.uk/mmz4281/2526/E0.csv",
    ),
}


def _download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 1000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "-o", str(path), url], check=True)


def _metrics(frame: pd.DataFrame, column: str) -> dict[str, float]:
    error = frame[column] - frame["actual"]
    return {
        "mae": float(error.abs().mean()),
        "rmse": float((error ** 2).mean() ** 0.5),
        "bias": float(error.mean()),
        "corr": float(frame[column].corr(frame["actual"])),
        "n": float(len(frame)),
    }


def _report(name: str, preds: pd.DataFrame) -> None:
    played = preds[preds["GW"] >= FIRST_GW]
    print(f"\n{name}  (from GW{FIRST_GW}, {len(played)} player-fixtures)")
    print(f"{'':22} {'MAE':>7} {'RMSE':>7} {'bias':>7} {'corr':>7}")
    for label, column, subset in (
        ("matchup", "pred_new", played),
        ("current model", "pred_base", played),
    ):
        stats = _metrics(subset, column)
        print(f"{label:22} {stats['mae']:7.3f} {stats['rmse']:7.3f} {stats['bias']:7.3f} {stats['corr']:7.3f}")
    published = []
    for gw, group in played.groupby("GW"):
        if (group["xp"] == 0).mean() <= 0.8:
            published.append(group)
    if not published:
        print("FPL xP was not captured in any of these gameweeks.")
        return
    official = pd.concat(published)
    weeks = sorted(official["GW"].unique())
    print(f"FPL xP captured in GW {weeks[0]}-{weeks[-1]} ({len(weeks)} weeks, {len(official)} rows)")
    for label, column in (("matchup", "pred_new"), ("current model", "pred_base"), ("FPL xP", "xp")):
        stats = _metrics(official, column)
        print(f"{label:22} {stats['mae']:7.3f} {stats['rmse']:7.3f} {stats['bias']:7.3f} {stats['corr']:7.3f}")
    on_pitch = official[official["minutes"] > 0]
    print(f"same weeks, players who played ({len(on_pitch)} rows)")
    for label, column in (("matchup", "pred_new"), ("current model", "pred_base"), ("FPL xP", "xp")):
        stats = _metrics(on_pitch, column)
        print(f"{label:22} {stats['mae']:7.3f} {stats['rmse']:7.3f} {stats['bias']:7.3f} {stats['corr']:7.3f}")


def main() -> None:
    rules = scoring_for_past_season()
    for season, (players_url, odds_url) in SEASONS.items():
        slug = season.replace("/", "-")
        players_path = CACHE / f"{slug}.csv"
        odds_path = CACHE / f"odds-{slug}.csv"
        _download(players_url, players_path)
        _download(odds_url, odds_path)
        players = pd.read_csv(players_path)
        cached = odds_path.with_suffix(".lambdas.csv")
        if cached.exists():
            market = pd.read_csv(cached)
        else:
            market = closing_lambdas(odds_path)
            market.to_csv(cached, index=False)
        matched = _matched_share(players, market)
        print(f"{season}: matched {matched:.1%} of fixtures to a closing line", flush=True)
        preds = forecast(players, market, rules)
        _report(season, preds)


def _matched_share(players: pd.DataFrame, market: pd.DataFrame) -> float:
    from fplplanner.matchup_forecast import _attach_context
    attached = _attach_context(players, market)
    return float(attached["lam_for"].notna().mean())


if __name__ == "__main__":
    main()
