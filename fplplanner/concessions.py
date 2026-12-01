"""Goals conceded down a side, entered from a scoreline.

``left`` is the conceding team's left, the channel their left back defends.
A right winger attacks that side. The file is plain JSON so it can be edited
by hand.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SIDES = {"l": "left", "left": "left", "c": "center", "center": "center", "centre": "center",
         "m": "center", "middle": "center", "r": "right", "right": "right"}
SCORE_RE = re.compile(r"^(.+?)\s+(\d+)\s*[-–—]\s*(\d+)\s+(.+)$")


def parse_scoreline(text: str) -> tuple[str, int, int, str]:
    m = SCORE_RE.match(text.strip())
    if not m:
        raise ValueError(f"Could not read a scoreline: {text!r}. Use 'Hull City 2-0 Brighton'.")
    home, hs, aws, away = m.group(1).strip(), int(m.group(2)), int(m.group(3)), m.group(4).strip()
    if not home or not away:
        raise ValueError(f"Could not read both teams in: {text!r}")
    return home, hs, aws, away


def goal_rows(home: str, home_goals: int, away_goals: int, away: str) -> list[dict]:
    """One row per goal. The side is filled in afterwards."""
    rows = [{"scorer_team": home, "conceded_by": away, "side": None} for _ in range(home_goals)]
    rows += [{"scorer_team": away, "conceded_by": home, "side": None} for _ in range(away_goals)]
    return rows


def normalise_side(text: str) -> str:
    key = text.strip().lower()
    if key not in SIDES:
        raise ValueError(f"Side must be left, center, or right, not {text!r}.")
    return SIDES[key]


def load_log(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"matches": []}
    data = json.loads(path.read_text())
    data.setdefault("matches", [])
    return data


def save_log(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def record_match(path: Path, scoreline: str, sides: list[str], when: datetime | None = None) -> dict:
    home, hs, aws, away = parse_scoreline(scoreline)
    rows = goal_rows(home, hs, aws, away)
    if len(sides) != len(rows):
        raise ValueError(f"{home} {hs}-{aws} {away} has {len(rows)} goals, got {len(sides)} sides.")
    for row, side in zip(rows, sides):
        row["side"] = normalise_side(side)
    when = when or datetime.now(timezone.utc)
    match = {"recorded": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "home": home, "away": away,
             "home_goals": hs, "away_goals": aws, "goals": rows}
    data = load_log(path)
    day = match["recorded"][:10]
    data["matches"] = [m for m in data["matches"]
                       if not (m["home"] == home and m["away"] == away and m["recorded"][:10] == day)]
    data["matches"].append(match)
    save_log(path, data)
    return match


def conceded_summary(data: dict) -> list[tuple[str, Counter]]:
    totals: dict[str, Counter] = {}
    for match in data.get("matches", []):
        for goal in match.get("goals", []):
            team = goal["conceded_by"]
            side = "center" if goal["side"] == "middle" else goal["side"]
            totals.setdefault(team, Counter())[side] += 1
    return sorted(totals.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))


def format_summary(data: dict) -> str:
    rows = conceded_summary(data)
    if not rows:
        return "No goals recorded yet."
    lines = []
    for team, counts in rows:
        n = sum(counts.values())
        parts = [f"{side} {counts[side]}" for side in ("left", "center", "right") if counts[side]]
        lines.append(f"{team}: {n} conceded ({', '.join(parts)})")
    return "\n".join(lines)
