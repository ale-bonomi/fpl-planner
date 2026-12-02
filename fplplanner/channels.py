"""Shot-side matchups for the next few gameweeks.

A player shoots from the left or the right when that side of his open-play
xG sits outside the width of the goal. His left attacks the opponent's right
back, and his right attacks their left back. The report keeps the players you
own, then players you do not own who meet two or more open flanks.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .data import GameData
from .roles import _fold

SUMMARY_PATH = Path(__file__).resolve().parents[1] / "data" / "epl_shot_zones_summary_2026_27.json"

# FPL short names that differ from the shot-map abbreviations.
TO_SHOT_TEAM = {"MCI": "MNC", "MUN": "MAN"}

MIN_SIDE = 0.8
TARGET_SIDE = 1.0


@dataclass
class Profile:
    name: str
    team: str
    left: float
    right: float

    def sides(self, minimum: float) -> dict[str, float]:
        """Shooter side -> xG, for sides with enough volume to trust."""
        out = {}
        if self.left >= minimum:
            out["left"] = self.left
        if self.right >= minimum:
            out["right"] = self.right
        return out


@dataclass
class Week:
    gw: int
    opponent: str
    home: bool
    channel: str          # left back or right back
    conceded: float
    open: bool = False

    @property
    def venue(self) -> str:
        return "H" if self.home else "A"


@dataclass
class Outlook:
    player_id: int
    name: str
    team: str
    pos: str
    price: float
    sides: dict[str, float]
    weeks: list[Week] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(w.conceded for w in self.weeks)

    @property
    def open_weeks(self) -> int:
        return sum(1 for w in self.weeks if w.open)


def load_summary(path: Path | str = SUMMARY_PATH) -> dict:
    return json.loads(Path(path).read_text())


def shot_team(short_name: str) -> str:
    return TO_SHOT_TEAM.get(short_name, short_name)


def typical_flank(summary: dict) -> float:
    """Median xG a team has conceded down one full-back channel."""
    vals = []
    for row in summary["defense"].values():
        vals.extend((float(row["left"]), float(row["right"])))
    vals.sort()
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2


def _last(text: str) -> str:
    parts = _fold(text).split()
    return parts[-1] if parts else ""


def match_profiles(players: pd.DataFrame, teams: pd.DataFrame, summary: dict) -> dict[int, Profile]:
    """FPL player id -> shot profile, matched within his club."""
    by_team: dict[str, list[dict]] = {}
    for code, rows in summary.get("players", {}).items():
        by_team[code] = list(rows)
    found: dict[int, Profile] = {}
    claimed: set[tuple[str, str]] = set()
    for pid, row in players.iterrows():
        short = str(teams.loc[int(row["team"]), "short_name"])
        code = shot_team(short)
        web = _last(str(row["web_name"]))
        second = _last(str(row.get("second_name", "")))
        first = _fold(str(row.get("first_name", ""))).split()
        hits = []
        for shot in by_team.get(code, []):
            key = (code, shot["player"])
            if key in claimed:
                continue
            tokens = _fold(shot["player"]).split()
            if not tokens:
                continue
            last = tokens[-1]
            if web == last or (second and second == last and (not tokens[:-1] or first == tokens[:-1] or first[:1] == tokens[:1])):
                hits.append(shot)
        if len({s["player"] for s in hits}) != 1:
            continue
        shot = hits[0]
        claimed.add((code, shot["player"]))
        found[int(pid)] = Profile(shot["player"], code, float(shot["left"]), float(shot["right"]))
    return found


def _channel(shooter_side: str) -> str:
    return "right back" if shooter_side == "left" else "left back"


def _conceded_key(shooter_side: str) -> str:
    return "right" if shooter_side == "left" else "left"


def weeks_for(profile: Profile, fixtures: list[tuple[int, str, bool]], defense: dict,
              minimum: float, typical: float) -> list[Week]:
    """One row per fixture. The side is the full back this player can actually attack."""
    sides = profile.sides(minimum)
    if not sides:
        return []
    out = []
    for gw, opponent, home in fixtures:
        row = defense.get(opponent)
        if row is None:
            continue
        best_side = max(sides, key=lambda s: float(row[_conceded_key(s)]))
        conceded = float(row[_conceded_key(best_side)])
        out.append(Week(gw, opponent, home, _channel(best_side), conceded, conceded >= typical))
    return out


def coming_fixtures(data: GameData, team_id: int, gws: list[int]) -> list[tuple[int, str, bool]]:
    """(gameweek, opponent shot-team code, at home) for one club."""
    fx = data.fixtures
    rows = []
    for gw in gws:
        block = fx[(fx["event"] == gw) & ((fx["team_h"] == team_id) | (fx["team_a"] == team_id))]
        block = block.sort_values("kickoff_time" if "kickoff_time" in block.columns else "id")
        for _, r in block.iterrows():
            home = int(r["team_h"]) == int(team_id)
            opp_id = int(r["team_a"] if home else r["team_h"])
            short = str(data.teams.loc[opp_id, "short_name"])
            rows.append((int(gw), shot_team(short), home))
    return rows


def _display_team(code: str, summary: dict) -> str:
    return summary.get("teams", {}).get(code, code)


_UNAVAILABLE = {
    "d": "Doubtful",
    "i": "Injured",
    "s": "Suspended",
    "u": "Unavailable",
    "n": "Unavailable",
}


def _playing(row) -> bool:
    if str(row.get("status", "a")) not in ("a", ""):
        return False
    chance = row.get("chance_of_playing_next_round")
    return not (pd.notna(chance) and float(chance) < 75)


def _flag(row) -> str | None:
    status = str(row.get("status") or "a")
    if status in _UNAVAILABLE:
        return _UNAVAILABLE[status]
    chance = row.get("chance_of_playing_next_round")
    if pd.notna(chance) and float(chance) < 75:
        return f"{int(float(chance))}% chance of playing"
    return None


def _ends(rows: list[dict], k: int = 3) -> tuple[list[dict], list[dict]]:
    """Highest scores, then the lowest, without listing one matchup in both."""
    ranked = sorted(rows, key=lambda r: (-r["score"], r["name"], r["opponent"]))
    if len(ranked) < 2:
        return ranked, []
    take = min(k, len(ranked) // 2)
    worst = sorted(ranked[-take:], key=lambda r: (r["score"], r["name"], r["opponent"]))
    return ranked[:take], worst


def week_board(data: GameData, summary: dict, owned: list[int], gw: int) -> dict:
    """Best and worst shot-channel matchups for one gameweek.

    A matchup is one player against the full back his shots actually attack.
    The score is the xG that full back has conceded. Owned players stay in
    even when flagged. The league list keeps players who are available.
    """
    profiles = match_profiles(data.players, data.teams, summary)
    typical = typical_flank(summary)
    defense = summary["defense"]
    owned_set = {int(pid) for pid in owned}
    owned_rows: list[dict] = []
    league_rows: list[dict] = []
    for pid in data.players.index:
        profile = profiles.get(int(pid))
        if profile is None or not profile.sides(MIN_SIDE):
            continue
        player = data.players.loc[pid]
        yours = int(pid) in owned_set
        if not yours and not _playing(player):
            continue
        team_id = int(player["team"])
        weeks = weeks_for(profile, coming_fixtures(data, team_id, [gw]), defense, MIN_SIDE, typical)
        short = str(data.teams.loc[team_id, "short_name"])
        for week in weeks:
            row = {
                "id": int(pid),
                "name": str(player["web_name"]),
                "team": short,
                "pos": str(player["pos"]),
                "price": round(float(player["price"]), 1),
                "score": round(float(week.conceded), 1),
                "shoots": _side_text(profile.sides(MIN_SIDE)),
                "yours": yours,
                "opponent": _display_team(week.opponent, summary),
                "venue": week.venue,
                "channel": week.channel,
                "open": bool(week.open),
                "note": None if _playing(player) else _flag(player),
            }
            if yours:
                owned_rows.append(row)
            if _playing(player):
                league_rows.append(row)
    best_owned, worst_owned = _ends(owned_rows)
    best_league, worst_league = _ends(league_rows)
    return {
        "typical": round(typical, 1),
        "from": summary.get("from"),
        "to": summary.get("to"),
        "owned": {"best": best_owned, "worst": worst_owned},
        "league": {"best": best_league, "worst": worst_league},
    }


def build_outlooks(data: GameData, summary: dict, owned: list[int], gws: list[int]) -> tuple[list[Outlook], list[Outlook], float]:
    profiles = match_profiles(data.players, data.teams, summary)
    typical = typical_flank(summary)
    defense = summary["defense"]
    owned_set = set(owned)

    def one(pid: int, minimum: float, available_only: bool) -> Outlook | None:
        profile = profiles.get(pid)
        if profile is None or not profile.sides(minimum):
            return None
        row = data.players.loc[pid]
        if available_only and not _playing(row):
            return None
        team_id = int(row["team"])
        weeks = weeks_for(profile, coming_fixtures(data, team_id, gws), defense, minimum, typical)
        short = str(data.teams.loc[team_id, "short_name"])
        return Outlook(pid, str(row["web_name"]), short, str(row["pos"]), float(row["price"]),
                       profile.sides(minimum), weeks)

    squad = [o for pid in owned if (o := one(pid, MIN_SIDE, False)) is not None]
    squad.sort(key=lambda o: (-o.total, o.name))
    targets = []
    for pid in data.players.index:
        if int(pid) in owned_set:
            continue
        outlook = one(int(pid), TARGET_SIDE, True)
        if outlook is None or outlook.open_weeks < 2:
            continue
        targets.append(outlook)
    targets.sort(key=lambda o: (-o.total, -o.open_weeks, -max(o.sides.values())))
    return squad, targets[:8], typical


def _side_text(sides: dict[str, float]) -> str:
    parts = [f"{side} {xg:.1f}" for side, xg in sorted(sides.items(), key=lambda kv: -kv[1])]
    return ", ".join(parts)


def format_outlooks(summary: dict, squad: list[Outlook], targets: list[Outlook], gws: list[int], typical: float) -> str:
    span = f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}–GW{gws[-1]}"
    lines = [
        f"Shot channels, {span}",
        f"Open-play shots {summary.get('from')} to {summary.get('to')}. "
        f"A flank is open when that full back has conceded at least {typical:.1f} xG, the league median.",
        "Your left-sided shots attack their right back.",
        "",
        "Your players",
    ]
    if not squad:
        lines.append("  No one in the squad has a recorded side to his shots.")
    for o in squad:
        lines.append(f"  {o.name} ({o.team} {o.pos} £{o.price:.1f}m)  shoots {_side_text(o.sides)}")
        for w in o.weeks:
            flag = "  open" if w.open else ""
            lines.append(f"    GW{w.gw} {_display_team(w.opponent, summary)} ({w.venue})  {w.channel} {w.conceded:.1f}{flag}")
        lines.append(f"    {o.open_weeks} open week(s), {o.total:.1f} xG conceded on the side he attacks")
    lines.append("")
    lines.append("Transfer targets")
    lines.append("  Players you do not own, with at least 1.0 xG from a side and two open weeks.")
    if not targets:
        lines.append("  None in this window.")
    for o in targets:
        lines.append(f"  {o.name} ({o.team} {o.pos} £{o.price:.1f}m)  shoots {_side_text(o.sides)}")
        for w in o.weeks:
            flag = "  open" if w.open else ""
            lines.append(f"    GW{w.gw} {_display_team(w.opponent, summary)} ({w.venue})  {w.channel} {w.conceded:.1f}{flag}")
        lines.append(f"    {o.open_weeks} open week(s), {o.total:.1f} xG conceded on the side he attacks")
    return "\n".join(lines)
