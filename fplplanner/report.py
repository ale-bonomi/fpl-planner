"""Human-readable output."""
from __future__ import annotations

import pandas as pd

from .chips import ChipCalendar
from .config import CHIP_NAMES
from .data import GameData
from .lineup import WeekXI, suggest_lineup
from .optimizer import Plan
from .projections import Projections
from .team_strength import TeamRatings, difficulty, fixture_edge


def _n(data: GameData, pid: int) -> str:
    r = data.players.loc[pid]
    short = data.teams.loc[r["team"], "short_name"] if "short_name" in data.teams else r["team"]
    return f"{r['web_name']} ({short} {r['pos']} £{r['price']:.1f})"


def fixture_difficulty_table(data: GameData, ratings: TeamRatings, gws: list[int]) -> str:
    """Our 1–5 mark for each remaining fixture. 1 is easiest, 5 is hardest.

    The mark comes from expected goals for minus expected goals against, after
    the last six results have been allowed to move each team's rating. FPL's
    own mark is shown when the feed includes it.
    """
    short = data.teams["short_name"] if "short_name" in data.teams.columns else data.teams.index.astype(str)
    has_fpl = "team_h_difficulty" in data.fixtures.columns
    lines = ["Difficulty is 1 (easiest) to 5 (hardest), from recent form. FPL's mark is in parentheses.", ""]
    fx = data.fixtures[data.fixtures["event"].isin(gws)].sort_values(["event", "id"] if "id" in data.fixtures.columns else ["event"])
    current = None
    for _, f in fx.iterrows():
        gw = int(f["event"])
        if gw != current:
            if current is not None:
                lines.append("")
            lines.append(f"GW{gw}")
            current = gw
        for team, opp, at_home, fpl_col in (
            (f["team_h"], f["team_a"], True, "team_h_difficulty"),
            (f["team_a"], f["team_h"], False, "team_a_difficulty"),
        ):
            mark = difficulty(fixture_edge(ratings, int(team), int(opp), at_home))
            venue = "H" if at_home else "A"
            fpl = ""
            if has_fpl and pd.notna(f[fpl_col]):
                fpl = f"  (FPL {int(f[fpl_col])})"
            lines.append(f"  {short[team]} ({venue}) vs {short[opp]:<4} {mark}{fpl}")
    return "\n".join(lines)


def projections_table(data: GameData, proj: Projections, top: int = 30, pos: str | None = None,
                      max_price: float | None = None, horizon: int = 6) -> str:
    gws = list(proj.ev.columns[:horizon])
    df = proj.detail[["name", "pos", "price", "xmins", "xG", "xA", "xpts"]].copy()
    df["team"] = data.players["team"].map(data.teams["short_name"]) if "short_name" in data.teams else data.players["team"]
    for g in gws:
        df[f"GW{g}"] = proj.ev[g]
    df[f"next{len(gws)}"] = proj.ev[gws].sum(axis=1)
    if pos:
        df = df[df["pos"] == pos.upper()]
    if max_price:
        df = df[df["price"] <= max_price]
    df = df.sort_values(f"next{len(gws)}", ascending=False).head(top)
    cols = ["name", "team", "pos", "price", "xmins"] + [f"GW{g}" for g in gws] + [f"next{len(gws)}"]
    return df[cols].round(2).to_string(index=False)


def week_sheet(data: GameData, proj: Projections, squad: list[int], gw: int) -> WeekXI:
    """XI and bench for one gameweek, using the lineup rule the backtest kept."""
    ev = proj.ev[gw] if gw in proj.ev.columns else proj.ev.iloc[:, 0] * 0
    p_play = pd.Series(1.0, index=ev.index)
    return suggest_lineup(data.players, squad, ev, p_play)


def format_sheet(data: GameData, sheet: WeekXI, chip: str | None = None) -> list[str]:
    """Who to play, in bench order, and who comes on if one starter misses."""
    d, m, f = (int(x) for x in sheet.formation.split("-"))
    gk, *out = sheet.lineup
    defs, mids, fwds = out[:d], out[d:d + m], out[d + m:]
    lines = [f"  {sheet.formation}  Captain: {_n(data, sheet.captain)}   Vice: {_n(data, sheet.vice)}"]
    lines.append("  XI: " + " | ".join([
        data.name(gk),
        ", ".join(data.name(p) for p in defs),
        ", ".join(data.name(p) for p in mids),
        ", ".join(data.name(p) for p in fwds),
    ]))
    bench_gk, *rest = sheet.bench
    slots = [f"{data.name(bench_gk)} (GK)"]
    slots += [f"{i} {data.name(pid)} ({data.players.loc[pid, 'pos']})" for i, pid in enumerate(rest, 1)]
    lines.append("  Bench: " + "; ".join(slots))
    grouped: dict[int | None, list[int]] = {}
    for starter, sub in sheet.covers.items():
        grouped.setdefault(sub, []).append(starter)
    parts = []
    for sub, starters in grouped.items():
        names = ", ".join(data.name(s) for s in starters)
        parts.append(f"{names} -> {data.name(sub) if sub is not None else 'no substitute'}")
    lines.append("  If they don't play: " + "; ".join(parts))
    if chip == "bboost":
        lines.append("  Bench Boost: every player scores, so this split does not change the points.")
    return lines


def plan_report(data: GameData, plan: Plan, proj: Projections, squad: list[int]) -> str:
    if not plan.gws:
        return f"Optimizer failed: {plan.status}"
    out = []
    g0 = plan.gws[0]
    sheet0 = week_sheet(data, proj, g0.squad, g0.gw)
    out.append(f"=== GW{g0.gw}: what to do now ===")
    if g0.chip:
        out.append(f"PLAY CHIP: {CHIP_NAMES[g0.chip]}")
    if g0.transfers_in:
        for o, i in pair_transfers(data, g0.transfers_out, g0.transfers_in):
            gain = proj.ev.loc[i, plan_gws(plan)].sum() - proj.ev.loc[o, plan_gws(plan)].sum()
            out.append(f"  OUT {_n(data, o)}  ->  IN {_n(data, i)}   ({gain:+.1f} xPts over horizon)")
        if g0.hits:
            out.append(f"  Hits: {g0.hits} (-{4 * g0.hits} pts)")
    else:
        out.append(f"  No transfer: roll the free transfer ({g0.free_transfers} available -> "
                   f"{min(5, g0.free_transfers + 1)} next week)")
    out.extend(format_sheet(data, sheet0, g0.chip))
    out.append(f"  Bank after transfers: £{g0.bank:.1f}m   Expected points: {g0.xpts:.1f}")
    out.append("")
    out.append("=== Rolling plan (re-run every week; later weeks are provisional) ===")
    for g in plan.gws:
        chip = f" [{CHIP_NAMES[g.chip]}]" if g.chip else ""
        tr = ", ".join(f"{data.name(o)} -> {data.name(i)}"
                       for o, i in pair_transfers(data, g.transfers_out, g.transfers_in)) or "roll"
        sheet = sheet0 if g is g0 else week_sheet(data, proj, g.squad, g.gw)
        out.append(f"  GW{g.gw}{chip}: FT {g.free_transfers}, {tr}"
                   f"{f' ({g.hits} hit)' if g.hits else ''} | C: {data.name(sheet.captain)} | xPts {g.xpts:.1f}")
        out.extend(format_sheet(data, sheet, g.chip))
    total = sum(g.xpts for g in plan.gws)
    out.append(f"  Horizon total: {total:.1f} xPts (no-transfer baseline: {plan.baseline_xpts:.1f})")
    for n in plan.notes:
        out.append(f"  note: {n}")
    return "\n".join(out)


def pair_transfers(data: GameData, outs: list[int], ins: list[int]) -> list[tuple[int, int]]:
    """Pair each sale with a same-position purchase for display."""
    ins_left = list(ins)
    pairs = []
    for o in sorted(outs, key=lambda p: data.players.loc[p, "element_type"]):
        q = data.players.loc[o, "element_type"]
        match = next((i for i in ins_left if data.players.loc[i, "element_type"] == q), ins_left[0])
        ins_left.remove(match)
        pairs.append((o, match))
    return pairs


def plan_gws(plan: Plan) -> list[int]:
    return [g.gw for g in plan.gws]


def chip_report(cal: ChipCalendar) -> str:
    out = ["=== Season chip calendar (long-term) ==="]
    t = cal.table.copy()
    t.index = [f"GW{g}" for g in t.index]
    out.append(t[["doubles", "blanks", "tc_player", "tc_gain", "bb_gain", "bb_gain_after_wc",
                  "fh_gain", "wc_gain"]].to_string())
    out.append("")
    out.append("Suggested chip timing:")
    if not cal.plan:
        out.append("  (no chips left)")
    for key, gw in sorted(cal.plan.items(), key=lambda kv: kv[1]):
        chip, window = key.split("@")
        out.append(f"  {CHIP_NAMES[chip]:<15} GW{gw}   (window GW{window})")
    for n in cal.notes:
        out.append(f"  ! {n}")
    return "\n".join(out)


def plan_to_dict(data: GameData, plan: Plan, proj: Projections | None = None) -> dict:
    sheets = {}
    if proj is not None:
        sheets = {g.gw: week_sheet(data, proj, g.squad, g.gw) for g in plan.gws}
    gameweeks = []
    for g in plan.gws:
        sheet = sheets.get(g.gw)
        lineup = sheet.lineup if sheet else g.lineup
        bench = sheet.bench if sheet else g.bench
        captain = sheet.captain if sheet else g.captain
        vice = sheet.vice if sheet else g.vice
        row = {"gw": g.gw, "chip": g.chip, "free_transfers": g.free_transfers, "hits": g.hits,
               "bank": g.bank, "xpts": g.xpts,
               "transfers": [{"out": data.name(o), "out_id": o, "in": data.name(i), "in_id": i}
                             for o, i in pair_transfers(data, g.transfers_out, g.transfers_in)],
               "captain": data.name(captain), "vice": data.name(vice),
               "lineup": [data.name(p) for p in lineup], "bench": [data.name(p) for p in bench]}
        if sheet:
            row["formation"] = sheet.formation
            row["covers"] = [{"starter": data.name(s), "sub": data.name(sub) if sub else None}
                             for s, sub in sheet.covers.items()]
        gameweeks.append(row)
    return {"status": plan.status, "objective": plan.objective, "gameweeks": gameweeks}
