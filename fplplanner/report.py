"""Human-readable output."""
from __future__ import annotations

import pandas as pd

from .chips import ChipCalendar
from .config import CHIP_NAMES, MODE_LABELS
from .data import GameData
from .lineup import WeekXI, resolve_xi, suggest_lineup
from .optimizer import Plan, RankedTransfer, best_xi_points
from .projections import Projections
from .rating import TeamRating
from .team_strength import TeamRatings, difficulty, fixture_edge


def _n(data: GameData, pid: int) -> str:
    r = data.players.loc[pid]
    short = data.teams.loc[r["team"], "short_name"] if "short_name" in data.teams else r["team"]
    return f"{r['web_name']} ({short} {r['pos']} £{r['price']:.1f})"


def fixture_difficulty_table(data: GameData, ratings: TeamRatings, gws: list[int]) -> str:
    """Our 1–5 mark for each remaining fixture. 1 is easiest, 5 is hardest.

    The mark comes from expected goals for minus expected goals against. FPL's
    own mark is shown when the feed includes it.
    """
    short = data.teams["short_name"] if "short_name" in data.teams.columns else data.teams.index.astype(str)
    has_fpl = "team_h_difficulty" in data.fixtures.columns
    lines = ["Difficulty is 1 (easiest) to 5 (hardest), from expected goals for minus against. FPL's mark is in parentheses.", ""]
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


def format_ranked_transfers(data: GameData, proj: Projections, ranked: list[RankedTransfer],
                            gw: int, one_week: bool) -> list[str]:
    """Rank lines for single transfers. Each move is judged on the current squad."""
    if not ranked:
        return []
    lines = ["  Best transfers, ranked. Each one is a move on its own:"]
    for move in ranked:
        if one_week:
            when = f"{move.this_week:+.1f} xPts this week"
        else:
            when = f"{move.this_week:+.1f} xPts this week, {move.later:+.1f} later"
        hit = f", after a −{4 * move.hits:g} hit" if move.hits else ""
        fix = _fixture_for(data, proj, move.in_id, gw)
        lines.append(
            f"  {move.rank}. OUT {_n(data, move.out_id)}  ->  IN {_n(data, move.in_id)}"
            f"   ({when}{hit}; {move.net:+.1f} net)  {fix}")
    return lines


def plan_report(data: GameData, plan: Plan, proj: Projections, squad: list[int],
                ranked: list[RankedTransfer] | None = None) -> str:
    if not plan.gws:
        lines = [f"Optimizer failed: {plan.status}"]
        if ranked and len(proj.ev.columns):
            lines.extend(format_ranked_transfers(
                data, proj, ranked, int(proj.ev.columns[0]), len(proj.ev.columns) == 1))
        return "\n".join(lines)
    out = []
    g0 = plan.gws[0]
    span = MODE_LABELS.get(plan.mode, plan.mode)
    if len(plan.gws) == 1:
        out.append(f"=== GW{g0.gw}: what to do now (this gameweek only) ===")
    else:
        out.append(f"=== GW{g0.gw}: what to do now ({span}, {len(plan.gws)} gameweeks) ===")
    ranked_lines = format_ranked_transfers(data, proj, ranked or [], g0.gw, len(plan.gws) == 1)
    if ranked_lines:
        out.extend(ranked_lines)
        out.append("")
    if g0.chip:
        out.append(f"PLAY CHIP: {CHIP_NAMES[g0.chip]}")
    if g0.chip == "freehit":
        out.append("  This squad is picked to score the most points this gameweek. "
                   "Later gameweeks are ignored.")
    deals = None
    if g0.transfers_in:
        if g0.chip == "freehit":
            kept = _kept_squad(g0.squad, g0.transfers_out, g0.transfers_in)
            out.extend(free_hit_moves(
                data, proj, g0.gw, g0.transfers_out, g0.transfers_in, g0.lineup,
                xpts=g0.xpts, kept=kept))
        else:
            lines, deals = _ordinary_moves(data, proj, plan)
            out.extend(lines)
    else:
        out.append(f"  No transfer: roll the free transfer ({g0.free_transfers} available -> "
                   f"{min(5, g0.free_transfers + 1)} next week)")
    out.extend(format_plan_sheet(data, proj, g0))
    out.append(f"  Bank after transfers: £{g0.bank:.1f}m   Expected points: {g0.xpts:.1f}")
    out.append("")
    if len(plan.gws) > 1:
        out.append("=== Rolling plan (re-run every week; later weeks are provisional) ===")
    else:
        out.append("=== Rolling plan (re-run every week) ===")
    for i, g in enumerate(plan.gws):
        chip = f" [{CHIP_NAMES[g.chip]}]" if g.chip else ""
        when = " provisional" if i else ""
        tr = _move_summary(data, proj, g)
        hit = f" ({g.hits} hit)" if g.hits else ""
        out.append(f"  GW{g.gw}{when}{chip}: FT {g.free_transfers}, {tr}{hit}"
                   f" | C: {data.name(g.captain)} | xPts {g.xpts:.1f}")
    if deals is not None:
        out.append(f"  {deals[1]}")
    n = len(plan.gws)
    delta = sum(g.xpts for g in plan.gws) - plan.baseline_xpts
    later = ", including later provisional moves" if n > 1 else ""
    out.append(f"  {delta:+.1f} versus no transfers over {n} week{'s' if n != 1 else ''}{later}.")
    for note in plan.notes:
        out.append(f"  note: {note}")
    return "\n".join(out)


def _week_xp(proj: Projections, pid: int, gw: int) -> float:
    ev = proj.ev
    if gw not in ev.columns or pid not in ev.index:
        return 0.0
    return float(ev.at[pid, gw])


def split_free_hit(data: GameData, proj: Projections, gw: int, outs: list[int], ins: list[int],
                   lineup: list[int]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pair players who actually start. Bench arrivals are not a replacement for anyone.

    A free hit buys several starters and a few cheap players to fill the 15.
    Pairing each sale with the next same-position purchase makes a starter
    look like he was bought to replace Haaland. Starters are paired, best
    with best, within position. Whatever is left was sold to fund that XI.
    """
    playing = set(lineup)
    xi_in = sorted((p for p in ins if p in playing), key=lambda p: -_week_xp(proj, p, gw))
    bench_in = sorted((p for p in ins if p not in playing), key=lambda p: -_week_xp(proj, p, gw))
    left = set(outs)
    pairs = []
    for i in xi_in:
        pos = data.players.loc[i, "element_type"]
        same = [o for o in left if data.players.loc[o, "element_type"] == pos]
        pool = same or list(left)
        if not pool:
            break
        o = max(pool, key=lambda p: _week_xp(proj, p, gw))
        left.remove(o)
        pairs.append((o, i))
    funding = sorted(left, key=lambda p: -_week_xp(proj, p, gw))
    return pairs, funding, bench_in


def free_hit_moves(data: GameData, proj: Projections, gw: int, outs: list[int], ins: list[int],
                   lineup: list[int], xpts: float | None = None,
                   kept: list[int] | None = None) -> list[str]:
    pairs, funding, bench = split_free_hit(data, proj, gw, outs, ins, lineup)
    lines = [f"  OUT {_n(data, o)}  ->  IN {_n(data, i)}" for o, i in pairs]
    if funding:
        sold = ", ".join(f"{data.name(p)} ({_week_xp(proj, p, gw):.1f})" for p in funding)
        lines.append(f"  Sold to fund the XI: {sold}")
    if bench:
        held = ", ".join(f"{data.name(p)} ({_week_xp(proj, p, gw):.1f})" for p in bench)
        lines.append(f"  On the bench, to fill the squad: {held}")
    if xpts is not None and kept:
        base = best_xi_points(proj.ev[gw], data.players, kept)[0]
        gap = float(xpts) - float(base)
        if gap >= 0:
            lines.append(f"  {gap:.1f} more than your current XI this week")
        else:
            lines.append(f"  {abs(gap):.1f} less than your current XI this week")
    return lines


def _kept_squad(squad: list[int], outs: list[int], ins: list[int]) -> list[int]:
    """The 15 you would have kept: free-hit sales, plus anyone not bought."""
    bought = set(ins)
    kept = []
    for pid in list(outs) + [p for p in squad if p not in bought]:
        if pid not in kept:
            kept.append(pid)
    return kept


def _move_parts(data: GameData, proj: Projections, g) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Starter pairs, players sold to fund them, and bench fillers.

    One transfer stays one pair. More than one uses the free-hit split so a
    starter is not shown as a swap for bench fodder.
    """
    if len(g.transfers_in) > 1:
        return split_free_hit(data, proj, g.gw, g.transfers_out, g.transfers_in, g.lineup)
    if not g.transfers_in:
        return [], [], []
    return pair_transfers(data, g.transfers_out, g.transfers_in), [], []


def _move_summary(data: GameData, proj: Projections, g) -> str:
    pairs, funding, bench = _move_parts(data, proj, g)
    if not pairs and not funding and not bench:
        return "roll"
    text = ", ".join(f"{data.name(o)} -> {data.name(i)}" for o, i in pairs) or "no XI change"
    if funding:
        text += " | sold " + ", ".join(data.name(p) for p in funding)
    if bench:
        text += " | bench " + ", ".join(data.name(p) for p in bench)
    return text


def _holding_weeks(plan: Plan, incoming: int, outgoing: int) -> list[int]:
    weeks = []
    for g in plan.gws:
        squad = {int(p) for p in g.squad}
        if incoming in squad and outgoing not in squad:
            weeks.append(g.gw)
    return weeks


def _pair_points(proj: Projections, plan: Plan, outgoing: int, incoming: int) -> tuple[float, float]:
    this_gw = plan.gws[0].gw
    this = 0.0
    later = 0.0
    for gw in _holding_weeks(plan, incoming, outgoing):
        gap = _week_xp(proj, incoming, gw) - _week_xp(proj, outgoing, gw)
        if gw == this_gw:
            this += gap
        else:
            later += gap
    return this, later


def _fixture_for(data: GameData, proj: Projections, pid: int, gw: int) -> str:
    team = data.players.loc[pid, "team"]
    text = proj.fixture_text
    if text is None or gw not in text.columns or team not in text.index:
        return "blank"
    raw = text.at[team, gw]
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or not str(raw).strip():
        return "blank"
    return str(raw).strip()


def _ordinary_moves(data: GameData, proj: Projections, plan: Plan) -> tuple[list[str], tuple[float, str]]:
    """Pair lines for this week's ordinary transfers, and the one hit line.

    The hit is taken off the combined deals once. The second string restates
    that net without printing the hit cost again.
    """
    g0 = plan.gws[0]
    pairs, funding, bench = _move_parts(data, proj, g0)
    lines = []
    this_total = 0.0
    later_total = 0.0
    one_week = len(plan.gws) == 1
    for outgoing, incoming in pairs:
        this, later = _pair_points(proj, plan, outgoing, incoming)
        this_total += this
        later_total += later
        if one_week:
            gain = f"{this:+.1f} xPts this week"
        else:
            gain = f"{this:+.1f} xPts this week, {later:+.1f} later"
        fix = _fixture_for(data, proj, incoming, g0.gw)
        lines.append(f"  OUT {_n(data, outgoing)}  ->  IN {_n(data, incoming)}   ({gain})  {fix}")
    for outgoing in funding:
        for i, g in enumerate(plan.gws):
            if outgoing in set(g.squad):
                continue
            gap = -_week_xp(proj, outgoing, g.gw)
            if i == 0:
                this_total += gap
            else:
                later_total += gap
    for incoming in bench:
        for i, g in enumerate(plan.gws):
            if incoming not in set(g.squad):
                continue
            gap = _week_xp(proj, incoming, g.gw)
            if i == 0:
                this_total += gap
            else:
                later_total += gap
    if funding:
        lines.append("  Sold to fund the XI: " + ", ".join(data.name(p) for p in funding))
    if bench:
        lines.append("  On the bench, to fill the squad: " + ", ".join(data.name(p) for p in bench))
    hold = this_total + later_total
    after = hold - 4 * g0.hits
    if g0.hits:
        lines.append(
            f"  This week's deals while you hold them: {hold:+.1f}, after the −{4 * g0.hits:g} hit: {after:+.1f}")
        restated = f"This week's deals: {hold:+.1f} while you hold them, {after:+.1f} after the hit."
    else:
        lines.append(f"  This week's deals while you hold them: {hold:+.1f}")
        restated = f"This week's deals: {hold:+.1f} while you hold them."
    return lines, (hold, restated)


def _minutes_suffix(proj: Projections, pid: int, gw: int) -> str:
    try:
        minutes = float(proj.xmins.at[pid, gw])
    except (KeyError, TypeError, ValueError):
        return ""
    if pd.isna(minutes) or minutes >= 60:
        return ""
    return f" ~{int(round(minutes))}m"


def _with_minutes(data: GameData, proj: Projections, pid: int, gw: int) -> str:
    return data.name(pid) + _minutes_suffix(proj, pid, gw)


def _ordered_lineup(data: GameData, lineup: list[int]) -> list[int]:
    pos = {int(p): int(data.players.loc[p, "element_type"]) for p in lineup}
    return [p for p in lineup if pos[p] == 1] + [p for p in lineup if pos[p] != 1]


def _cover_map(data: GameData, proj: Projections, g) -> dict[int, int | None]:
    """Who comes on if one starter misses. The printed XI stays the plan's."""
    try:
        ev = proj.ev[g.gw] if g.gw in proj.ev.columns else proj.ev.iloc[:, 0] * 0
        suggested = suggest_lineup(data.players, g.squad, ev, pd.Series(1.0, index=ev.index))
        if set(suggested.lineup) == set(g.lineup):
            return suggested.covers
    except (ValueError, KeyError, IndexError):
        pass
    lineup = _ordered_lineup(data, g.lineup)
    bench = list(g.bench)
    pos = {int(p): int(data.players.loc[p, "element_type"]) for p in lineup + bench}
    covers = {}
    for starter in lineup:
        minutes = {pid: 90.0 for pid in lineup + bench}
        minutes[starter] = 0.0
        resolved = resolve_xi(lineup, bench, minutes, pos)
        entered = [pid for pid in bench if pid in resolved]
        covers[starter] = entered[0] if entered else None
    return covers


def format_plan_sheet(data: GameData, proj: Projections, g) -> list[str]:
    """The plan's XI, bench, captain and vice. Covers use the autosub rule."""
    lineup = _ordered_lineup(data, g.lineup)
    pos = {int(p): int(data.players.loc[p, "element_type"]) for p in lineup}
    defs = [p for p in lineup if pos[p] == 2]
    mids = [p for p in lineup if pos[p] == 3]
    fwds = [p for p in lineup if pos[p] == 4]
    gk = next(p for p in lineup if pos[p] == 1)
    lines = [
        f"  {len(defs)}-{len(mids)}-{len(fwds)}  "
        f"Captain: {_n(data, g.captain)}{_minutes_suffix(proj, g.captain, g.gw)}   "
        f"Vice: {_n(data, g.vice)}{_minutes_suffix(proj, g.vice, g.gw)}"
    ]
    lines.append("  XI: " + " | ".join([
        _with_minutes(data, proj, gk, g.gw),
        ", ".join(_with_minutes(data, proj, p, g.gw) for p in defs),
        ", ".join(_with_minutes(data, proj, p, g.gw) for p in mids),
        ", ".join(_with_minutes(data, proj, p, g.gw) for p in fwds),
    ]))
    bench = list(g.bench)
    slots = [f"{_with_minutes(data, proj, bench[0], g.gw)} (GK)"] if bench else []
    slots += [
        f"{i} {_with_minutes(data, proj, pid, g.gw)} ({data.players.loc[pid, 'pos']})"
        for i, pid in enumerate(bench[1:], 1)
    ]
    lines.append("  Bench: " + "; ".join(slots))
    grouped: dict[int | None, list[int]] = {}
    for starter, sub in _cover_map(data, proj, g).items():
        grouped.setdefault(sub, []).append(starter)
    parts = []
    for sub, starters in grouped.items():
        names = ", ".join(data.name(s) for s in starters)
        parts.append(f"{names} -> {data.name(sub) if sub is not None else 'no substitute'}")
    lines.append("  If they don't play: " + "; ".join(parts))
    if g.chip == "bboost":
        lines.append("  Bench Boost: every player scores, so this split does not change the points.")
    return lines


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


def plan_to_dict(data: GameData, plan: Plan, proj: Projections | None = None,
                 ranked: list[RankedTransfer] | None = None) -> dict:
    gameweeks = []
    for g in plan.gws:
        if proj is not None and (len(g.transfers_in) > 1 or g.chip == "freehit"):
            pairs, funding, bench_in = split_free_hit(
                data, proj, g.gw, g.transfers_out, g.transfers_in, g.lineup)
        elif proj is not None:
            pairs, funding, bench_in = pair_transfers(data, g.transfers_out, g.transfers_in), [], []
        else:
            pairs, funding, bench_in = list(zip(g.transfers_out, g.transfers_in)), [], []
        row = {"gw": g.gw, "chip": g.chip, "free_transfers": g.free_transfers, "hits": g.hits,
               "bank": g.bank, "xpts": g.xpts,
               "transfers": [{"out": data.name(o), "out_id": o, "in": data.name(i), "in_id": i}
                             for o, i in pairs],
               "captain": data.name(g.captain), "vice": data.name(g.vice),
               "lineup": [data.name(p) for p in g.lineup], "bench": [data.name(p) for p in g.bench]}
        if g.chip == "freehit" or len(g.transfers_in) > 1:
            # ``bench_in`` is the QC name for bench fillers. Not duplicated.
            row["sold_to_fund"] = [data.name(p) for p in funding]
            row["bench_in"] = [data.name(p) for p in bench_in]
        if proj is not None:
            defs = sum(int(data.players.loc[p, "element_type"]) == 2 for p in g.lineup)
            mids = sum(int(data.players.loc[p, "element_type"]) == 3 for p in g.lineup)
            fwds = sum(int(data.players.loc[p, "element_type"]) == 4 for p in g.lineup)
            row["formation"] = f"{defs}-{mids}-{fwds}"
            row["covers"] = [{"starter": data.name(s), "sub": data.name(sub) if sub else None}
                             for s, sub in _cover_map(data, proj, g).items()]
        gameweeks.append(row)
    payload = {"status": plan.status, "objective": plan.objective, "gameweeks": gameweeks}
    if ranked and proj is not None and (plan.gws or len(proj.ev.columns)):
        gw = plan.gws[0].gw if plan.gws else int(proj.ev.columns[0])
        payload["ranked_transfers"] = [
            {"rank": move.rank, "out": data.name(move.out_id), "out_id": move.out_id,
             "in": data.name(move.in_id), "in_id": move.in_id,
             "this": round(move.this_week, 1), "later": round(move.later, 1),
             "net": round(move.net, 1), "hits": move.hits,
             "fixture": _fixture_for(data, proj, move.in_id, gw)}
            for move in ranked
        ]
    return payload


def team_rating_report(data: GameData, rating: TeamRating) -> str:
    """The 0–100 score, each week's score, and the starters a replacement would beat."""
    weights = "/".join(str(w) for w in rating.weights)
    first, last = rating.weeks[0].gw, rating.weeks[-1].gw
    span = f"GW{first}" if first == last else f"GW{first}–GW{last}"
    out = [
        f"Squad value £{rating.squad_value:.1f}m",
        f"Team rating: {rating.rating}",
        f"  {rating.xpts:.1f} xPts per week over {span}, weights {weights} toward the nearer weeks.",
        f"  The best squad this budget can buy scores {rating.ceiling:.1f}.",
        "",
    ]
    for week in rating.weeks:
        out.append(f"  GW{week.gw}: {week.rating}   {week.xpts:.1f} of {week.ceiling:.1f} xPts"
                   f"   captain {data.name(week.captain)}")
    out.append("")
    if rating.leaks:
        out.append("Where the XI leaks points (same position, affordable from that sale):")
        for leak in rating.leaks:
            out.append(f"  OUT {_n(data, leak.out_id)}  ->  IN {_n(data, leak.in_id)}"
                       f"   +{leak.gain:.1f} per week")
    else:
        out.append("No affordable same-position replacement outscores a starter.")
    return "\n".join(out)
