"""Starting XI and bench order for one gameweek.

``lineup_by_ev`` is the historical rule: the legal XI with the highest sum of
expected points, bench ordered by those same expected points.

``lineup_by_autosub`` picks the legal XI with the highest expected points after
the official automatic substitutions, and orders the outfield bench by points
given an appearance. A substitute who records zero minutes is skipped, and so
is one who would leave fewer than 3 defenders, 2 midfielders or 1 forward.

``suggest_lineup`` is whichever of those two the 2024/25 and 2025/26 backtest
kept. Appearances are treated as independent. ``p_play`` is the probability of
more than zero minutes; points given an appearance are ``ev / p_play``.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .config import DEF, FWD, GKP, MID

_MIN = {DEF: 3, MID: 2, FWD: 1}
_MAX = {DEF: 5, MID: 5, FWD: 3}
_OUT = (DEF, MID, FWD)


@dataclass
class WeekXI:
    formation: str
    lineup: list[int]          # GK, then DEF, MID, FWD
    bench: list[int]           # GK, then 1st, 2nd, 3rd outfield
    captain: int
    vice: int
    covers: dict[int, int | None]
    xpts: float                # forecast points after autosubs, plus captain / vice bonus
    positions: dict[int, int]


def suggest_lineup(players: pd.DataFrame, squad: list[int], ev: pd.Series,
                   p_play: pd.Series) -> WeekXI:
    """The lineup rule kept after the 2024/25 and 2025/26 backtest.

    Starting the doubtful player whenever a substitute could cover him scored
    0.26 and 0.35 points per week less than this rule on the greedy squad, and
    the appearance-order bench was flat or worse. ``scripts/backtest_lineup.py``
    reruns that comparison.
    """
    return lineup_by_ev(players, squad, ev, p_play)


def lineup_by_ev(players: pd.DataFrame, squad: list[int], ev: pd.Series,
                 p_play: pd.Series) -> WeekXI:
    """Start the valid XI with the largest sum of expected points."""
    ids, pos, e, p, v = _pack(players, squad, ev, p_play)
    best = None
    for gk in _where(pos, GKP):
        for d, m, f in _shapes(pos):
            starters = [gk]
            starters += _top(e, v, ids, _where(pos, DEF), d)
            starters += _top(e, v, ids, _where(pos, MID), m)
            starters += _top(e, v, ids, _where(pos, FWD), f)
            if len(starters) != 11:
                continue
            score = float(sum(e[i] for i in starters))
            if best is None or score > best[0] + 1e-9:
                best = (score, starters)
    if best is None:
        raise ValueError("squad cannot field a legal XI")
    return _sheet(ids, pos, e, p, v, best[1], by_appearance=False)


def lineup_by_autosub(players: pd.DataFrame, squad: list[int], ev: pd.Series,
                      p_play: pd.Series) -> WeekXI:
    """Start the valid XI with the largest expected points after automatic substitutions."""
    ids, pos, e, p, v = _pack(players, squad, ev, p_play)
    gks = _where(pos, GKP)
    defs, mids, fwds = _where(pos, DEF), _where(pos, MID), _where(pos, FWD)
    # The goalkeeper slot does not change outfield substitutions, so the two searches are separate.
    best_gk = None
    for gk in gks:
        other = next(g for g in gks if g != gk)
        key = (e[gk] + (1.0 - p[gk]) * e[other], e[gk])
        if best_gk is None or key > best_gk[0]:
            best_gk = (key, gk)
    best_out = None
    for d, m, f in _shapes_from(len(defs), len(mids), len(fwds)):
        for ds in combinations(defs, d):
            for ms in combinations(mids, m):
                for fs in combinations(fwds, f):
                    out = _ordered(ds, e, v, ids) + _ordered(ms, e, v, ids) + _ordered(fs, e, v, ids)
                    taken = set(out)
                    bench = _ordered([i for i in defs + mids + fwds if i not in taken], v, e, ids)
                    score = _outfield_ev(out, bench, pos, e, p, v)
                    key = (score, float(sum(e[i] for i in out)))
                    if best_out is None or key > best_out[0]:
                        best_out = (key, out)
    if best_gk is None or best_out is None:
        raise ValueError("squad cannot field a legal XI")
    return _sheet(ids, pos, e, p, v, [best_gk[1], *best_out[1]], by_appearance=True)


def reorder_bench(sheet: WeekXI, players: pd.DataFrame, ev: pd.Series,
                  p_play: pd.Series, by_appearance: bool) -> WeekXI:
    """Keep the XI and goalkeeper, and reorder the three outfield substitutes."""
    ids, pos, e, p, v = _pack(players, sheet.lineup + sheet.bench, ev, p_play)
    by_id = {pid: i for i, pid in enumerate(ids)}
    local = [by_id[pid] for pid in sheet.lineup]
    return _sheet(ids, pos, e, p, v, local, by_appearance=by_appearance)


def actual_points(sheet: WeekXI, minutes: dict[int, float], points: dict[int, float],
                  captaincy: bool = True) -> float:
    """Points the sheet would have scored, using real minutes and real points."""
    resolved = resolve_xi(sheet.lineup, sheet.bench, minutes, sheet.positions)
    total = float(sum(points.get(pid, 0.0) for pid in resolved))
    if not captaincy:
        return total
    if minutes.get(sheet.captain, 0) > 0:
        total += float(points.get(sheet.captain, 0.0))
    elif minutes.get(sheet.vice, 0) > 0:
        total += float(points.get(sheet.vice, 0.0))
    return total


def resolve_xi(lineup: list[int], bench: list[int], minutes: dict[int, float],
               pos: dict[int, int]) -> list[int]:
    """Apply official autosubs. ``bench`` is the goalkeeper, then outfield in priority order."""
    active = list(lineup)
    if minutes.get(active[0], 0) <= 0 and bench and minutes.get(bench[0], 0) > 0:
        active[0] = bench[0]
    for sub in bench[1:]:
        if minutes.get(sub, 0) <= 0:
            continue
        for i in range(1, len(active)):
            if minutes.get(active[i], 0) > 0:
                continue
            if _swap_ok(active, i, sub, pos):
                active[i] = sub
                break
    return active


# ---------------------------------------------------------------- internals
def _pack(players, squad, ev, p_play):
    ids = list(dict.fromkeys(int(i) for i in squad))
    pos = players.loc[ids, "element_type"].to_numpy(int)
    e = ev.reindex(ids).fillna(0.0).to_numpy(float)
    p = np.clip(p_play.reindex(ids).fillna(0.0).to_numpy(float), 0.0, 1.0)
    v = np.divide(e, p, out=np.zeros_like(e), where=p > 1e-9)
    return ids, pos, e, p, v


def _where(pos, code) -> list[int]:
    return [i for i, q in enumerate(pos) if q == code]


def _shapes(pos):
    return _shapes_from(int(np.sum(pos == DEF)), int(np.sum(pos == MID)), int(np.sum(pos == FWD)))


def _shapes_from(nd, nm, nf):
    out = []
    for d in range(3, 6):
        for m in range(2, 6):
            f = 10 - d - m
            if 1 <= f <= 3 and d <= nd and m <= nm and f <= nf:
                out.append((d, m, f))
    return out


def _rank_key(e, v, ids, i):
    return (e[i], v[i], -ids[i])


def _top(e, v, ids, pool, n):
    return sorted(pool, key=lambda i: _rank_key(e, v, ids, i), reverse=True)[:n]


def _ordered(pool, primary, secondary, ids) -> list[int]:
    return sorted(pool, key=lambda i: (primary[i], secondary[i], -ids[i]), reverse=True)


def _swap_ok(active, idx, sub, pos) -> bool:
    counts = _counts(active, pos)
    leave, arrive = pos[active[idx]], pos[sub]
    counts[leave] -= 1
    counts[arrive] += 1
    return _valid(counts)


def _counts(ids, pos) -> dict[int, int]:
    c = {DEF: 0, MID: 0, FWD: 0, GKP: 0}
    for i in ids:
        c[pos[i]] += 1
    return c


def _valid(counts) -> bool:
    d, m, f = counts[DEF], counts[MID], counts[FWD]
    return (counts[GKP] == 1 and d + m + f == 10
            and _MIN[DEF] <= d <= _MAX[DEF]
            and _MIN[MID] <= m <= _MAX[MID]
            and _MIN[FWD] <= f <= _MAX[FWD])


def _outfield_ev(starters: list[int], bench: list[int], pos, e, p, v) -> float:
    """Expected outfield points of this XI after autosubs. Starters are in replacement order.

    State is the bitmask of starters still missing, plus the current formation,
    because two ways of filling the same absences can leave different shapes.
    """
    base = (
        sum(pos[i] == DEF for i in starters),
        sum(pos[i] == MID for i in starters),
        sum(pos[i] == FWD for i in starters),
    )
    states = {(0, *base): 1.0}
    for i, s in enumerate(starters):
        pi = float(p[s])
        miss = 1.0 - pi
        bit = 1 << i
        nxt: dict[tuple, float] = {}
        for (mask, d, m, f), pr in states.items():
            if pi:
                key = (mask, d, m, f)
                nxt[key] = nxt.get(key, 0.0) + pr * pi
            if miss:
                key = (mask | bit, d, m, f)
                nxt[key] = nxt.get(key, 0.0) + pr * miss
        states = nxt
    added = 0.0
    spos = [int(pos[s]) for s in starters]
    for b in bench:
        pb = float(p[b])
        if pb <= 0.0:
            continue
        vb, bp = float(v[b]), int(pos[b])
        stay = 1.0 - pb
        nxt = {}
        for (mask, d, m, f), pr in states.items():
            if pr < 1e-15:
                continue
            if stay:
                key = (mask, d, m, f)
                nxt[key] = nxt.get(key, 0.0) + pr * stay
            rep = _first_legal(mask, d, m, f, spos, bp)
            if rep is None:
                key = (mask, d, m, f)
                nxt[key] = nxt.get(key, 0.0) + pr * pb
                continue
            nd, nm, nf = _after_swap(d, m, f, spos[rep], bp)
            key = (mask ^ (1 << rep), nd, nm, nf)
            nxt[key] = nxt.get(key, 0.0) + pr * pb
            added += pr * pb * vb
        states = nxt
    return float(sum(e[s] for s in starters) + added)


def _after_swap(d, m, f, leave, arrive):
    if leave == DEF:
        d -= 1
    elif leave == MID:
        m -= 1
    else:
        f -= 1
    if arrive == DEF:
        d += 1
    elif arrive == MID:
        m += 1
    else:
        f += 1
    return d, m, f


def _first_legal(mask, d, m, f, spos, sub_pos) -> int | None:
    i = 0
    while mask:
        if mask & 1:
            leave = spos[i]
            nd, nm, nf = d, m, f
            if leave == DEF:
                nd -= 1
            elif leave == MID:
                nm -= 1
            else:
                nf -= 1
            if sub_pos == DEF:
                nd += 1
            elif sub_pos == MID:
                nm += 1
            else:
                nf += 1
            if 3 <= nd <= 5 and 2 <= nm <= 5 and 1 <= nf <= 3:
                return i
        mask >>= 1
        i += 1
    return None


def _sheet(ids, pos, e, p, v, local_lineup, by_appearance: bool) -> WeekXI:
    """``local_lineup`` is GK first, then outfield in replacement order."""
    lineup_ids = [ids[i] for i in local_lineup]
    taken = set(local_lineup)
    bench_gk = next(i for i, q in enumerate(pos) if q == GKP and i not in taken)
    out_bench = [i for i, q in enumerate(pos) if q != GKP and i not in taken]
    primary, secondary = (v, e) if by_appearance else (e, v)
    out_bench = _ordered(out_bench, primary, secondary, ids)
    local_bench = [bench_gk, *out_bench]
    bench_ids = [ids[i] for i in local_bench]
    pos_of = {ids[i]: int(pos[i]) for i in range(len(ids))}
    covers = {}
    for starter in lineup_ids:
        minutes = {pid: 90.0 for pid in lineup_ids + bench_ids}
        minutes[starter] = 0.0
        resolved = resolve_xi(lineup_ids, bench_ids, minutes, pos_of)
        entered = [pid for pid in bench_ids if pid in resolved]
        covers[starter] = entered[0] if entered else None
    d = sum(pos[i] == DEF for i in local_lineup)
    m = sum(pos[i] == MID for i in local_lineup)
    f = sum(pos[i] == FWD for i in local_lineup)
    cap_order = sorted(local_lineup, key=lambda i: _rank_key(e, v, ids, i), reverse=True)
    captain, vice = ids[cap_order[0]], ids[cap_order[1]]
    base = _gk_ev(local_lineup[0], bench_gk, e, p) + _outfield_ev(
        local_lineup[1:], local_bench[1:], pos, e, p, v)
    bonus = e[cap_order[0]] + (1.0 - p[cap_order[0]]) * e[cap_order[1]]
    return WeekXI(formation=f"{d}-{m}-{f}", lineup=lineup_ids, bench=bench_ids,
                  captain=captain, vice=vice, covers=covers, xpts=round(base + bonus, 3),
                  positions=pos_of)


def _gk_ev(gk, bench_gk, e, p) -> float:
    return float(e[gk] + (1.0 - p[gk]) * e[bench_gk])
