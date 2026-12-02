"""The transfer plan ranks the best single moves on the squad you own."""
import pandas as pd

from fplplanner.config import PlannerParams
from fplplanner.optimizer import rank_transfers
from fplplanner.projections import Projections
from fplplanner.report import plan_report
from fplplanner.team_strength import TeamRatings
from tests.test_report_plan import _data, _gw, _plan, _players, _proj


def _squad():
    """15 players. Mid 12 is the bench forward-mid on 0. A forward captains on 8."""
    rows = []
    # Two goalkeepers, five defenders, five mids, three forwards.
    spec = (
        [(1, 1, "GKP", 1, 4.5), (2, 1, "GKP", 2, 4.5)]
        + [(i, 2, "DEF", i, 4.5) for i in range(3, 8)]
        + [(i, 3, "MID", i, 5.0) for i in range(8, 13)]
        + [(i, 4, "FWD", i, 6.0) for i in range(13, 16)]
    )
    for pid, code, pos, team, price in spec:
        rows.append({"id": pid, "web_name": f"P{pid}", "element_type": code, "pos": pos,
                     "price": price, "team": team})
    # Three mids already fill club 6, so a new club-6 player needs one of them sold.
    for pid, team in ((8, 6), (9, 6), (10, 6)):
        rows[pid - 1]["team"] = team
    players = _players(rows)
    points = {pid: 4.0 for pid in range(1, 16)}
    points.update({1: 3.0, 2: 2.0, 12: 0.0, 13: 8.0, 14: 5.0, 15: 5.0})
    return players, points


def _ev(players, points, gws, extras):
    index = list(players.index) + [row["id"] for row in extras]
    frame = pd.DataFrame(index=index)
    for gw in gws:
        column = [points.get(pid, 0.0) for pid in players.index]
        column += [row["points"] for row in extras]
        frame[gw] = column
    extra_rows = [{"id": row["id"], "web_name": row["name"], "element_type": row["code"],
                   "pos": row["pos"], "price": row["price"], "team": row["team"]} for row in extras]
    both = pd.concat([players, _players(extra_rows)])
    return both, frame


def _targets():
    return [
        {"id": 101, "name": "Best", "code": 3, "pos": "MID", "price": 4.5, "team": 11, "points": 5.0},
        {"id": 102, "name": "Next", "code": 3, "pos": "MID", "price": 4.5, "team": 12, "points": 4.6},
        {"id": 103, "name": "Third", "code": 3, "pos": "MID", "price": 4.5, "team": 13, "points": 4.3},
        {"id": 104, "name": "Dear", "code": 3, "pos": "MID", "price": 12.0, "team": 14, "points": 9.0},
        {"id": 105, "name": "SameClub", "code": 3, "pos": "MID", "price": 4.5, "team": 6, "points": 7.0},
    ]


def test_ranks_three_affordable_moves_and_skips_illegal_ones():
    players, points = _squad()
    players, ev = _ev(players, points, [10], _targets())
    # Club 6 players sell for too little to fund SameClub. The bench mid can fund him,
    # and that sale does not free club 6.
    selling = {8: 4.0, 9: 4.0, 10: 4.0, 12: 5.0}
    params = PlannerParams(bench_weight={1: 0, 2: 0, 3: 0, 4: 0}, ft_value=0, discount=1)
    ranked = rank_transfers(ev, players, list(range(1, 16)), 0.0, 1, selling, params)
    assert [move.in_id for move in ranked] == [101, 102, 103]
    assert [move.rank for move in ranked] == [1, 2, 3]
    assert ranked[0].net > ranked[1].net > ranked[2].net
    assert ranked[0].hits == 0
    assert 104 not in {move.in_id for move in ranked}
    assert 105 not in {move.in_id for move in ranked}


def test_hit_and_banked_transfer_come_off_the_net():
    players, points = _squad()
    players, ev = _ev(players, points, [10, 11], _targets()[:1])
    params = PlannerParams(bench_weight={1: 0, 2: 0, 3: 0, 4: 0}, ft_value=1.2, discount=0.95)
    ranked = rank_transfers(ev, players, list(range(1, 16)), 1.0, 1, {12: 5.0}, params, n=1)
    # +1 XI this week and next. Spending the free transfer leaves one fewer banked,
    # worth 1.2 x 0.95 at the end of a two-week horizon.
    assert ranked[0].this_week == 1
    assert ranked[0].later == 1
    assert ranked[0].net == (1 + 0.95) - (1.2 * 0.95)

    hit = rank_transfers(ev[[10]], players, list(range(1, 16)), 1.0, 0, {12: 5.0}, params, n=1)
    assert hit[0].hits == 1
    assert hit[0].net == 1 - 4

    assert rank_transfers(ev[[10]].rename(columns={10: 1}), players, list(range(1, 16)),
                          1.0, 0, {12: 5.0}, params) == []


def test_plan_report_prints_the_ranking_in_order():
    players, points = _squad()
    players, ev = _ev(players, points, [10], _targets())
    data = _data(players)
    proj = _proj(players, ev, fixtures=[(11, 10, "ARS(H) 2")])
    params = PlannerParams(bench_weight={1: 0, 2: 0, 3: 0, 4: 0}, ft_value=0, discount=1)
    ranked = rank_transfers(ev, players, list(range(1, 16)), 0.0, 1, {12: 5.0}, params)
    squad = list(range(1, 16))
    text = plan_report(data, _plan([_gw(10, squad, squad[:11], squad[11:], 13, 1, [], [], 40.0)]),
                       proj, squad, ranked)
    assert text.index("1. OUT") < text.index("2. OUT") < text.index("3. OUT")
    assert "Best" in text and "Next" in text and "Third" in text
    assert "Dear" not in text
    assert "Each one is a move on its own" in text
    assert "ARS(H) 2" in text
