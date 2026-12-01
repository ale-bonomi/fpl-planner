import pandas as pd

from fplplanner.config import DEF, FWD, GKP, MID
from fplplanner.lineup import lineup_by_autosub, resolve_xi, suggest_lineup


def _frame(ev, p):
    ids = list(range(1, 16))
    pos = [GKP, GKP] + [DEF] * 5 + [MID] * 5 + [FWD] * 3
    players = pd.DataFrame({"element_type": pos}, index=ids)
    return players, ids, pd.Series(ev, index=ids), pd.Series(p, index=ids)


def test_expected_points_rule_benches_the_doubt():
    # 8 points if he appears, but only 45% of the time, so his expected points
    # are 3.6 against a nailed 4.2. The backtest kept the higher expected points.
    ev = [4, 4] + [4] * 5 + [5] * 5 + [6, 3.6, 4.2]
    p = [1, 1] + [1] * 5 + [1] * 5 + [1, 0.45, 1]
    players, ids, evs, ps = _frame(ev, p)
    sheet = suggest_lineup(players, ids, evs, ps)
    assert sheet.formation == "3-5-2"
    assert 15 in sheet.lineup and 14 in sheet.bench
    assert sheet.bench[0] == 2
    assert len(sheet.lineup) == 11
    # 4-5-1 is legal, so the first outfield substitute, a defender, comes on
    # for the forward. The benched forward is behind him because he projects less.
    assert sheet.covers[15] == sheet.bench[1]
    assert sheet.positions[sheet.bench[1]] == DEF


def test_cameo_stays_on_the_bench():
    ev = [4, 4] + [4] * 5 + [5] * 5 + [6, 2.1, 4.2]
    p = [1, 1] + [1] * 5 + [1] * 5 + [1, 0.7, 1]
    players, ids, evs, ps = _frame(ev, p)
    sheet = suggest_lineup(players, ids, evs, ps)
    assert 15 in sheet.lineup and 14 in sheet.bench


def test_autosub_rule_would_have_started_the_doubt():
    ev = [4, 4] + [4] * 5 + [5] * 5 + [6, 3.6, 4.2]
    p = [1, 1] + [1] * 5 + [1] * 5 + [1, 0.45, 1]
    players, ids, evs, ps = _frame(ev, p)
    sheet = lineup_by_autosub(players, ids, evs, ps)
    assert 14 in sheet.lineup and 15 == sheet.bench[1]


def test_three_at_the_back_skips_an_illegal_midfielder():
    lineup = [1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15]
    bench = [2, 12, 6, 7]  # goalkeeper, midfielder, then two defenders
    minutes = {i: 90 for i in lineup + bench}
    minutes[3] = 0
    pos = {1: GKP, 2: GKP, 12: MID}
    for i in (3, 4, 5, 6, 7):
        pos[i] = DEF
    for i in (8, 9, 10, 11):
        pos[i] = MID
    for i in (13, 14, 15):
        pos[i] = FWD
    resolved = resolve_xi(lineup, bench, minutes, pos)
    assert 6 in resolved
    assert 12 not in resolved
    assert 3 not in resolved
