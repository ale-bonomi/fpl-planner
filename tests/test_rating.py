"""The 0–100 squad rating uses the same XI-plus-captain score as the optimizer."""
import pandas as pd

from fplplanner.rating import rate_team, week_weights


def _players():
    """Two valid 15s. The good squad scores 4 a week, the bad squad does not."""
    rows = []
    groups = {}
    pid = 1
    for name, team0 in (("good", 1), ("bad", 6)):
        ids = []
        i = 0
        for pos, n in ((1, 2), (2, 5), (3, 5), (4, 3)):
            for _ in range(n):
                rows.append({"id": pid, "element_type": pos, "team": team0 + i // 3,
                             "price": 5.0, "web_name": f"{name}{pid}", "pos": pos})
                ids.append(pid)
                pid += 1
                i += 1
        groups[name] = ids
    players = pd.DataFrame(rows).set_index("id")
    return players, groups


def _ev(players, good_ids, bad_ids):
    ev = pd.DataFrame(0.0, index=players.index, columns=[14, 15])
    ev.loc[good_ids, :] = 4.0
    ev.loc[bad_ids, 14] = 4.0
    ev.loc[bad_ids, 15] = 0.0
    return ev


def test_weights_put_more_on_the_near_week():
    w = week_weights(5)
    assert list(w.round(3)) == [round(x / 15, 3) for x in (5, 4, 3, 2, 1)]
    assert w[0] > w[-1]


def test_optimal_squad_rates_100_and_a_weak_run_rates_lower():
    players, groups = _players()
    ev = _ev(players, groups["good"], groups["bad"])
    sell = {pid: 5.0 for pid in groups["bad"]}

    good = rate_team(ev, players, groups["good"], bank=0.0, time_limit=10)
    bad = rate_team(ev, players, groups["bad"], bank=0.0, selling_price=sell, time_limit=10)

    # 11 times 4, plus the captain's extra 4.
    assert good.xpts == 48.0
    assert good.rating == 100
    # Week 1 matches the ceiling. Week 2 is a blank, weights 5 and 4.
    assert bad.weeks[0].rating == 100
    assert bad.weeks[1].rating == 0
    assert bad.xpts == round((48 * 5 + 0 * 4) / 9, 1)
    assert bad.rating == round(100 * ((48 * 5) / 9) / 48)
    assert bad.rating < good.rating
    assert bad.leaks
    assert bad.leaks[0].in_id in groups["good"]
    assert bad.leaks[0].gain == round(4 - (4 * 5) / 9, 2)
