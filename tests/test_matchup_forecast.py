"""Closing handicap and total lines become the two expected-goal figures."""
import pandas as pd

from fplplanner.market import devig, fit_expected_goals
from fplplanner.matchup_forecast import forecast


def test_devig_removes_the_margin():
    home, away = devig(2.0, 2.0)
    assert home == away == 0.5


def test_favourite_is_given_more_of_the_goals():
    # Home -0.75, both handicap prices near even, over 2.5 the short price.
    lam_home, lam_away = fit_expected_goals(-0.75, 1.82, 2.05, 1.61, 2.37)
    assert lam_home > lam_away
    assert 2.2 < lam_home + lam_away < 3.8


def test_integer_and_quarter_lines_fit():
    for line in (0.0, -0.25, -1.0, 1.25):
        lam_home, lam_away = fit_expected_goals(line, 1.9, 1.9, 1.9, 1.9)
        assert lam_home > 0 and lam_away > 0
        assert abs((lam_home + lam_away) - (fit_expected_goals(0.0, 1.9, 1.9, 1.9, 1.9)[0] * 2)) < 1.5


def test_current_match_does_not_change_its_own_prediction():
    players = pd.DataFrame([
        _row(1, 1, "Arsenal", True, xg=0.1, points=2),
        _row(1, 2, "Everton", False, xg=0.0, points=1),
        _row(2, 1, "Arsenal", True, xg=3.0, points=12),
        _row(2, 2, "Everton", False, xg=0.0, points=1),
    ])
    market = pd.DataFrame([{"home": "Arsenal", "away": "Everton", "lam_home": 1.8, "lam_away": 1.0}])
    out = forecast(players, market)
    before = out[(out["element"] == 1)]
    players.loc[(players["GW"] == 1) & (players["element"] == 1), "expected_goals"] = 4
    again = forecast(players, market)
    after = again[(again["element"] == 1)]
    assert after.loc[after["GW"] == 1, "pred_new"].iloc[0] == before.loc[before["GW"] == 1, "pred_new"].iloc[0]
    assert after.loc[after["GW"] == 2, "pred_new"].iloc[0] > before.loc[before["GW"] == 2, "pred_new"].iloc[0]


def _row(gw, element, team, home, xg, points):
    return {
        "element": element, "name": "A", "position": "FWD", "team": team, "GW": gw,
        "fixture": gw, "was_home": home, "value": 80, "minutes": 90, "starts": 1,
        "expected_goals": xg, "expected_assists": 0.1, "expected_goals_conceded": 0.4,
        "saves": 0, "bonus": 0, "yellow_cards": 0, "red_cards": 0, "penalties_missed": 0,
        "own_goals": 0, "defensive_contribution": 2, "total_points": points, "xP": 4.0,
        "team_h_score": 2, "team_a_score": 0, "kickoff_time": f"2024-08-{gw:02d}T14:00:00Z",
    }
