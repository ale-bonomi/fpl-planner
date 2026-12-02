import pandas as pd

from fplplanner.channels import build_outlooks, match_profiles, shot_team, typical_flank, week_board


def _summary():
    return {
        "from": "2026-08-21", "to": "2026-11-29",
        "teams": {"ARS": "Arsenal", "BRE": "Brentford", "CRY": "Crystal Palace", "CHE": "Chelsea"},
        "defense": {
            "ARS": {"left": 2.0, "right": 2.0},
            "BRE": {"left": 3.0, "right": 3.0},
            "CRY": {"left": 6.0, "right": 6.5},
            "CHE": {"left": 4.0, "right": 5.0},
            "AAA": {"left": 4.0, "right": 5.0},
            "BBB": {"left": 4.0, "right": 5.0},
        },
        "players": {
            "ARS": [{"player": "Bukayo Saka", "left": 0.1, "right": 1.1, "xg": 2.6}],
            "CHE": [{"player": "Morgan Rogers", "left": 1.1, "right": 0.4, "xg": 2.5},
                    {"player": "Central Striker", "left": 0.2, "right": 0.2, "xg": 3.0}],
        },
    }


def _data():
    players = pd.DataFrame([
        {"web_name": "Saka", "first_name": "Bukayo", "second_name": "Saka", "team": 1,
         "pos": "MID", "price": 10.0, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Rogers", "first_name": "Morgan", "second_name": "Rogers", "team": 4,
         "pos": "MID", "price": 7.5, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Striker", "first_name": "Central", "second_name": "Striker", "team": 4,
         "pos": "FWD", "price": 9.0, "status": "a", "chance_of_playing_next_round": None},
        {"web_name": "Hurt", "first_name": "Morgan", "second_name": "Rogers", "team": 4,
         "pos": "MID", "price": 7.5, "status": "i", "chance_of_playing_next_round": 0},
    ], index=[10, 30, 31, 32])
    teams = pd.DataFrame({"short_name": ["ARS", "BRE", "CRY", "CHE"]}, index=[1, 2, 3, 4])
    fixtures = pd.DataFrame([
        {"event": 14, "team_h": 1, "team_a": 2, "kickoff_time": "a", "id": 1},
        {"event": 15, "team_h": 3, "team_a": 1, "kickoff_time": "b", "id": 2},
        {"event": 16, "team_h": 1, "team_a": 3, "kickoff_time": "c", "id": 3},
        {"event": 14, "team_h": 4, "team_a": 3, "kickoff_time": "d", "id": 4},
        {"event": 15, "team_h": 3, "team_a": 4, "kickoff_time": "e", "id": 5},
        {"event": 16, "team_h": 4, "team_a": 2, "kickoff_time": "f", "id": 6},
    ])

    class Data:
        pass

    data = Data()
    data.players = players
    data.teams = teams
    data.fixtures = fixtures
    return data


def test_city_and_united_use_the_shot_map_codes():
    assert shot_team("MCI") == "MNC"
    assert shot_team("MUN") == "MAN"
    assert shot_team("ARS") == "ARS"


def test_a_right_sided_shot_meets_the_left_back():
    data = _data()
    summary = _summary()
    squad, targets, typical = build_outlooks(data, summary, [10], [14, 15, 16])
    assert squad[0].name == "Saka"
    assert squad[0].sides == {"right": 1.1}
    by_gw = {w.gw: w for w in squad[0].weeks}
    assert by_gw[15].channel == "left back"
    assert by_gw[15].opponent == "CRY"
    assert by_gw[15].home is False
    assert by_gw[15].open is True
    assert by_gw[14].open is False
    assert typical == 4.0
    assert [t.name for t in targets] == ["Rogers"]
    assert targets[0].open_weeks == 2


def test_week_board_ranks_owned_players_and_the_league():
    data = _data()
    summary = _summary()
    data.players.loc[30, "status"] = "i"
    data.players.loc[30, "chance_of_playing_next_round"] = 0
    board = week_board(data, summary, [10, 30], 15)
    assert [row["name"] for row in board["owned"]["best"]] == ["Rogers"]
    assert board["owned"]["best"][0]["score"] == 6.5
    assert board["owned"]["best"][0]["note"] == "Injured"
    assert [row["name"] for row in board["owned"]["worst"]] == ["Saka"]
    assert board["owned"]["worst"][0]["opponent"] == "Crystal Palace"
    assert board["owned"]["worst"][0]["channel"] == "left back"
    assert board["owned"]["worst"][0]["venue"] == "A"
    assert board["owned"]["worst"][0]["score"] == 6.0
    assert board["owned"]["worst"][0]["open"] is True
    assert [row["name"] for row in board["league"]["best"]] == ["Saka"]
    assert board["league"]["worst"] == []

    data.players.loc[30, "status"] = "a"
    data.players.loc[30, "chance_of_playing_next_round"] = None
    board = week_board(data, summary, [10], 15)
    assert [row["name"] for row in board["league"]["best"]] == ["Rogers"]
    assert board["league"]["best"][0]["score"] == 6.5
    assert board["league"]["best"][0]["yours"] is False
    assert [row["name"] for row in board["league"]["worst"]] == ["Saka"]
    assert board["league"]["worst"][0]["yours"] is True
    assert [row["name"] for row in board["owned"]["best"]] == ["Saka"]
    assert board["owned"]["worst"] == []
    assert board["typical"] == 4.0


def test_owned_and_central_players_are_not_targets():
    data = _data()
    summary = _summary()
    _, targets, _ = build_outlooks(data, summary, [30], [14, 15, 16])
    assert [t.name for t in targets] == ["Saka"]
    profiles = match_profiles(data.players, data.teams, summary)
    assert 31 in profiles
    assert profiles[31].sides(1.0) == {}
