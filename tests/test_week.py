import pandas as pd

from fplplanner.api import FPLClient
from fplplanner.data import load_game_data
from fplplanner.squad import load_manager_team
from fplplanner.web import PAGE
from fplplanner.week import build_week, injury_record
from tests.synthetic import ENTRY_ID, generate


def test_injury_record_parses_fpl_news():
    ref = pd.Timestamp("2026-11-20", tz="UTC")
    back = injury_record("Hamstring injury - Expected back 19 Dec", "i", 0, ref)
    assert back["return"] == "Expected back 19 Dec"
    assert back["chance"] == 0
    unknown = injury_record("Knee injury - Unknown return date", "i", 0, ref)
    assert unknown["return"] == "Unknown return date"
    knock = injury_record("Knock - 50% chance of playing", "d", 50, ref)
    assert knock["label"] == "Doubtful"
    assert knock["chance"] == 50
    assert injury_record("", "a", None, ref) is None
    suspended = injury_record("Suspended until 2 Jan", "s", 0, ref)
    assert suspended["return"] == "Suspended until 2 Jan"


def test_build_week_keeps_the_current_squad(tmp_path):
    client = FPLClient(offline_dir=generate(tmp_path))
    payload = build_week(client, ENTRY_ID, history_top=0, mode="single", time_limit=20)
    starters = [p for row in payload["rows"] for p in row]
    assert len(starters) == 11
    assert [p["armband"] for p in starters].count("C") == 1
    assert [p["armband"] for p in starters].count("V") == 1
    data = load_game_data(client)
    team = load_manager_team(client, data, ENTRY_ID)
    owned = {data.name(p) for p in team.players}
    assert {p["name"] for p in starters} <= owned
    moves = payload["transfers"]["moves"]
    assert [move["rank"] for move in moves] == list(range(1, len(moves) + 1))
    assert len(moves) <= 3
    assert [move["net"] for move in moves] == sorted((move["net"] for move in moves), reverse=True)
    for move in moves:
        assert move["out"] in owned
        assert move["in"] not in owned
    flagged = data.players.loc[list(team.players)]
    flagged = flagged[(flagged["status"] != "a") | (flagged["news"].fillna("").str.strip() != "")]
    assert {row["name"] for row in payload["injuries"]} == set(flagged["web_name"])
    board = payload["matchups"]
    assert set(board) >= {"owned", "league", "typical"}
    assert set(board["owned"]) == {"attack", "defense"}
    assert set(board["league"]) == {"attack", "defense"}
    assert set(board["owned"]["attack"]) == {"best", "worst"}
    assert set(board["owned"]["defense"]) == {"best", "worst"}
    assert payload["covers"]
    assert all("starter" in row and "sub" in row for row in payload["covers"])
    assert isinstance(payload["notes"], list)
    chips = payload["team"]["chips"]
    assert chips and {chip["name"] for chip in chips} >= {"Wildcard", "Free Hit", "Bench Boost"}
    assert all(chip["from"] <= chip["to"] for chip in chips)
    rating = payload["rating"]
    assert 0 <= rating["rating"] <= 100
    assert rating["weeks"] and rating["from"] == rating["weeks"][0]["gw"]
    channels = payload["channels"]
    assert channels is None or {"squad", "targets", "from_gw", "to_gw"} <= set(channels)
    assert payload["faces"]
    assert all(row["role"] not in ("GK", "GKP") for row in payload["faces"])


def test_page_names_the_jobs():
    page = PAGE.read_text(encoding="utf-8")
    assert "Load team" in page
    for tab in ("Home", "Player matchups", "Leagues", "Analytics"):
        assert f'data-page="{tab.lower().split()[-1]}"' in page or tab in page
    assert "Captaincy" in page
    assert "Moves for your strategy" in page
    assert "Your transfers" in page
    assert "Transfers to watch" in page
    assert "Injuries and returns" in page
    assert "Your matchups" in page
    assert "League matchups" in page
    assert "Best three" in page
    assert "Worst three" in page
    assert "Defenders" in page
    assert "Midfielders and forwards" in page
    assert "If they don't play" not in page
    assert "Squad rating" in page
    assert "Open flanks" in page
    assert "Who they face" in page
    assert "Same-position leaks" in page
