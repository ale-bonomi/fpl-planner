import json

from fplplanner.analytics import build_analytics
from fplplanner.api import FPLClient
from fplplanner.leagues import build_leagues, entry_leagues, rival_weight, tilted
from tests.synthetic import ENTRY_ID, NEXT_GW, generate


def test_tilt_and_weight():
    assert tilted(10, 0.9, "medium") == 10
    assert tilted(10, 0.9, "safe") > tilted(10, 0.1, "safe")
    assert tilted(10, 0.1, "aggressive") > tilted(10, 0.9, "aggressive")
    assert rival_weight(0) == 1
    assert rival_weight(10) > rival_weight(40) > rival_weight(80)
    assert rival_weight(-20) == rival_weight(20)


def test_entry_leagues_put_private_first(tmp_path):
    client = FPLClient(offline_dir=generate(tmp_path))
    rows = entry_leagues(client, ENTRY_ID)
    assert rows[0]["id"] == 501 and rows[0]["private"]
    assert not rows[-1]["private"]


def test_build_leagues_reads_rivals_and_suggests_moves(tmp_path):
    client = FPLClient(offline_dir=generate(tmp_path))
    safe = build_leagues(client, ENTRY_ID, [501], strategy="safe", history_top=0)
    assert safe["rival_count"] == 11
    assert safe["used"][0]["name"] == "Synthetic League"
    assert sum(1 for row in safe["template"] if row["pos"] == "GKP") <= 2
    assert all(0 <= row["share"] <= 1 for row in safe["template"])
    gaps = [abs(r["gap"]) for r in safe["rivals"]]
    assert gaps == sorted(gaps) and len(gaps) <= 8
    assert all(not row["owned"] for row in safe["threats"])
    for move in safe["moves"]:
        assert move["out"]["owned"] and not move["in"]["owned"]
        assert move["in"]["pos"] == move["out"]["pos"]
        assert move["gain"] > 0
        assert move["in"]["fixtures"]
    bold = build_leagues(client, ENTRY_ID, [501], strategy="aggressive", history_top=0)
    if safe["moves"] and bold["moves"]:
        assert (sum(m["in"]["share"] for m in safe["moves"]) / len(safe["moves"])
                >= sum(m["in"]["share"] for m in bold["moves"]) / len(bold["moves"]))
    json.dumps(safe)


def test_build_analytics_scores_transfers_and_captains(tmp_path):
    client = FPLClient(offline_dir=generate(tmp_path))
    out = build_analytics(client, ENTRY_ID)
    transfers = out["transfers"]
    assert transfers["count"] == 3 and transfers["judged"] == 3
    first = min(transfers["rows"], key=lambda r: r["gw"])
    assert first["gw"] == 3 and first["from"] == 3 and first["to"] == NEXT_GW - 1
    assert first["delta"] == first["in_points"] - first["out_points"]
    assert transfers["delta"] == sum(r["delta"] for r in transfers["rows"])
    assert transfers["net"] == transfers["delta"] - transfers["hits"]
    caps = out["captains"]
    assert caps["weeks"] >= 1
    for row in caps["rows"]:
        assert row["lost"] >= 0
        assert row["lost"] == (row["best_points"] - row["points"]) * (row["multiplier"] - 1)
    assert any(row["multiplier"] == 3 for row in caps["rows"] if row["gw"] == 8)
    assert [w["gw"] for w in out["season"]] == list(range(1, NEXT_GW))
    json.dumps(out)
