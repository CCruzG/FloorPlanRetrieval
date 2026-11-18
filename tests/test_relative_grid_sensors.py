"""POST /relative_grid/sensors (grid test tab, 2026-11-17): a synthetic two-room case.
The server module is imported without starting it; the Flask test client calls the route."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("gt_server", REPO / "apps" / "api" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gt_server"] = mod
    spec.loader.exec_module(mod)
    return mod.app.test_client()


def _body(regions, adjacencies=None):
    return {
        "boundary": [[0, 0], [10, 0], [10, 6], [0, 6]],
        "entrance_point": [10, 3],
        "typed_edges": [],
        "mm_per_unit": 1000,
        "regions": regions,
        "labels": {"a": "bedroom", "b": "livingroom"},
        "adjacencies": adjacencies if adjacencies is not None else [{"u": "a", "v": "b", "connection": 1}],
    }


A = [[0, 0], [0.8, 0], [0.8, 6], [0, 6]]          # 0.8 m wide strip: under any bedroom minimum
B = [[0.8, 0], [10, 0], [10, 6], [0.8, 6]]


def test_too_small_room_fails_min_room_size(client):
    r = client.post("/relative_grid/sensors", json=_body({"a": A, "b": B}))
    assert r.status_code == 200
    d = r.get_json()
    assert d["summary"]["total"] >= 5 and d["edges_kept"] == 1
    assert not d["rooms"]["a"]["ok"]
    fails = {c["sensor"]: c for c in d["rooms"]["a"]["failing"]}
    assert "min_room_size" in fails
    assert fails["min_room_size"]["margin"] < 0 and "a" in fails["min_room_size"]["text"]
    assert all(c["sensor"] != "min_room_size" for c in d["rooms"]["b"]["failing"])
    assert d["summary"]["gates_pass"] is False


def test_edge_dropped_when_regions_no_longer_share_a_wall(client):
    far = [[5, 0], [10, 0], [10, 6], [5, 6]]
    a_small = [[0, 0], [3, 0], [3, 6], [0, 6]]
    d = client.post("/relative_grid/sensors", json=_body({"a": a_small, "b": far})).get_json()
    assert d["edges_kept"] == 0


def test_missing_regions_is_400(client):
    r = client.post("/relative_grid/sensors", json={"boundary": [[0, 0], [1, 0], [1, 1]], "entrance_point": [0, 0]})
    assert r.status_code == 400
