"""Realiser option of server._generate_plan (2026-11-18). Needs the retrieval index and the
test boundary library (skipped when absent). The server module is imported, not started."""
import json
import logging
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"

pytestmark = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index or boundary library not available")


@pytest.fixture(scope="module")
def case():
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(NPZ), data_dir=str(DATA),
                                               logger=logging.getLogger("t"))
    e = {x["name"]: x for x in json.load(open(LIB))}["test_boundary_001b"]
    B = [[v["x"], v["y"]] for v in e["vertices"]]
    ent = [e["entrance"]["x"], e["entrance"]["y"]]
    te = [{"edge_index": i, "type": t} for i, t in enumerate(e.get("edgeTypes") or []) if t]
    req = e.get("requirements") or {}
    r = S.app.test_client().post("/retrieve", json={
        "boundary": B, "entrance_point": ent, "requirements": req, "topn": 1,
        "typed_edges": te}).get_json()
    return {"S": S, "fp": r["plans"][0], "B": B, "ent": ent, "te": te, "req": req}


def _gen(case, **kw):
    return case["S"]._generate_plan(case["fp"], case["B"], case["ent"], typed_edges=case["te"],
                                    requirements=case["req"], **kw)


def test_default_realiser_is_relative(case, monkeypatch):
    monkeypatch.delenv("REALISER", raising=False)
    g = _gen(case)
    assert g["realiser"] == "relative"
    assert g["plan"]["report"]["realiser"] == "relative"
    assert g["options"]["realiser"] == "relative"
    assert any(e.get("walls") for e in g["spec"]["adjacencies"])


def test_env_selects_realiser_and_argument_wins(case, monkeypatch):
    monkeypatch.setenv("REALISER", "grid")
    assert _gen(case)["realiser"] == "grid"
    assert _gen(case, realiser="relative")["realiser"] == "relative"


def test_bad_realiser_raises(case):
    with pytest.raises(ValueError):
        _gen(case, realiser="voronoi")


def test_grid_output_unchanged_by_option(case, monkeypatch):
    monkeypatch.delenv("REALISER", raising=False)
    a = _gen(case, realiser="grid")
    monkeypatch.setenv("REALISER", "grid")
    b = _gen(case)
    key = lambda g: json.dumps({k: g[k] for k in ("plan", "room_edges", "sensors")},
                               sort_keys=True, default=str)
    assert key(a) == key(b)
    assert a["plan"]["report"].get("realiser") != "relative"
    assert not any(e.get("walls") for e in a["spec"]["adjacencies"])   # no walls under grid
    assert a["warnings"] == []


def test_t_override_moves_a_wall(case):
    base = _gen(case, realiser="relative")
    walls = [(w["id"], w["axis"], w["t"]) for e in base["spec"]["adjacencies"]
             for w in e.get("walls") or [] if w.get("t") is not None and not w.get("fixed")]
    assert walls
    wid, axis, t = walls[0]
    moved = _gen(case, realiser="relative", t_override={wid: t + 0.15, "p99w9": None})
    key = "free_x" if axis == "x" else "free_y"
    a = base["plan"]["report"]["grid_lines"][key]
    b = moved["plan"]["report"]["grid_lines"][key]
    assert a != b
    # a None override is skipped
    same = _gen(case, realiser="relative", t_override={wid: None})
    assert same["plan"]["report"]["grid_lines"][key] == a


def test_precedence_warns_under_relative(case):
    ids = [n["id"] for n in _gen(case)["spec"]["nodes"]][:2]
    g = _gen(case, realiser="relative", precedence=[{"winner": ids[0], "loser": ids[1]}])
    assert "precedence ignored by relative realiser" in g["warnings"]
    g2 = _gen(case, realiser="grid", expand_nodes=True, precedence=[{"winner": ids[0], "loser": ids[1]}])
    assert g2["warnings"] == []
