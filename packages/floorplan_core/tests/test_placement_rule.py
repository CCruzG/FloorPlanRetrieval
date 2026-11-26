"""Placement rule (2026-11-19). Needs the retrieval index and the test boundary library
(skipped when absent). Cases: 001b reproduction of the 18 Nov steps, 001b default, a conflict
handover on test-plate-002 unit 2 (natural, no constructed case), determinism."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"

pytestmark = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index or boundary library not available")

DEMO_STEPS = [
    {"tool": "set_t", "params": {"wall": "p5w0", "t": 0.351391}},
    {"tool": "set_t", "params": {"wall": "p8w0", "t": 0.648609}},
    {"tool": "set_t", "params": {"wall": "p11w0", "t": 0.812425}},
    {"tool": "set_t", "params": {"wall": "p3w0", "t": 0.812425}},
]


@pytest.fixture(scope="module")
def D():
    import diag_placement_rule as D
    D.S = D.load_server()
    return D


@pytest.fixture(scope="module")
def inp001b(D):
    return D.boundary_inputs(D.S, "test_boundary_001b")


@pytest.fixture(scope="module")
def plate_units(D):
    try:
        return D.plate_inputs(D.S)
    except Exception as exc:  # plate library or assembler absent
        pytest.skip(f"plate units not available: {exc}")


def test_001b_reproduces_demonstration(inp001b):
    from packages.floorplan_core.placement_rule import rule_pass
    r = rule_pass(inp001b, margin_m=0.02, choose="first_by_id")
    assert r["steps"] == DEMO_STEPS
    assert (r["sensors_before"]["passed"], r["sensors_after"]["passed"]) == (14, 15)   # +1: balcony_frontage (2026-11-27); 001b has no balcony
    assert r["sensors_after"]["total"] == 16   # +1: balcony_frontage
    assert not any(c["sensor"] == "min_room_size" for c in r["sensors_after"]["failing"])


def test_001b_default(inp001b):
    from packages.floorplan_core.placement_rule import rule_pass
    r = rule_pass(inp001b)
    assert r["sensors_after"]["passed"] == 15   # +1: balcony_frontage
    assert not any(c["sensor"] == "min_room_size" for c in r["sensors_after"]["failing"])
    assert len(r["steps"]) == 4
    # daylight fails and the rule never acts on it
    assert r["handover"]["reason"] == "out_of_scope"
    assert r["handover"]["rooms"] == ["r_3"]


def test_conflict_handover_plate002_u2(plate_units):
    from packages.floorplan_core.placement_rule import rule_pass
    r = rule_pass(plate_units[1])
    assert r["steps"] == []
    h = r["handover"]
    assert h["reason"] == "conflict"
    assert h["rooms"] == ["r_1", "r_3"]
    assert r["sensors_after"] == r["sensors_before"]


def test_u3_does_not_make_r2_worse(plate_units):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_rule import rule_pass
    inp = plate_units[2]
    r = rule_pass(inp)
    rooms0 = G.run_steps(inp, [])["observation"]["rooms"]["r_2"]
    rooms1 = G.run_steps(inp, r["steps"])["observation"]["rooms"]["r_2"]
    assert rooms1["min_side_m"] >= rooms0["min_side_m"] - 1e-9
    assert r["handover"]["reason"] == "conflict"
    assert "r_2" in r["handover"]["rooms"]


def test_partial_moves_are_suggestions(D, inp001b, plate_units):
    from packages.floorplan_core.placement_rule import rule_pass
    for inp in (D.boundary_inputs(D.S, "test_boundary_005b"), plate_units[0]):
        r = rule_pass(inp)
        assert r["steps"] == []
        assert r["sensors_after"] == r["sensors_before"]
        h = r["handover"]
        assert h["reason"] == "no_progress"
        sg = h["suggestions"]
        assert 1 <= len(sg) <= 5
        for x in sg:
            assert x["deficit_after_m"] < x["deficit_before_m"]
            assert x["step"] and all(st["tool"] == "set_t" for st in x["step"])


def test_input_steps_come_first(inp001b):
    from packages.floorplan_core.placement_rule import rule_pass
    first = [DEMO_STEPS[0], DEMO_STEPS[1]]
    r = rule_pass(inp001b, steps=first)
    assert r["steps"][:2] == first


def test_deterministic(inp001b, plate_units):
    from packages.floorplan_core.placement_rule import rule_pass
    for inp in (inp001b, plate_units[2]):
        a, b = rule_pass(inp), rule_pass(inp)
        assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
