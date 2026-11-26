"""Placement digest (C2, 2026-11-19). Same data needs as test_placement_rule."""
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
    except Exception as exc:
        pytest.skip(f"plate units not available: {exc}")


def _state(inp):
    from packages.floorplan_core import graph_tools as G
    return G.run_steps(inp, [])


def test_001b_names_rooms_and_walls(inp001b):
    from packages.floorplan_core.placement_digest import observe_digest
    d = observe_digest(_state(inp001b)["observation"])
    for token in ("r_2", "r_3", "p5w0", "p8w0", "p11w0", "p3w0"):
        assert token in d, token


def test_length_cap(inp001b, plate_units):
    from packages.floorplan_core.placement_digest import observe_digest
    for inp in (inp001b, *plate_units[:3]):
        assert len(observe_digest(_state(inp)["observation"])) < 6000


def test_handover_reason_in_digest(inp001b):
    from packages.floorplan_core.placement_digest import observe_digest
    from packages.floorplan_core.placement_rule import rule_pass
    r = rule_pass(inp001b)
    st = _state(inp001b)
    d = observe_digest(st["observation"], r["handover"])
    assert r["handover"]["reason"] in d and "HANDOVER" in d


def test_open_components_with_spec(inp001b):
    from packages.floorplan_core.placement_digest import observe_digest
    st = _state(inp001b)
    d = observe_digest(st["observation"], spec=st["spec"])
    assert "OPEN COMPONENTS\n" in d and "r_0/primary" in d


def test_deterministic(inp001b):
    from packages.floorplan_core.placement_digest import observe_digest, DIGEST_VERSION
    st = _state(inp001b)
    assert observe_digest(st["observation"]) == observe_digest(_state(inp001b)["observation"])
    assert DIGEST_VERSION == "d4"


def test_d2_001b_shows_target_limit_range_and_circulation(inp001b):
    from packages.floorplan_core.placement_digest import observe_digest, circulation_m2
    st = _state(inp001b)
    obs = st["observation"]
    circ = circulation_m2(obs)
    assert circ == pytest.approx(
        sum(r["area_m2"] for k, r in obs["rooms"].items() if "/circ" in k))
    d = observe_digest(obs, spec=st["spec"], start_circ_m2=circ - 1.0)
    assert "line guidance" in d and "range " in d and "target " in d and "limit " in d
    assert "bbox estimate" in d
    assert f"CIRCULATION {round(circ, 2):g} m2" in d and "change +1.00 m2" in d
    # numbers: kitchen r_2 is short on y; its target is the line coordinate moved by the deficit
    r2 = obs["rooms"]["r_2"]
    need = r2["min_edge_m"] + 0.11 - r2["min_side_m"]  # TARGET_M (d3)
    assert f"by {round(need, 2):g} m" in d
    # a range is printed for every candidate line
    for w in obs["walls"]:
        if w["id"] in ("p5w0", "p8w0"):
            lo, hi = obs["lines"][w["line"]]["range_m"]
            assert f"range {round(lo, 2):g} to {round(hi, 2):g} m" in d


def test_d2_target_set_line_fixes_room(inp001b):
    """The bbox target, applied through set_line, lifts the kitchen's min side to its edge."""
    import re
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_digest import observe_digest
    st = _state(inp001b)
    d = observe_digest(st["observation"], spec=st["spec"])
    m = re.search(r"line (\S+) \(walls[^)]*\): now [^\n]*\n\s+target ([-\d.]+) m: r_2", d)
    assert m, d
    new = G.run_steps(inp001b, [{"tool": "set_line",
                                 "params": {"line": m.group(1), "coord_m": float(m.group(2))}}])
    assert new["stopped_at"] is None
    r2 = new["observation"]["rooms"]["r_2"]
    assert r2["min_side_m"] >= r2["min_edge_m"] - 0.02
