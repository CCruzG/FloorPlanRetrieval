"""Entrance swap in the search (2026-11-26). Unit: test-plate-002 (mix 1/1/1/0, balconies) u1,
plan 14044 rank 1; the entrance opens into the bathroom. Camilo's fix: swap kitchen and bathroom,
open the kitchen to the living room. No model. Needs the retrieval index."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
FIX = REPO / "tests/fixtures/plate002_u1_entrance_in_bath.json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
pytestmark = pytest.mark.skipif(not (NPZ.exists() and FIX.exists()), reason="index or fixture missing")


@pytest.fixture(scope="module")
def base():
    return json.loads(FIX.read_text())


def test_start_fails_entrance_valid(base):
    from packages.floorplan_core import graph_tools as G
    st = G.run_steps(base, [])
    assert "entrance_valid" in [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]]


def test_search_swaps_the_entry_room(base):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as PA
    from packages.floorplan_core.placement_search import search
    from packages.floorplan_core.placement_rule import rule_pass
    rp = rule_pass(base)
    res = search(base, rp["steps"], max_candidates=40, time_budget_s=20)
    info = res["entrance_swap"]
    assert info["tried"] >= 1 and info["kept"]
    tools = [s["tool"] for s in info["kept"]]
    assert "swap_rooms" in tools   # a door for the balcony may come first (access guard)
    st = G.run_steps(base, rp["steps"] + res["best"]["steps"])
    ok = {c["sensor"]: c["ok"] for c in st["sensors"]["checks"]}
    assert ok["entrance_valid"]
    # keep-best rule: more checks pass than the start, none newly failing, no size worse
    assert PA.beats(res["start"]["sensors"], res["best"]["sensors"])


def test_fix_alone_passes_without_a_model(base):
    from packages.floorplan_core import placement_agent as PA
    tr, _ = PA.run_no_model(base, case="u1", search_opts={"max_candidates": 40, "time_budget_s": 60, "max_depth": 2})
    assert tr["status"] == "solved_by_search"
    assert tr["final_sensors"]["passed"] == tr["final_sensors"]["total"]


def test_no_swap_when_the_entrance_is_valid(base):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_search import _entrance_swaps
    import time
    # the access guard rejects the bare swap (the balcony's door goes to the kitchen node): give the
    # balcony a door to the living room first, as _entrance_swaps does
    steps = [{"tool": "set_connection", "params": {"u": "r_0", "v": "r_5", "type": "door"}},
             {"tool": "swap_rooms", "params": {"a": "r_1", "b": "r_4"}}]
    st = G.run_steps(base, steps)
    assert st["stopped_at"] is None
    ok = {c["sensor"]: c["ok"] for c in st["sensors"]["checks"]}
    assert ok["entrance_valid"]
    # the entrance is valid, so no entry-room mode; other hard checks still fail, so the all-pairs mode runs
    # (2026-11-26, dev/diag; test_label_swap.py covers that stage)
    info = {}
    _entrance_swaps(base, steps, st, time.perf_counter() + 5, info)
    assert info.get("mode") in (None, "all_pairs")
