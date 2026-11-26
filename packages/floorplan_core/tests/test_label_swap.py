"""Programme audit and the label-swap search (2026-11-26, branch dev/diag). Unit: the 2B1b unit of
Camilo's app test (agent run 2026-11-26_app_8, plan 5749): a 17 m2 balcony in the large west cell,
master bedroom 11.6 m2 at the bottom left, windowless kitchen 4.4 m2 beside the living room. The app
inputs were not stored; the fixture is rebuilt from the plan id and the picture (rooms match the
run's digest to 0.1 m2). No model. Needs the retrieval index."""
import json
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
FIX = REPO / "tests/fixtures/app8_2b1b_balcony_mbed.json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
pytestmark = pytest.mark.skipif(not (NPZ.exists() and FIX.exists()), reason="index or fixture missing")


@pytest.fixture(scope="module")
def base():
    return json.loads(FIX.read_text())


@pytest.fixture(scope="module")
def fixed(base):
    from packages.floorplan_core.placement_rule import rule_pass
    return rule_pass(base)["steps"]


def _audit(base, steps):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as PA
    return PA.audit_of(G.run_steps(base, steps), base)


# -- A: programme audit ------------------------------------------------------------------------

def test_audit_reads_the_balcony_share_and_the_type_target(base, fixed):
    a = _audit(base, fixed)
    assert a["unit_type"] == "2B1b" and a["target_m2"] == 65.0 and a["min_m2"] == 50.0
    assert a["gap_m2"] < 0 and 55 < a["total_m2"] < 62
    bal = next(r for r in a["rooms"] if r["label"] == "balcony")
    assert bal["share"] > 0.25 and bal["target_m2"] == 4.0
    names = {x["name"]: x for x in a["ratios"]}
    assert names["BAL/LIV"]["over"] and names["BAL/LIV"]["limit"] == 0.53 and names["BAL/LIV"]["kind"] == "note"
    assert names["BATH/LIV"]["kind"] == "hard" and not names["BATH/LIV"]["over"]
    assert not names["BED/MBED"]["over"]
    d = {x["label"]: x for x in a["donors"]}
    assert "balcony" in d and d["balcony"]["excess_m2"] > 5 and d["balcony"]["gives_to"]
    assert any("balcony" in n and "%" in n for n in a["notes"])


def test_audit_types_and_ratio_limits():
    from packages.floorplan_core.placement_audit import RATIO_LIMITS, TYPE_TARGETS, unit_type
    assert unit_type({"bedrooms": 3, "bathrooms": 2}) == "3B2b"
    assert TYPE_TARGETS["1B1b"][1] == 50.0 and TYPE_TARGETS["2B2b"][1] == 72.0 and TYPE_TARGETS["3B2b"][1] == 90.0
    assert RATIO_LIMITS[2]["BAL/LIV"] == (0.53, "note") and RATIO_LIMITS[3]["KIT/LIV"] == (0.39, "note")
    assert "BAL/LIV" not in RATIO_LIMITS[1]


def test_audit_is_in_the_digest_first(base, fixed):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_digest import observe_digest
    st = G.run_steps(base, fixed)
    d = observe_digest(st["observation"], None, st["spec"], requirements=base["requirements"])
    assert d.startswith("PROGRAMME AUDIT") and "BAL/LIV" in d and "STATE sensors" in d
    assert observe_digest(st["observation"], None, st["spec"]).startswith("STATE sensors")


# -- B: label swaps in the search ------------------------------------------------------------------

def test_swap_order_puts_oversized_with_undersized_first(base, fixed):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_search import _swap_order
    st = G.run_steps(base, fixed)
    pairs = [("r_0", "r_1"), ("r_1", "r_2"), ("r_3", "r_5")]
    order = _swap_order(st, pairs)
    assert order[0] == ("r_1", "r_2")      # master bedroom (short) takes the balcony's large region


def test_search_tries_balcony_master_swap_and_kitchen_opening(base, fixed):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as PA
    from packages.floorplan_core.placement_search import _entrance_swaps
    start = G.run_steps(base, fixed)
    info = {}
    res = _entrance_swaps(base, fixed, start, time.perf_counter() + 40, info)
    assert info["tried"] >= 5 and info["mode"] == "all_pairs"
    assert res is not None
    steps = res[0][len(fixed):]
    swaps = [s["params"] for s in steps if s["tool"] == "swap_rooms"]
    assert any({p["a"], p["b"]} == {"r_1/primary", "r_2"} for p in swaps)       # BAL <-> MBED
    assert any(s["tool"] == "set_connection" and s["params"]["type"] == "open"
               and {s["params"]["u"], s["params"]["v"]} == {"r_3", "r_4/primary"} for s in steps)  # KIT open to LIV
    assert PA.beats(PA._summary(start["sensors"]), PA._summary(res[1]["sensors"]))     # the keep-best rule


def test_kitchen_open_alone_when_the_kitchen_fails_daylight(base, fixed):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_search import _kitchen_open_variants
    st = G.run_steps(base, fixed)
    v = _kitchen_open_variants(st, [])
    assert v and all(len(x) == 1 and x[0]["params"]["type"] == "open" for x in v)


def test_no_label_swap_when_every_hard_check_passes(base):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_search import _entrance_swaps
    start = G.run_steps(base, [])
    start["sensors"] = dict(start["sensors"], summary=dict(start["sensors"]["summary"], gates_pass=True))
    start["sensors"]["checks"] = [dict(c, ok=True) for c in start["sensors"]["checks"]]
    assert _entrance_swaps(base, [], start, time.perf_counter() + 5) is None


def test_all_pairs_stage_obeys_its_caps(base, fixed):
    """The all-pairs stage stops after `max_pairs` pairs or `max_s` seconds (defaults LABEL_SWAP_PAIRS,
    LABEL_SWAP_S); 0 means no cap. info["capped"] says it was cut."""
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_search as S
    start = G.run_steps(base, fixed)
    small, free = {}, {}
    S._entrance_swaps(base, fixed, start, time.perf_counter() + 60, small, max_pairs=1, max_s=0)
    S._entrance_swaps(base, fixed, start, time.perf_counter() + 60, free, max_pairs=0, max_s=0)
    assert small["capped"] is True and free["capped"] is False
    assert small["tried"] < free["tried"]
    assert S.LABEL_SWAP_PAIRS == 8 and S.LABEL_SWAP_S == 5.0
