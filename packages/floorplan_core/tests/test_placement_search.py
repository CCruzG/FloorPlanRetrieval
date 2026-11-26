"""Placement search (2026-11-20). No network, no model. Needs the retrieval index and the test
boundary library (skipped when absent)."""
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


class Scripted:
    def __init__(self):
        self.calls = []

    def __call__(self, system, messages, tools):
        self.calls.append(messages)
        raise AssertionError("the model must not be called")


@pytest.fixture(scope="module")
def cases():
    import run_placement_agent as R
    return R.build_cases(["001b", "tp002-u1", "tp002-u2"])


@pytest.fixture(scope="module")
def rule(cases):
    from packages.floorplan_core.placement_rule import rule_pass
    return {k: rule_pass(v) for k, v in cases.items()}


@pytest.fixture(scope="module")
def res001b(cases, rule):
    from packages.floorplan_core.placement_search import search
    return search(cases["001b"], rule["001b"]["steps"], time_budget_s=10.0)


def _truly_passes(inputs, steps):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_agent import _tight_rooms
    st = G.run_steps(inputs, steps)
    return (st["stopped_at"] is None and bool(st["sensors"]["summary"]["gates_pass"])
            and not _tight_rooms(st["observation"], plan=st["plan"], spec=st["spec"]))


def test_001b_passes(cases, rule, res001b):
    """001b: the search passes (10 s budget; about 5 s on an idle machine). Steps found
    (2026-11-20): swap_rooms r_2/r_3; set_line y1 8.3744 with the rule's set_t repair; then
    set_connection r_0/circ1-r_3 open. 7/7 sensors, no room under 0.10 m."""
    r = res001b
    assert r["wall_s"] < 12.0 and r["evaluated"] > 0
    assert r["best"]["passes"]
    assert _truly_passes(cases["001b"], rule["001b"]["steps"] + r["best"]["steps"])
    tools = [s["tool"] for s in r["best"]["steps"]]
    assert tools[0] == "swap_rooms" and "set_connection" in tools and "set_line" in tools
    for c in r["candidates"][:5]:
        assert c["passes"] == _truly_passes(cases["001b"], rule["001b"]["steps"] + c["steps"])


def test_deterministic_best(cases, rule):
    from packages.floorplan_core.placement_search import search
    a = search(cases["001b"], rule["001b"]["steps"], max_candidates=8, time_budget_s=120)
    b = search(cases["001b"], rule["001b"]["steps"], max_candidates=8, time_budget_s=120)
    assert a["best"]["steps"] == b["best"]["steps"]
    assert [c["steps"] for c in a["candidates"]] == [c["steps"] for c in b["candidates"]]


def test_tp002_u2_report(cases, rule):
    """tp002-u2: the search alone solves it (set_line then the rule's repair)."""
    from packages.floorplan_core.placement_search import search
    r = search(cases["tp002-u2"], rule["tp002-u2"]["steps"])
    assert r["best"]["passes"]
    assert _truly_passes(cases["tp002-u2"], rule["tp002-u2"]["steps"] + r["best"]["steps"])


def test_session_solved_by_search_never_calls_model(cases):
    from packages.floorplan_core import placement_agent as A
    m = Scripted()
    tr = A.run(cases["tp002-u2"], m, with_image=False, case="tp002-u2")
    assert tr["status"] == "solved_by_search"
    assert m.calls == []
    # tp002-u2 is now solved by the label-swap stage (depth 0, dev/diag), so no depth state is evaluated
    ls = tr["search"]["label_swap"]
    assert tr["search"]["solved"] and (tr["search"]["evaluated"] > 0 or ls["kept"]) and tr["search"]["top"]
    assert tr["steps"][:len(tr["rule"]["steps"])] == tr["rule"]["steps"]
    assert A.replay(cases["tp002-u2"], tr) == tr["final_sensors"]
    assert tr["final_sensors"]["gates_pass"] and tr["reverted"] is False


def test_use_search_false_calls_model(cases):
    from packages.floorplan_core import placement_agent as A
    calls = []

    def model(system, messages, tools):
        calls.append(messages)
        return {"content": [{"type": "tool_use", "id": "t1", "name": "finish",
                             "input": {"status": "stuck", "reason": "x", "why": "w"}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}}

    tr = A.run(cases["tp002-u2"], model, with_image=False, use_search=False)
    assert len(calls) == 1 and tr["search"] is None
    assert tr["status"] == "stuck"


def test_unsolved_search_results_reach_the_model(cases, monkeypatch):
    from packages.floorplan_core import placement_agent as A
    seen = []

    def model(system, messages, tools):
        seen.append(messages[0]["content"][0]["text"])
        return {"content": [{"type": "tool_use", "id": "t1", "name": "finish",
                             "input": {"status": "needs_topology", "reason": "x", "why": "w"}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}}

    tr = A.run(cases["tp002-u1"], model, with_image=False)  # not solved by search
    assert len(seen) == 1 and "Search results" in seen[0]
    assert tr["status"] == "needs_topology"
    assert tr["search"]["evaluated"] > 0 and not tr["search"].get("solved")
