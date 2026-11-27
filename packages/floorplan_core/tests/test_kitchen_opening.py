"""Kitchen opening (2026-11-25): companion openings in run_steps, kitchen_open_gaps, the search
move and its guard. Synthetic, metres. Kitchen a, hallway b, living c, dining d."""
import copy

import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.graph_tools import apply, kitchen_companions
from packages.floorplan_core.topo_sensors import kitchen_open_gaps

from .test_graph_tools import _pair, _rect, _spec

LAB = {"a": "kitchen", "b": "hallway", "c": "living", "d": "dining"}


def _kspec(conns=(0, 0, 0)):
    s = _spec(entry="b")
    for n in s["nodes"]:
        n["label"] = LAB[n["id"]]
    s["adjacencies"] = [{"u": "a", "v": "b", "connection": conns[0]},
                        {"u": "a", "v": "c", "connection": conns[1]},
                        {"u": "a", "v": "d", "connection": conns[2]}]
    return s


def _plan(rooms):
    return {"rooms": [{"id": i, "polygon": _rect(*g)} for i, g in rooms.items()], "edges": []}


# kitchen (0,0)-(4,3). Hallway left, living above (4 m), dining right.
WIDE = {"a": (0, 0, 4, 3), "b": (-1, 0, 0, 3), "c": (0, 3, 4, 6), "d": (4, 0, 7, 3)}


def _open_step(s, other="b"):
    return apply("set_connection", s, {"u": "a", "v": other, "type": "open"})


def test_companions_open_every_common_room_by_12_m():
    s = _kspec()
    res = _open_step(s)
    out = kitchen_companions(res.spec, _plan(WIDE), {"u": "a", "v": "b", "type": "open"})
    assert [(c["u"], c["v"], c["from"], c["to"], c["companion"]) for c in out["changes"]] == \
        [("a", "c", "wall", "open", True), ("a", "d", "wall", "open", True)]
    assert out["warnings"] == []
    assert [_pair(res.spec, "a", x)[0]["connection"] for x in "bcd"] == [2, 2, 2]


def test_companion_under_12_m_is_skipped_with_reason():
    s = _kspec()
    res = _open_step(s)
    plan = _plan({**WIDE, "d": (4, 2.2, 7, 5)})            # touches the kitchen by 0.8 m
    out = kitchen_companions(res.spec, plan, {"u": "a", "v": "b", "type": "open"})
    assert [c["v"] for c in out["changes"]] == ["c"]
    assert len(out["warnings"]) == 1 and out["warnings"][0].startswith("kitchen_companion_skipped:a-d:")
    assert "0.80 m" in out["warnings"][0]
    assert _pair(res.spec, "a", "d")[0]["connection"] == 0


def test_companion_not_touching_is_skipped():
    s = _kspec()
    res = _open_step(s)
    out = kitchen_companions(res.spec, _plan({**WIDE, "d": (9, 9, 10, 10)}), {"u": "a", "v": "b", "type": "open"})
    assert "not touching" in out["warnings"][0]


def test_door_becomes_open_and_open_stays():
    s = _kspec((0, 1, 2))
    res = apply("set_connection", s, {"u": "a", "v": "b", "type": "open"})
    out = kitchen_companions(res.spec, _plan(WIDE), {"u": "a", "v": "b", "type": "open"})
    assert [(c["v"], c["from"]) for c in out["changes"]] == [("c", "door")]


def test_only_kitchen_to_common_room_triggers():
    s = _kspec()
    for n in s["nodes"]:
        if n["id"] == "b":
            n["label"] = "bedroom"
    res = apply("set_connection", s, {"u": "a", "v": "b", "type": "door"})
    assert kitchen_companions(res.spec, _plan(WIDE), {"u": "a", "v": "b", "type": "door"}) \
        == {"changes": [], "warnings": []}                      # kitchen to bedroom
    s2 = _kspec()
    res2 = apply("set_connection", s2, {"u": "a", "v": "c", "type": "open"})
    # living-dining open edge: the kitchen is not part of the step
    s2["adjacencies"].append({"u": "c", "v": "d", "connection": 0})
    assert kitchen_companions(res2.spec, _plan(WIDE), {"u": "c", "v": "d", "type": "open"}) \
        == {"changes": [], "warnings": []}


def test_living_open_triggers_hallway_companion():
    s = _kspec()
    res = apply("set_connection", s, {"u": "a", "v": "c", "type": "open"})
    out = kitchen_companions(res.spec, _plan(WIDE), {"u": "a", "v": "c", "type": "open"})
    assert [c["v"] for c in out["changes"]] == ["b", "d"]       # hallway wall is 3 m


def test_deterministic():
    runs = []
    for _ in range(2):
        res = _open_step(_kspec())
        runs.append(kitchen_companions(res.spec, _plan(WIDE), {"u": "a", "v": "b", "type": "open"}))
    assert runs[0] == runs[1]


# run_steps: the step record shows the companions and the step is not rejected (stubbed realiser)

def test_run_steps_records_companions(monkeypatch):
    s = _kspec()
    plan = _plan(WIDE)
    sens = {"summary": {"passed": 1, "total": 1, "gates_pass": True, "soft_score": 0}, "checks": []}
    monkeypatch.setattr(G, "build_spec", lambda b: {"spec": s, "options": {}, "boundary": None,
                                                    "resolved_types": None, "requirements": None,
                                                    "warnings": [], "connections_applied": []})
    monkeypatch.setattr(G, "realise_and_score", lambda spec, *a: (plan, {}, sens))
    monkeypatch.setattr(G, "observe", lambda *a: {})
    monkeypatch.setattr(G, "displaced_nodes", lambda spec, plan: (set(), set()))
    st = G.run_steps({}, [{"tool": "set_connection", "params": {"u": "a", "v": "b", "type": "open"}}])
    e = st["log"][0]
    assert e["rejected"] is None and st["stopped_at"] is None
    assert [c.get("companion") for c in e["changes"]] == [None, True, True]
    assert [_pair(st["spec"], "a", x)[0]["connection"] for x in "bcd"] == [2, 2, 2]


# kitchen_open_gaps and the search move

NO_D = {**WIDE, "d": (9, 9, 10, 10)}


def _gplan(rooms, edges):
    p = _plan(rooms)
    p["edges"] = [{"u": u, "v": v, "connection": c} for u, v, c in edges]
    for r in p["rooms"]:
        r["label"] = LAB[r["id"]]
    return p


def test_gap_found_when_open_to_hall_walled_from_living():
    gaps = kitchen_open_gaps(_gplan(NO_D, [("a", "b", 2), ("a", "c", 0)]), 1000.0)
    assert [(g["kitchen"], g["partner"], g["connection"]) for g in gaps] == [("a", "c", 0)]
    assert gaps[0]["wall_mm"] == pytest.approx(4000.0, abs=1.0)


@pytest.mark.parametrize("edges,rooms", [
    ([("a", "b", 2), ("a", "c", 2)], NO_D),                              # open to living too
    ([("a", "b", 0), ("a", "c", 0)], NO_D),                              # closed kitchen stays
    ([("a", "b", 1), ("a", "c", 0)], NO_D),                              # door to hall only
    ([("a", "b", 2), ("a", "c", 0)], {**NO_D, "c": (3, 3, 4.1, 6)}),     # touches by 1.0 m
])
def test_no_gap(edges, rooms):
    assert kitchen_open_gaps(_gplan(rooms, edges), 1000.0) == []


def test_gap_counts_door_and_missing_edge_and_dining():
    g = kitchen_open_gaps(_gplan(WIDE, [("a", "b", 2), ("a", "c", 1)]), 1000.0)
    assert [(x["partner"], x["connection"]) for x in g] == [("c", 1), ("d", None)]


def test_search_move_and_guard_order():
    s = _kspec((2, 0, 0))
    st = {"spec": s, "plan": _gplan(WIDE, [("a", "b", 2), ("a", "c", 0), ("a", "d", 0)])}
    mv = PS._kitchen_open_moves(st)
    step = lambda o: [{"tool": "set_connection", "params": {"u": "a", "v": o, "type": "open"}}]
    assert mv == [step("c"), step("d")]
    # the move is offered last-but-cells and marked guarded
    st["observation"] = {"rooms": {}}
    st["sensors"] = {"checks": []}
    tagged = [(m, g) for m, g in PS._tagged_moves(st) if g]
    assert [m for m, _ in tagged] == mv


def test_closed_kitchen_gets_no_move():
    s = _kspec((0, 0, 0))
    st = {"spec": s, "plan": _gplan(WIDE, [("a", "b", 0), ("a", "c", 0)])}
    assert PS._kitchen_open_moves(st) == []
