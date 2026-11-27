"""balcony_access (2026-11-25): sensor, swap_rooms bathroom rule, search moves. Synthetic."""
import copy

import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.graph_tools import apply
from packages.floorplan_core.topo_sensors import (GEOMETRIC_SENSORS, REGISTRY, _build_ctx,
                                                  check_balcony_access, run_sensors)

from .test_graph_tools import SOURCE, _pair, _rect, _spec


def _ctx(rooms, edges=()):
    plan = {"rooms": [{"id": i, "label": lab, "polygon": _rect(0, 0, 1, 1)} for i, lab in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges], "entrance": [0, 0, 0, 0]}
    return _build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0})


@pytest.mark.parametrize("lab", ["living", "dining", "hallway", "bedroom", "master_bedroom", "study"])
@pytest.mark.parametrize("conn", [1, 2])
def test_access_rooms_pass(lab, conn):
    r = check_balcony_access(_ctx({"B": "balcony", "X": lab}, [("B", "X", conn)]))
    assert r["ok"] and r["failing_rooms"] == []


def test_bathroom_never_counts():
    r = check_balcony_access(_ctx({"B": "balcony", "W": "bathroom"}, [("B", "W", 1)]))
    assert not r["ok"] and r["failing_rooms"] == ["B"] and r["margin"] == -1.0
    # a bathroom door next to a valid door does not fail it
    r = check_balcony_access(_ctx({"B": "balcony", "W": "bathroom", "L": "living"},
                                  [("B", "W", 1), ("B", "L", 1)]))
    assert r["ok"]


def test_no_access_fails():
    r = check_balcony_access(_ctx({"B": "balcony", "L": "living"}, [("B", "L", 0)]))
    assert not r["ok"] and r["failing_rooms"] == ["B"]


def test_kitchen_counts_only_when_open_to_living_or_dining():
    base = {"B": "balcony", "K": "kitchen", "L": "living", "D": "dining", "H": "hallway"}
    ok = check_balcony_access(_ctx(base, [("B", "K", 1), ("K", "L", 2)]))
    assert ok["ok"]
    assert check_balcony_access(_ctx(base, [("B", "K", 1), ("K", "D", 2)]))["ok"]
    closed = check_balcony_access(_ctx(base, [("B", "K", 1), ("K", "L", 1)]))     # door only
    assert not closed["ok"]
    walled = check_balcony_access(_ctx(base, [("B", "K", 1), ("K", "L", 0)]))
    assert not walled["ok"]
    hall = check_balcony_access(_ctx(base, [("B", "K", 1), ("K", "H", 2)]))        # open to hallway only
    assert not hall["ok"]
    alone = check_balcony_access(_ctx(base, [("B", "K", 1)]))
    assert not alone["ok"]


def test_skipped_without_balcony_and_per_balcony():
    r = check_balcony_access(_ctx({"L": "living", "K": "kitchen"}, [("L", "K", 1)]))
    assert r["ok"] and r["skipped"]
    two = check_balcony_access(_ctx({"B1": "balcony", "B2": "balcony", "L": "living"},
                                    [("B1", "L", 1)]))
    assert not two["ok"] and two["failing_rooms"] == ["B2"]


def test_registered_hard_geometry_sensor():
    names = [n for n, _, _ in REGISTRY]
    assert len(names) == 15 and "balcony_access" in names
    assert ("balcony_access", check_balcony_access, "hard") in REGISTRY
    assert "balcony_access" in GEOMETRIC_SENSORS
    plan = {"rooms": [{"id": "B", "label": "balcony", "polygon": _rect(0, 0, 1, 1)}], "edges": []}
    res = run_sensors(plan, {}, None, None, None, layer="topology")
    assert "balcony_access" not in [c["sensor"] for c in res["checks"]]
    geo = run_sensors(plan, {}, None, None, None, layer="geometry")
    assert geo["summary"]["total"] == 14 and "balcony_access" in [c["sensor"] for c in geo["checks"]]


# swap_rooms: a bathroom door to a balcony becomes a wall

def _bal_spec():
    s = _spec(entry="d")
    lab = {"a": "kitchen", "b": "balcony", "c": "bedroom", "d": "living"}
    for n in s["nodes"]:
        n["label"] = lab[n["id"]]
    c = {frozenset(("a", "b")): 1, frozenset(("b", "c")): 1, frozenset(("b", "d")): 2}
    for e in s["adjacencies"]:
        e["connection"] = c[frozenset((e["u"], e["v"]))]
        e.pop("separation", None)
    s["nodes"][2]["label"] = "bathroom"      # c
    return s


def test_swap_rooms_walls_bathroom_balcony_door():
    s = _bal_spec()
    r = apply("swap_rooms", s, {"a": "a", "b": "c"})       # kitchen <-> bathroom: a is now the bathroom
    assert _pair(r.spec, "a", "b")[0]["connection"] == 0 and _pair(r.spec, "b", "c")[0]["connection"] == 1
    assert {"kind": "connection", "u": "a", "v": "b", "from": "door", "to": "wall"} in r.changes
    assert _pair(r.spec, "b", "d")[0]["connection"] == 2
    # the original bathroom door c-b is a kitchen door now: untouched


def test_swap_rooms_leaves_other_doors():
    s = _bal_spec()
    r = apply("swap_rooms", s, {"a": "a", "b": "d"})       # kitchen <-> living: no bathroom lands
    assert _pair(r.spec, "a", "b")[0]["connection"] == 1
    assert [c for c in r.changes if c["kind"] == "connection"] == []


def test_swap_rooms_does_not_touch_unswapped_bathroom_door():
    s = _bal_spec()
    r = apply("swap_rooms", s, {"a": "a", "b": "d"})
    assert _pair(r.spec, "b", "c")[0]["connection"] == 1   # c is a bathroom beside the balcony; not swapped


# search moves

def _state(spec, plan, failing):
    return {"spec": spec, "plan": plan,
            "sensors": {"checks": [{"sensor": "balcony_access", "ok": not failing,
                                    "failing_rooms": failing}]}}


def _plan(rooms):
    return {"rooms": [{"id": i, "polygon": _rect(*g)} for i, g in rooms.items()], "edges": []}


def _search_spec():
    s = _spec(entry="d")
    lab = {"a": "bathroom", "b": "balcony", "c": "living", "d": "dining"}
    for n in s["nodes"]:
        n["label"] = lab[n["id"]]
    s["adjacencies"] = [{"u": "a", "v": "b", "connection": 1}, {"u": "b", "v": "c", "connection": 0},
                        {"u": "b", "v": "d", "connection": 0}]
    return s


def _step(a, b, t):
    return {"tool": "set_connection", "params": {"u": a, "v": b, "type": t}}


def test_balcony_move_door_and_wall_in_order():
    s = _search_spec()
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in SOURCE.items()], "edges": []}
    mv = PS._balcony_moves(_state(s, plan, ["b"]))
    assert mv == [[_step("b", "c", "door"), _step("a", "b", "wall")],
                  [_step("b", "d", "door"), _step("a", "b", "wall")]]


def test_balcony_move_needs_09_m_wall():
    s = _search_spec()
    rooms = {k: v for k, v in SOURCE.items()}
    rooms["c"] = _rect(7, 3.5, 10, 8)          # touches b by 0.5 m
    mv = PS._balcony_moves(_state(s, {"rooms": [{"id": k, "polygon": v} for k, v in rooms.items()],
                                      "edges": []}, ["b"]))
    assert mv == [[_step("b", "d", "door"), _step("a", "b", "wall")]]


def test_balcony_move_hallway_and_bedroom_rank_after_common():
    s = _search_spec()
    lab = {"a": "bedroom", "b": "balcony", "c": "hallway", "d": "dining"}
    for n in s["nodes"]:
        n["label"] = lab[n["id"]]
    s["adjacencies"][0]["connection"] = 0
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in SOURCE.items()], "edges": []}
    mv = PS._balcony_moves(_state(s, plan, ["b"]))
    assert mv == [[_step("b", "d", "door")], [_step("b", "c", "door")], [_step("a", "b", "door")]]


def test_balcony_move_kitchen_route():
    s = _search_spec()
    lab = {"a": "bedroom", "b": "balcony", "c": "kitchen", "d": "living"}
    for n in s["nodes"]:
        n["label"] = lab[n["id"]]
    s["adjacencies"] = [{"u": "a", "v": "b", "connection": 0}, {"u": "b", "v": "c", "connection": 1},
                        {"u": "c", "v": "d", "connection": 0}]
    rooms = {"a": SOURCE["a"], "b": SOURCE["b"], "c": SOURCE["c"], "d": _rect(7, 4, 10, 6)}
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in rooms.items()], "edges": []}
    mv = PS._balcony_moves(_state(s, plan, ["b"]))
    assert mv == [[_step("a", "b", "door")], [_step("c", "d", "open")]]


def test_no_move_when_check_passes():
    s = _search_spec()
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in SOURCE.items()], "edges": []}
    assert PS._balcony_moves(_state(s, plan, [])) == []


def test_repair_applies_balcony_move_when_it_helps(monkeypatch):
    s = _search_spec()
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in SOURCE.items()], "edges": []}
    door = _step("b", "c", "door")

    def fake_run(base, steps):
        fixed = door in steps
        chk = [{"sensor": "balcony_access", "ok": fixed, "failing_rooms": [] if fixed else ["b"]},
               {"sensor": "daylight", "ok": True, "failing_rooms": []}]
        return {"spec": s, "plan": plan, "stopped_at": None, "observation": {"rooms": {}},
                "sensors": {"checks": chk, "summary": {"passed": 1 + fixed, "total": 2, "gates_pass": fixed}}}

    monkeypatch.setattr(PS, "rule_pass", lambda base, steps=None: {"handover": None, "steps": list(steps)})
    monkeypatch.setattr(PS.G, "run_steps", fake_run)
    monkeypatch.setattr(PS.G, "size_shortfalls", lambda sens: {})
    steps, st = PS._repair({}, [])
    assert door in steps and st["sensors"]["summary"]["gates_pass"]
