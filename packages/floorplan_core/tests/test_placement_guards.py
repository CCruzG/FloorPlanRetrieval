"""t range, programme sensor, step guard and size shortfall (2026-11-25)."""
import pytest

from packages.floorplan_core.graph_tools import (
    _displacement_problem, displaced_nodes, size_worse, t_bounds)
from packages.floorplan_core.placement_agent import best_partial
from packages.floorplan_core.topo_sensors import _build_ctx, check_min_room_size, check_programme


def _sq(x, w=4, h=4):
    return [[x, 0], [x + w, 0], [x + w, h], [x, h]]


NODES = [{"id": "r_0", "label": "living", "kind": "whole", "pos": [2, 2]},
         {"id": "r_1", "label": "kitchen", "kind": "whole", "pos": [6, 2]}]


def _ctx(rooms, nodes=NODES):
    return _build_ctx({"rooms": rooms, "edges": []}, {}, None, spec={"nodes": nodes, "mm_per_unit": 1000.0})


def _room(i, lab, poly):
    return {"id": i, "type": lab, "polygon": poly}


def test_t_bounds_inherited():
    assert t_bounds({"t": 0.5}) == (0.02, 0.98)
    assert t_bounds({"t": -0.2}) == (-0.2, 0.98)      # may come back, may not go further out
    assert t_bounds({"t": 1.1}) == (0.02, 1.1)


def test_programme():
    full = [_room("r_0", "living", _sq(0)), _room("r_1", "kitchen", _sq(4))]
    assert check_programme(_ctx(full))["ok"]
    r = check_programme(_ctx(full[:1]))
    assert not r["ok"] and r["failing_rooms"] == ["r_1"] and "kitchen 0 of 1" in r["detail"]
    # a label lost while both ids stay
    r = check_programme(_ctx([full[0], _room("r_1", "living", _sq(4))]))
    assert not r["ok"]
    # a hall arm is part of a room, not a room
    arm = NODES + [{"id": "r_0/circ0", "label": "hallway", "kind": "circ", "pos": [1, 1]}]
    assert check_programme(_ctx(full, arm))["ok"]
    assert check_programme(_ctx(full, []))["skipped"]


def test_displacement_guard():
    spec = {"nodes": NODES}
    ok = displaced_nodes(spec, {"rooms": [_room("r_0", "living", _sq(0)), _room("r_1", "kitchen", _sq(4))]})
    gone = displaced_nodes(spec, {"rooms": [_room("r_0", "living", _sq(0, 8))]})
    out = displaced_nodes(spec, {"rooms": [_room("r_0", "living", _sq(0, 7)), _room("r_1", "kitchen", _sq(7))]})
    assert ok == (set(), set()) and gone == ({"r_1"}, set()) and out == (set(), {"r_1"})
    assert _displacement_problem(ok, ok) is None
    assert "drops r_1" in _displacement_problem(ok, gone)
    assert "pushes r_1" in _displacement_problem(ok, out)
    assert _displacement_problem(out, out) is None          # already displaced before the step
    assert "drops r_1" in _displacement_problem(out, gone)


def test_shortfalls_and_size_worse():
    c = _ctx([_room("r_0", "bathroom", _sq(0, 1.0, 2.0))])
    r = check_min_room_size(c)
    assert r["shortfalls"] == {"bathroom": [pytest.approx(1.5)]}   # usable 2.0 of 3.5 m2
    assert size_worse({"a": [1.0]}, {"a": [1.0]}) == []
    assert size_worse({"a": [1.0]}, {}) == []
    assert size_worse({"a": [2.0]}, {"b": [1.0]}) == []                # traded for a smaller one
    assert size_worse({"a": [1.0]}, {"b": [2.0]})                      # total grew
    assert size_worse({"a": [1.0], "b": [3.0]}, {"a": [1.5]})          # total fell, a got worse
    assert size_worse({}, {"a": [0.2]})


def test_best_partial_size():
    def s(p, failing, short):
        return {"passed": p, "total": 10, "shortfalls": short,
                "failing": [{"sensor": f, "failing_rooms": []} for f in failing]}
    s0 = s(8, ["min_room_size", "kitchen_ratio"], {"master_bedroom": [6.5]})
    bad = {"sensors": s(9, ["min_room_size"], {"master_bedroom": [8.6]}), "steps": [1]}
    good = {"sensors": s(9, ["min_room_size"], {"master_bedroom": [6.0]}), "steps": [2]}
    res = {"start": {"sensors": s0}, "candidates": [bad, good]}
    assert best_partial(res)["steps"] == [2]
    assert best_partial({**res, "candidates": [bad]}) is None


@pytest.mark.parametrize("rules,edge,area", [
    ({"rule": "open", "min_edge_mm": 1200}, 1.2, 3.5),
    ({"rule": "open", "min_edge_mm": 2400}, 2.4, 3.5),
    ({"rule": "closed"}, 2.4, 6.0)])
def test_observe_open_kitchen_minimum(rules, edge, area):
    """The margin checks read the minimum the sensor used: an open kitchen may be 1.2 m wide."""
    from packages.floorplan_core.graph_tools import observe
    from packages.floorplan_core.placement_agent import _tight_rooms
    spec = {"boundary": [[0, 0], [8, 0], [8, 4], [0, 4]], "mm_per_unit": 1000.0, "adjacencies": [],
            "nodes": [{"id": "r_1", "label": "kitchen", "kind": "whole", "pos": [6, 0.7]}],
            "demands": {"r_1": {"min_edge": 2400, "min_area": 6_000_000}}}
    plan = {"rooms": [_room("r_1", "kitchen", _sq(4, 4, 1.5))], "edges": []}
    sensors = {"summary": {}, "checks": [{"sensor": "min_room_size", "ok": True, "failing_rooms": [],
                                          "kitchen_rules": {"r_1": rules}}]}
    o = observe(spec, plan, sensors)
    assert (o["rooms"]["r_1"]["min_edge_m"], o["rooms"]["r_1"]["min_area_m2"]) == (edge, area)
    assert ("r_1" in _tight_rooms(o, plan=plan, spec=spec)) == (edge > 1.4)


# access guard (2026-11-26)

def _chk(name, ok, rooms):
    return {"sensor": name, "ok": ok, "failing_rooms": rooms}


def test_access_regression_new_unreachable_room_rejected():
    from packages.floorplan_core.graph_tools import access_regression
    before = {"checks": [_chk("walk", True, []), _chk("reachability", True, [])]}
    after = {"checks": [_chk("walk", False, ["r_2"]), _chk("reachability", True, [])]}
    assert "walk" in access_regression(before, after) and "r_2" in access_regression(before, after)
    after = {"checks": [_chk("walk", True, []), _chk("reachability", False, ["r_3"])]}
    assert "reachability" in access_regression(before, after)


def test_access_regression_old_failure_not_held_against_step():
    from packages.floorplan_core.graph_tools import access_regression
    before = {"checks": [_chk("walk", False, ["r_2"])]}
    assert access_regression(before, {"checks": [_chk("walk", False, ["r_2"])]}) is None
    assert access_regression(before, {"checks": [_chk("walk", False, ["r_2", "r_5"])]}) is not None
    assert access_regression(before, {"checks": [_chk("walk", True, [])]}) is None
