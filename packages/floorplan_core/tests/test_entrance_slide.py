"""entrance_clear and slide_entrance (2026-11-25). Synthetic, metres (mm_per_unit 1000), 10 x 6
boundary; the corridor edge is edge 0 along y = 0."""
import copy

import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.graph_tools import GraphToolRejected, apply
from packages.floorplan_core.doors import derive_doors
from packages.floorplan_core.spec import spec_problems
from packages.floorplan_core.topo_sensors import (GEOMETRIC_SENSORS, REGISTRY, _build_ctx,
                                                  check_entrance_clear, entrance_opening)

from .test_graph_tools import BOUNDARY, _rect, _spec


def _plan(rooms, at, edges=()):
    """rooms {id: (label, polygon)}; the entrance door is drawn by derive_doors at x = at."""
    rl = [{"id": i, "type": lab, "label": lab, "polygon": poly} for i, (lab, poly) in rooms.items()]
    doors, un = derive_doors(rl, [], BOUNDARY, [at, 0, at, 0], 1000.0)
    return {"rooms": rl, "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges],
            "entrance": [at, 0, at, 0], "doors": doors,
            "frame": {"boundary": BOUNDARY, "edge_types": [], "mm_per_unit": 1000.0}, "report": {"doors_unplaced": un}}


def _check(plan):
    return check_entrance_clear(_build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0}))


ROOMS = {"h": ("hallway", _rect(0, 0, 4, 3)), "k": ("kitchen", _rect(4, 0, 7, 3)),
         "b": ("bedroom", _rect(7, 0, 10, 3)), "r": ("living", _rect(0, 3, 10, 6))}


def test_opening_inside_one_room_passes():
    r = _check(_plan(ROOMS, 2.0))
    assert r["ok"] and r["main_label"] == "hallway" and r["opening"]["at_m"] == 2.0


def test_opening_over_a_wall_fails_and_names_both_rooms():
    r = _check(_plan(ROOMS, 4.0))
    assert not r["ok"] and set(r["failing_rooms"]) == {"h", "k"} and r["margin"] < 0
    assert "spans more than one room" in r["detail"]


def test_entrance_mainly_in_kitchen_is_not_a_failure_and_is_reported():
    r = _check(_plan(ROOMS, 5.5))
    assert r["ok"] and r["main_label"] == "kitchen"


def test_edge_of_the_opening_touching_a_wall_exactly_passes():
    assert _check(_plan(ROOMS, 4.4))["ok"] is False                 # 5 cm of the door in the hallway
    assert _check(_plan(ROOMS, 4.45))["ok"] and _check(_plan(ROOMS, 3.55))["ok"]


def test_skipped_without_an_entrance_door_and_registered():
    plan = _plan(ROOMS, 2.0)
    plan["doors"] = []
    r = _check(plan)
    assert r["ok"] and r["skipped"]
    assert ("entrance_clear", check_entrance_clear, "hard") in REGISTRY and "entrance_clear" in GEOMETRIC_SENSORS
    assert entrance_opening(_plan(ROOMS, 2.0))["width_mm"] == 900.0


# the tool

def _slide_spec(at=5.0):
    s = _spec()
    s["edge_types"] = ["facing_corridor", "external", "external", "external"]
    s["entrance"] = [at, 0, at, 0]
    return s


def test_slide_accepts_and_keeps_the_spec_valid():
    s = _slide_spec()
    before = copy.deepcopy(s)
    r = apply("slide_entrance", s, {"at_m": 2.0})
    assert s == before and r.spec["entrance"] == [2.0, 0.0, 2.0, 0.0]
    assert spec_problems(r.spec) == [] and r.changes[0]["kind"] == "entrance"
    assert G.entrance_at_m(r.spec) == pytest.approx(2.0)


@pytest.mark.parametrize("at,why", [(0.5, "outside"), (9.5, "outside"), (5.0, "no-op"), (float("nan"), "finite")])
def test_slide_rejects(at, why):
    with pytest.raises(GraphToolRejected) as ei:
        apply("slide_entrance", _slide_spec(), {"at_m": at})
    assert why in ei.value.reason


def test_slide_range_keeps_door_and_jambs_on_the_edge():
    s = _slide_spec()
    apply("slide_entrance", s, {"at_m": 0.55})
    apply("slide_entrance", s, {"at_m": 9.45})
    with pytest.raises(GraphToolRejected):
        apply("slide_entrance", s, {"at_m": 0.54})


def test_slide_rejects_an_entrance_off_the_corridor_edge_and_no_corridor_edge():
    s = _slide_spec()
    s["entrance"] = [10, 3, 10, 3]
    with pytest.raises(GraphToolRejected) as ei:
        apply("slide_entrance", s, {"at_m": 2.0})
    assert "not on the facing_corridor edge" in ei.value.reason
    s2 = _slide_spec()
    s2["edge_types"] = ["external"] * 4
    with pytest.raises(GraphToolRejected) as ei:
        apply("slide_entrance", s2, {"at_m": 2.0})
    assert "no facing_corridor edge" in ei.value.reason


def test_private_room_landing_is_rejected_after_realisation():
    assert G.entrance_problem(_plan(ROOMS, 8.5)).startswith("the entrance would open into b (bedroom)")
    assert G.entrance_problem(_plan(ROOMS, 2.0)) is None
    assert G.entrance_problem(_plan(ROOMS, 5.5)) is None            # kitchen is allowed


def test_stretches_order_hallway_living_then_kitchen_and_skip_private():
    rooms = {"h": ("hallway", _rect(0, 0, 2.5, 3)), "k": ("kitchen", _rect(2.5, 0, 4.5, 3)),
             "l": ("living", _rect(4.5, 0, 7, 3)), "b": ("bedroom", _rect(7, 0, 10, 3)),
             "t": ("living", _rect(0, 3, 10, 6))}
    st = G.entrance_stretches(_slide_spec(2.5), _plan(rooms, 2.5))
    assert [(r["room"], r["label"]) for r in st] == [("h", "hallway"), ("l", "living"), ("k", "kitchen")]
    assert [r["at_m"] for r in st] == [1.25, 5.75, 3.5]
    # a stretch under the door minimum is dropped
    rooms["h"] = ("hallway", _rect(0, 0, 0.9, 3))
    rooms["k"] = ("kitchen", _rect(0.9, 0, 4.5, 3))
    assert [r["label"] for r in G.entrance_stretches(_slide_spec(2.5), _plan(rooms, 2.5))] == ["living", "kitchen"]


def test_search_slide_moves_only_when_an_entrance_sensor_fails():
    rooms = {"h": ("hallway", _rect(0, 0, 4, 3)), "k": ("kitchen", _rect(4, 0, 7, 3)),
             "l": ("living", _rect(7, 0, 10, 3))}
    plan, spec = _plan(rooms, 4.0), _slide_spec(4.0)
    fail = {"sensors": {"checks": [{"sensor": "entrance_clear", "ok": False}]}, "spec": spec, "plan": plan}
    assert [m["params"]["at_m"] for m in PS._slide_moves(fail)] == [2.0, 8.5, 5.5]
    ok = {"sensors": {"checks": [{"sensor": "entrance_clear", "ok": True}]}, "spec": spec, "plan": plan}
    assert PS._slide_moves(ok) == []
