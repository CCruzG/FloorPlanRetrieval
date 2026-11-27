"""door_fits (2026-11-25): sensor, the one door-minimum constant, search moves. Synthetic, metres."""
import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.doors import DEFAULTS, derive_doors
from packages.floorplan_core.room_norms import DOOR_MIN_WALL_MM, OPEN_EDGE_MIN_WALL_OTHER_MM
from packages.floorplan_core.topo_sensors import (GEOMETRIC_SENSORS, REGISTRY, _build_ctx,
                                                  _door_candidates, check_door_fits)

from .test_graph_tools import _common_spec, _rect


def _ctx(unplaced, edges, labels=None, report=True):
    labels = labels or {"a": "bedroom", "b": "hallway", "c": "living"}
    plan = {"rooms": [{"id": i, "label": lab, "polygon": _rect(0, 0, 1, 1)} for i, lab in labels.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges], "entrance": [0, 0, 0, 0]}
    if report:
        plan["report"] = {"doors_unplaced": unplaced}
    return _build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0})


def test_pass_when_every_door_is_placed():
    r = check_door_fits(_ctx([], [("a", "b", 1)]))
    assert r["ok"] and r["failing_rooms"] == [] and r["pairs"] == []


def test_fail_lists_pair_and_wall_length():
    un = [{"u": "a", "v": "b", "segment_mm": 796.0, "reason": "shared wall shorter than 1000 mm"}]
    r = check_door_fits(_ctx(un, [("a", "b", 1)]))
    assert not r["ok"] and r["failing_rooms"] == ["a", "b"] and r["margin"] == -1.0
    assert r["pairs"] == [["a", "b", 796.0]] and "796 mm" in r["detail"]


def test_entrance_entry_is_left_out():
    un = [{"u": "entrance", "v": None, "segment_mm": 600.0, "reason": "boundary edge shorter than 700 mm"}]
    assert check_door_fits(_ctx(un, [("a", "b", 1)]))["ok"]


def test_only_door_edges_count():
    un = [{"u": "a", "v": "c", "segment_mm": 500.0, "reason": "x"}]
    assert check_door_fits(_ctx(un, [("a", "c", 2)]))["ok"]      # an open edge has no door


def test_skipped_without_report_a_retrieved_plan():
    r = check_door_fits(_ctx([], [("a", "b", 1)], report=False))
    assert r["ok"] and r["skipped"]


def test_registered_hard_geometry_sensor():
    assert ("door_fits", check_door_fits, "hard") in REGISTRY and "door_fits" in GEOMETRIC_SENSORS


# one constant

def test_one_door_minimum_for_realiser_tools_and_access():
    assert DOOR_MIN_WALL_MM == 1000 and DEFAULTS["door_min_wall_mm"] == DOOR_MIN_WALL_MM
    assert OPEN_EDGE_MIN_WALL_OTHER_MM == 900                    # non-door openings keep 900
    s = _common_spec()
    for wall_m, door_ok in ((0.95, False), (1.0, True)):
        plan = {"rooms": [{"id": "a", "polygon": _rect(0, 0, 4, 3)},
                          {"id": "b", "polygon": _rect(4 - wall_m, 3, 4, 7)}]}
        why = G.connection_wall_problem(s, plan, {"u": "a", "v": "b", "type": "door"})
        assert (why is None) == door_ok
        rooms = [{"id": "a", "type": "bedroom", **plan["rooms"][0]}, {"id": "b", "type": "hallway", **plan["rooms"][1]}]
        doors, un = derive_doors(rooms, [{"u": "a", "v": "b", "connection": 1}], None, None, 1000.0)
        assert (len(doors) == 1) == door_ok and (not un) == door_ok
        # access door candidates (check_access_typed) agree
        ctx = _build_ctx({"rooms": [{"id": "a", "label": "bedroom", "polygon": plan["rooms"][0]["polygon"]},
                                    {"id": "b", "label": "hallway", "polygon": plan["rooms"][1]["polygon"]}],
                          "edges": [{"u": "a", "v": "b", "connection": 0}], "entrance": [0, 0, 0, 0]},
                         {}, None, None, {"mm_per_unit": 1000.0})
        assert (_door_candidates(ctx, "a", {"hallway"}) == ["b"]) == door_ok
    # a 0.95 m open edge between non-common rooms is still allowed (900 rule)
    s2 = _common_spec()
    s2["nodes"][0]["label"] = "storage"
    plan = {"rooms": [{"id": "a", "polygon": _rect(0, 0, 4, 3)}, {"id": "b", "polygon": _rect(3.05, 3, 4, 7)}]}
    assert G.connection_wall_problem(s2, plan, {"u": "a", "v": "b", "type": "open"}) is None


def test_balcony_sliding_door_keeps_its_own_width_rule():
    rooms = [{"id": "a", "type": "living", "polygon": _rect(0, 0, 4, 3)},
             {"id": "b", "type": "balcony", "polygon": _rect(0, 3, 4, 5)}]
    doors, un = derive_doors(rooms, [{"u": "a", "v": "b", "connection": 1}], None, None, 1000.0)
    assert un == [] and doors[0]["kind"] == "sliding" and doors[0]["width_mm"] == 2400.0
    short = [{"id": "a", "type": "living", "polygon": _rect(0, 0, 4, 3)},
             {"id": "b", "type": "balcony", "polygon": _rect(3.1, 3, 4, 5)}]
    doors, un = derive_doors(short, [{"u": "a", "v": "b", "connection": 1}], None, None, 1000.0)
    assert doors == [] and len(un) == 1 and un[0]["segment_mm"] == pytest.approx(900.0)


# search moves

def _state(pair, spec, plan_rooms, lines=None):
    plan = {"rooms": [{"id": i, "polygon": g} for i, g in plan_rooms.items()], "edges": []}
    chk = {"sensor": "door_fits", "ok": False, "failing_rooms": list(pair[:2]), "pairs": [list(pair)]}
    return {"sensors": {"checks": [chk]}, "spec": spec, "plan": plan,
            "observation": {"lines": lines or {}}}


def test_door_fit_moves_wall_is_guarded_and_widen_is_outward():
    s = _common_spec()
    rooms = {"a": _rect(0, 0, 4, 3), "b": _rect(3.5, 3, 7, 7)}                      # 0.5 m shared on y = 3
    lines = {"x1": {"axis": "x", "fixed": False, "walls": [], "coord_m": 3.5, "range_m": [2.0, 6.0], "range_empty": False},
             "x2": {"axis": "x", "fixed": True, "walls": [], "coord_m": 4.0, "range_m": [4.0, 4.0], "range_empty": False}}
    mv = PS._door_fit_moves(_state(("a", "b", 500.0), s, rooms, lines))
    walls = [m for m, g in mv if g]
    assert walls == [[PS._step("a", "b", "wall")]]
    widen = [m[0]["params"] for m, g in mv if not g and m[0]["tool"] == "set_line"]
    assert widen == [{"line": "x1", "coord_m": 2.98}]       # the end at 3.5 moves out by 1.0 - 0.5 + 0.02
