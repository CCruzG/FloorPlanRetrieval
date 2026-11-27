"""hall_width (2026-11-25): clear width of a hallway part by opening over the hall and the rooms it
is open to. Synthetic, metres (mm_per_unit 1000)."""
import pytest

from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.room_norms import HALL_CLEAR_MM, HALL_NECK_LOST_M2, MINIMUM_SIZES
from packages.floorplan_core.topo_sensors import (GEOMETRIC_SENSORS, REGISTRY, _build_ctx,
                                                  check_hall_width, hall_clear_mm)

from .test_graph_tools import _rect


def _ctx(rooms, edges=()):
    plan = {"rooms": [{"id": i, "label": lab, "polygon": poly} for i, (lab, poly) in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges], "entrance": [0, 0, 0, 0]}
    return _build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0})


def test_constants_are_separate_from_the_generator_demand():
    assert HALL_CLEAR_MM == 1000 and HALL_NECK_LOST_M2 == 0.05
    assert MINIMUM_SIZES["hallway"]["min_edge"] == 900            # feeds generation and its baselines


def test_wide_hall_passes_narrow_hall_fails():
    ok = check_hall_width(_ctx({"h": ("hallway", _rect(0, 0, 1.2, 5)), "b": ("bedroom", _rect(1.2, 0, 4, 5))}))
    assert ok["ok"] and ok["failing_rooms"] == []
    bad = check_hall_width(_ctx({"h": ("hallway", _rect(0, 0, 0.8, 5)), "b": ("bedroom", _rect(0.8, 0, 4, 5))}))
    assert not bad["ok"] and bad["failing_rooms"] == ["h"] and bad["margin"] < 0
    assert 790 <= bad["clear_mm"]["h"] <= 810 and bad["lost_m2"]["h"] == pytest.approx(4.0, abs=0.01)


def test_long_side_open_to_living_is_not_a_neck():
    rooms = {"h": ("hallway", _rect(0, 0, 0.8, 5)), "l": ("living", _rect(0.8, 0, 5, 5))}
    assert check_hall_width(_ctx(rooms, [("h", "l", 2)]))["ok"]
    assert not check_hall_width(_ctx(rooms, [("h", "l", 0)]))["ok"]       # a wall between: still a neck
    assert not check_hall_width(_ctx(rooms, [("h", "l", 1)]))["ok"]       # a door is not an open edge


def test_neck_into_living_fails_end_on():
    rooms = {"h": ("hallway", _rect(0, 0, 0.8, 3)), "l": ("living", _rect(0, 3, 5, 8))}
    r = check_hall_width(_ctx(rooms, [("h", "l", 2)]))
    assert not r["ok"]                                        # open only through its 0.8 m short end


def test_small_loss_is_tolerated():
    rooms = {"h": ("hallway", _rect(0, 0, 1.2, 5)), "b": ("bedroom", _rect(1.2, 0, 4, 5))}
    assert check_hall_width(_ctx(rooms))["ok"]
    assert hall_clear_mm(_ctx(rooms), "h") == HALL_CLEAR_MM


def test_skipped_without_hallway_and_registered():
    r = check_hall_width(_ctx({"b": ("bedroom", _rect(0, 0, 4, 5))}))
    assert r["ok"] and r["skipped"]
    assert ("hall_width", check_hall_width, "hard") in REGISTRY and "hall_width" in GEOMETRIC_SENSORS


def test_arm_of_its_room_joins_the_primary():
    rooms = {"r/primary": ("living", _rect(1, 0, 6, 5)), "r/circ0": ("hallway", _rect(0, 0, 1, 5))}
    assert check_hall_width(_ctx(rooms, [("r/primary", "r/circ0", 2)]))["ok"]


def test_search_moves_widen_the_hall():
    obs = {"rooms": {"h": {"bbox_m": [0.8, 5.0], "min_side_m": 0.8, "min_edge_m": 0.9, "pos_m": [0.4, 2.5]}},
           "walls": [{"id": "w1", "axis": "x", "degenerate": False, "fixed": False, "pair": ["h", "b"],
                      "line": "x1", "coord_m": 0.8}],
           "cells": {}}
    chk = {"sensor": "hall_width", "ok": False, "failing_rooms": ["h"], "clear_mm": {"h": 800}}
    mv = PS._hall_width_moves({"sensors": {"checks": [chk]}, "observation": obs})
    assert mv == [{"tool": "set_line", "params": {"line": "x1", "coord_m": 1.01}}]
