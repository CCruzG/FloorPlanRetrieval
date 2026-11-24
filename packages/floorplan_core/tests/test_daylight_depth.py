"""D26 daylight and D25 room depth with light intakes (rule decided 2026-11-16).
Plans are built in metres (mm_per_unit 1000) and go through the real ctx builder."""
import pytest

from packages.floorplan_core.topo_sensors import (
    _build_ctx, check_daylight, check_room_depth)
from packages.floorplan_core.topo_signature import exact_room_edges


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _ctx(rooms, edges, boundary, ext_edges, internal_windows=None):
    """rooms {id: (label, polygon)}; edges [(u, v, connection)]; ext_edges: indices of
    boundary edges typed external (the others 'party')."""
    plan = {"rooms": [{"id": i, "label": lab, "polygon": poly} for i, (lab, poly) in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges],
            "entrance": [0, 0, 0, 0]}
    if internal_windows is not None:
        plan["internal_windows"] = internal_windows
    types = ["external" if i in ext_edges else "party" for i in range(len(boundary))]
    re_ = exact_room_edges(plan, boundary, types)
    return _build_ctx(plan, re_, None, boundary, {"mm_per_unit": 1000.0})


def test_l_shaped_room_lit_on_two_sides_passes():
    # L: two 8 m arms, 3 m wide; windows on the south and west edges. The old wall-by-wall
    # rule measured the east wall (x=8) to the west window: 8 m > 6.75 m. Every point
    # is within 3 m of a window, so the intake rule passes.
    L = [[0, 0], [8, 0], [8, 3], [3, 3], [3, 8], [0, 8]]
    ctx = _ctx({"r_0": ("living_room", L)}, [], L, {0, 5})
    assert check_room_depth(ctx)["ok"]
    assert check_daylight(ctx)["ok"]


def test_deep_single_aspect_room_still_fails():
    rect = _rect(0, 0, 3, 12)          # 3 m wide, 12 m deep, window on the south short side only: 56% lit
    ctx = _ctx({"r_0": ("bedroom", rect)}, [], rect, {0})
    r = check_room_depth(ctx)
    assert not r["ok"] and r["failing_rooms"] == ["r_0"]
    assert r["margin"] < 0


def test_coverage_rule_passes_a_marginal_unlit_part():
    # 2026-11-24: pass at 60% of the area within 6.75 m. 3 x 9 m, lit on the short side: 75% lit.
    rect = _rect(0, 0, 3, 9)
    ctx = _ctx({"r_0": ("bedroom", rect)}, [], rect, {0})
    r = check_room_depth(ctx)
    assert r["ok"]
    assert r["margin"] == pytest.approx((6.75 / 9 - 0.60) * 6750, abs=5.0)


def _balcony_plan(conn, internal_windows=None):
    boundary = _rect(0, 0, 6, 4)       # edge 1 = east side (x = 6)
    rooms = {"r_0": ("living_room", _rect(0, 0, 4, 4)), "r_1": ("balcony", _rect(4, 0, 6, 4))}
    return _ctx(rooms, [("r_0", "r_1", conn)], boundary, {1}, internal_windows)


def test_living_lit_through_balcony_door():
    ctx = _balcony_plan(1)
    assert check_daylight(ctx)["ok"]
    d = check_room_depth(ctx)
    assert d["ok"]
    # the 4 x 4 room is fully lit: margin = (1 - 0.60) x 6750
    assert d["margin"] == pytest.approx(0.40 * 6750, abs=1.0)


def test_living_behind_balcony_wall_gets_no_light():
    ctx = _balcony_plan(0)
    r = check_daylight(ctx)
    assert not r["ok"] and r["failing_rooms"] == ["r_0"]
    assert check_room_depth(ctx)["ok"]      # no intake: depth skips it, daylight owns it


def test_internal_window_on_balcony_wall_passes():
    iw = [{"pair": ["r_0", "r_1"], "room": "r_0", "kind": "window", "internal": True}]
    ctx = _balcony_plan(0, iw)
    assert check_daylight(ctx)["ok"]
    assert check_room_depth(ctx)["margin"] == pytest.approx(0.40 * 6750, abs=1.0)


def test_balcony_without_external_contact_gives_no_light():
    boundary = _rect(0, 0, 6, 4)
    rooms = {"r_0": ("living_room", _rect(0, 0, 4, 4)), "r_1": ("balcony", _rect(4, 0, 6, 4))}
    ctx = _ctx(rooms, [("r_0", "r_1", 1)], boundary, set())
    assert not check_daylight(ctx)["ok"]


def test_living_alone_keeps_6750_limit():
    rect = _rect(0, 0, 3, 12)          # 12 m deep: 56% within 6.75 m (it would be 75% within 9 m)
    ctx = _ctx({"r_0": ("living_room", rect)}, [], rect, {0})
    assert not check_room_depth(ctx)["ok"]


def test_open_plan_kitchen_living_gets_9m():
    rect = _rect(0, 0, 3, 8)
    rooms = {"r_0": ("living_room", _rect(0, 0, 3, 4)), "r_1": ("kitchen", _rect(0, 4, 3, 8))}
    plan_edges = [("r_0", "r_1", 2)]
    ctx = _ctx(rooms, plan_edges, rect, {0})
    # kitchen has no own intake; judged with its open-plan component (limit 9 m); living judged alone (4 m)
    assert check_room_depth(ctx)["ok"] and check_daylight(ctx)["ok"]
