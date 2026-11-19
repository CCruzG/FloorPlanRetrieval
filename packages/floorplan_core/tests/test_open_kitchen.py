"""D24 open-kitchen rules (decided 2026-11-19), synthetic plans in metres (mm_per_unit 1000).
Open edge = connection 2, as the daylight test reads it."""
from packages.floorplan_core.topo_sensors import _build_ctx, check_min_room_size


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _check(rooms, edges):
    plan = {"rooms": [{"id": i, "label": lab, "polygon": poly} for i, (lab, poly) in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges],
            "entrance": [0, 0, 0, 0]}
    ctx = _build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0})
    return check_min_room_size(ctx)


def _kitchen_plan(open_x0, open_x1, kitchen=(0, 0, 3.0, 1.5), conn=2):
    """Kitchen under a dining room; the dining room spans x open_x0..open_x1 over the kitchen's top."""
    kx0, ky0, kx1, ky1 = kitchen
    return _check({"K": ("kitchen", _rect(*kitchen)),
                   "D": ("dining", _rect(open_x0, ky1, open_x1, ky1 + 2.5))},
                  [("K", "D", conn)])


def test_open_along_long_side_passes_at_1_2_wide():
    r = _check({"K": ("kitchen", _rect(0, 0, 4.0, 1.3)), "D": ("dining", _rect(0, 1.3, 4.0, 4.0))},
               [("K", "D", 2)])
    assert "K" not in r["failing_rooms"]
    assert r["kitchen_rules"]["K"] == {"rule": "open", "min_edge_mm": 1200, "open_wall_mm": 4000}


def test_open_across_end_fails():
    # same 4.0 x 1.3 kitchen, dining across the short end (wall 1.3 m): 2.4 m rule
    r = _check({"K": ("kitchen", _rect(0, 0, 4.0, 1.3)), "D": ("dining", _rect(4.0, 0, 7.0, 1.3))},
               [("K", "D", 2)])
    assert "K" in r["failing_rooms"] and not r["ok"]
    assert r["kitchen_rules"]["K"]["min_edge_mm"] == 2400


def test_wall_1_7_gets_2_4_and_1_8_gets_1_2():
    # kitchen 3.0 x 1.5: the open wall must be >= 1.8 m (= 60% of 3.0 m)
    short = _kitchen_plan(-1.3, 1.7)
    assert short["kitchen_rules"]["K"]["min_edge_mm"] == 2400 and "K" in short["failing_rooms"]
    long_ = _kitchen_plan(-1.2, 1.8)
    assert long_["kitchen_rules"]["K"]["min_edge_mm"] == 1200 and "K" not in long_["failing_rooms"]


def test_open_wall_1_0_is_judged_as_closed():
    r = _kitchen_plan(-1.0, 1.0)
    assert r["kitchen_rules"]["K"] == {"rule": "closed"}
    assert "K" in r["failing_rooms"]       # 1.5 m wide, 4.5 m2: closed kitchen minimum 6 m2 / 2.4 m


def test_open_kitchen_area_floor_3_5():
    # 3.0 x 1.1 = 3.3 m2: width fine, area under 3.5
    r = _check({"K": ("kitchen", _rect(0, 0, 3.0, 1.1)), "D": ("dining", _rect(0, 1.1, 3.0, 4.0))},
               [("K", "D", 2)])
    assert "K" in r["failing_rooms"]


def test_closed_kitchen_unchanged():
    r = _check({"K": ("kitchen", _rect(0, 0, 4.0, 1.3)), "D": ("dining", _rect(0, 1.3, 4.0, 4.0))},
               [("K", "D", 1)])               # door, not open
    assert r["kitchen_rules"]["K"] == {"rule": "closed"} and "K" in r["failing_rooms"]


def _component(living_h):
    # living 4.0 x living_h at the origin; kitchen strip 1.4 x 3.0 (4.2 m2) to its east,
    # open wall 3.0 m on the kitchen's long side
    return _check({"L": ("living", _rect(0, 0, 4.0, living_h)), "K": ("kitchen", _rect(4.0, 0, 5.4, 3.0))},
                  [("L", "K", 2)])


def test_component_below_20_fails_and_above_passes():
    low = _component(3.6)                      # 14.4 + 4.2 = 18.6 m2 < 20
    assert not low["ok"] and low["failing_rooms"] == ["L", "K"]
    assert "open component" in low["detail"]
    high = _component(4.0)                     # 16.0 + 4.2 = 20.2 m2
    assert high["ok"], high["detail"]
    assert high["kitchen_rules"]["K"]["component"] == "L"


def test_living_alone_gets_no_area_check():
    # 4.0 x 3.6 = 14.4 m2 living, closed kitchen: living area is below 15 -> fails (unchanged rule)
    r = _check({"L": ("living", _rect(0, 0, 4.0, 3.6)), "K": ("kitchen", _rect(4.0, 0, 6.5, 3.0))},
               [("L", "K", 1)])
    assert "L" in r["failing_rooms"]
