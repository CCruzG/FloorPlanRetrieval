"""Shape part of min_room_size, door-only walk and living walls (2026-11-26)."""
import json
import pathlib

from packages.floorplan_core import topo_sensors as TS
from packages.floorplan_core.rectangular_arrange import reconcile_edges

MM = 1000.0
P = frozenset
DATA = pathlib.Path(__file__).parent / "data"


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _mrs(rooms, edges=()):
    plan = {"rooms": [{"id": i, "type": t, "label": t, "polygon": p} for i, t, p in rooms], "edges": list(edges)}
    return TS.check_min_room_size(TS._build_ctx(plan, {}, None, spec={"mm_per_unit": MM}))


# ── shape: rectangles of a room at least the minimum width, joined along at least that width ──

def test_wide_rectangle_passes_shape():
    r = _mrs([("B", "bedroom", _rect(0, 0, 4, 4))])
    assert r["ok"] and r["shape_rooms"] == []


def test_narrow_strip_kitchen_fails_shape():
    # 0.8 m x 6 m strip: the kind of room the walk pole rule used to call "not reached"
    r = _mrs([("K", "kitchen", _rect(0, 0, 0.8, 6))])
    assert not r["ok"] and r["shape_rooms"] == ["K"] and "part 0.80 m wide" in r["detail"]


def test_l_room_with_wide_legs_passes_shape():
    l_poly = [(0, 0), (6, 0), (6, 3), (3, 3), (3, 6), (0, 6)]      # legs 3 m wide
    r = _mrs([("L", "living", l_poly)])
    assert r["shape_rooms"] == []


def test_living_wing_under_2_4_fails_and_2_4_passes():
    """Camilo 2026-11-26: a living wing is 2.4 m wide at least and joins the rest along 2.4 m at least."""
    l_poly = lambda w: [(0, 0), (6, 0), (6, w), (3.2, w), (3.2, 6), (0, 6)]                                  # noqa: E731
    assert _mrs([("L", "living", l_poly(2.4))])["shape_rooms"] == []
    r = _mrs([("L", "living", l_poly(2.0))])
    assert r["shape_rooms"] == ["L"] and "2.00 m" in r["detail"]


def test_neck_between_two_rectangles_fails_shape():
    # body 4 x 4 and arm 4 x 4 joined along 0.7 m
    # two 4 m blocks joined along a 0.7 m link
    dumb = [(0, 0), (4, 0), (4, 1.65), (5, 1.65), (5, 0), (9, 0), (9, 4), (5, 4), (5, 2.35), (4, 2.35), (4, 4), (0, 4)]
    r = _mrs([("L", "living", dumb)])
    assert not r["ok"] and "neck 0.70 m" in r["detail"]


def test_hall_arm_sub_node_is_not_judged_by_shape():
    rooms = [("r_1/primary", "living", _rect(0, 0, 5, 5)), ("r_1/circ0", "hallway", _rect(5, 0, 5.9, 5))]
    r = _mrs(rooms)
    assert "r_1/circ0" not in r["shape_rooms"]


def test_fail3_neck_is_reported_by_min_room_size():
    d = json.loads((DATA / "walk_fail3_plan.json").read_text())
    r = TS.check_min_room_size(TS._build_ctx(d["plan"], {}, None, None, None))
    assert not r["ok"] and "r_5/primary" in r["shape_rooms"] and "neck 0.76 m" in r["detail"]


# ── walk: door access only ──

def _walk_plan(strip_w, door=True):
    rooms = [{"id": "A", "type": "hallway", "label": "hallway", "polygon": _rect(0, 0, 4, 4)},
             {"id": "S", "type": "kitchen", "label": "kitchen", "polygon": _rect(4, 0, 4 + strip_w, 4)}]
    doors = [{"segment": [(0, 1.5), (0, 2.5)], "centre": (0, 2), "width": 0.9, "kind": "entrance"}]
    if door:
        doors.append({"segment": [(4, 1.5), (4, 2.5)], "centre": (4, 2), "width": 0.9, "kind": "door"})
    return {"rooms": rooms, "edges": [{"u": "A", "v": "S", "connection": 1 if door else 0}], "doors": doors,
            "entrance": [0, 1.5, 0, 2.5]}


def test_walk_reaches_narrow_strip_through_its_door():
    assert TS.walk_unreached(_walk_plan(0.7), MM) == []


def test_walk_flags_narrow_strip_without_door():
    assert TS.walk_unreached(_walk_plan(0.7, door=False), MM) == ["S"]


def test_walk_ignores_door_between_two_other_rooms_at_a_corner():
    # a door at the corner of S's wall belongs to the room it is centred on, not to S
    p = _walk_plan(0.7, door=False)
    p["doors"].append({"segment": [(3.0, 4.0), (3.9, 4.0)], "centre": (3.45, 4.0), "width": 0.9, "kind": "door"})
    assert TS.walk_unreached(p, MM) == ["S"]


# ── living walls ──

def test_same_room_nodes_touching_open():
    rooms = [{"id": "r_1/primary", "type": "living"}, {"id": "r_1/nook0", "type": "living"}]
    edges, _ = reconcile_edges({P(("r_1/primary", "r_1/nook0"))}, [], rooms)
    assert edges[0]["connection"] == 2 and edges[0]["separation"] == "open"


def test_two_living_rooms_touching_open():
    rooms = [{"id": "A", "type": "living"}, {"id": "B", "type": "living"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, [], rooms)
    assert edges[0]["connection"] == 2


def test_living_dining_not_opened():
    rooms = [{"id": "A", "type": "living"}, {"id": "B", "type": "dining"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, [], rooms)
    assert edges[0]["connection"] == 0


def test_hall_arm_and_bedroom_of_one_room_not_opened():
    rooms = [{"id": "r_2/primary", "type": "bedroom"}, {"id": "r_2/circ0", "type": "hallway"}]
    edges, _ = reconcile_edges({P(("r_2/primary", "r_2/circ0"))}, [], rooms)
    assert edges[0]["connection"] == 0


def test_explicit_living_wall_and_door_opened_by_realiser():
    rooms = [{"id": "A", "type": "living"}, {"id": "B", "type": "living"}]
    for src in ({"u": "A", "v": "B", "connection": 0, "separation": "wall"},
                {"u": "A", "v": "B", "connection": 1, "separation": "door"}):
        edges, rep = reconcile_edges({P(("A", "B"))}, [src], rooms)
        assert edges[0]["connection"] == 2 and edges[0]["separation"] == "open"
        assert rep["dropped_connections"] == []


def test_common_walls_fails_wall_and_door_between_living_parts():
    for e in ({"u": "A", "v": "B", "connection": 0, "separation": "wall"},
              {"u": "A", "v": "B", "connection": 1, "separation": "door"},
              {"u": "A", "v": "B", "connection": 1}):
        plan = {"rooms": [{"id": "A", "type": "living", "polygon": _rect(0, 0, 3, 3)},
                          {"id": "B", "type": "living", "polygon": _rect(3, 0, 6, 3)}], "edges": [e]}
        r = TS.check_common_walls(TS._build_ctx(plan, {}, None, spec={"mm_per_unit": MM}))
        assert not r["ok"] and sorted(r["pairs"][0]) == ["A", "B"]
    plan["edges"] = [{"u": "A", "v": "B", "connection": 2, "separation": "open"}]
    assert TS.check_common_walls(TS._build_ctx(plan, {}, None, spec={"mm_per_unit": MM}))["ok"]


def test_common_walls_in_registry_as_hard_geometric():
    assert ("common_walls", TS.check_common_walls, "hard") in TS.REGISTRY
    assert "common_walls" in TS.GEOMETRIC_SENSORS


def test_liv_fixture_three_living_nodes():
    """plan 73079 (app run 2026-11-26_app_6): three living nodes of r_1 (about 7 m2 each) with walls
    between them. The fixture holds the walled state; the realiser opens them, the sensor sees the walls."""
    d = json.loads((DATA / "liv_three_nodes_plan.json").read_text())
    plan = d["plan"]
    ctx = TS._build_ctx(plan, {}, None, spec={"mm_per_unit": d["mm"]})
    r = TS.check_common_walls(ctx)
    assert not r["ok"] and len(r["pairs"]) == 2
    rooms = [{"id": x["id"], "type": x["type"]} for x in plan["rooms"]]
    adj = {P((e["u"], e["v"])) for e in plan["edges"]}
    edges, _ = reconcile_edges(adj, plan["edges"], rooms)
    fixed = dict(plan, edges=edges)
    assert TS.check_common_walls(TS._build_ctx(fixed, {}, None, spec={"mm_per_unit": d["mm"]}))["ok"]


def _living_pairs(edges, plan):
    kind = {x["id"]: x["type"] for x in plan["rooms"]}
    return [e for e in edges if "/" in f"{e['u']}{e['v']}" and e["u"].split("/")[0] == e["v"].split("/")[0]
            and "hallway" not in (kind[e["u"]], kind[e["v"]])]


def test_liv_fixture_all_living_connections_open_after_realiser():
    for name, walls in (("liv_three_nodes_plan.json", 2), ("liv_door_between_parts_plan.json", 2)):
        d = json.loads((DATA / name).read_text())
        plan = d["plan"]
        ctx = lambda p: TS._build_ctx(p, {}, None, spec={"mm_per_unit": d["mm"]})        # noqa: E731
        assert len(TS.check_common_walls(ctx(plan))["pairs"]) == walls
        rooms = [{"id": x["id"], "type": x["type"]} for x in plan["rooms"]]
        edges, _ = reconcile_edges({P((e["u"], e["v"])) for e in plan["edges"]}, plan["edges"], rooms)
        pairs = _living_pairs(edges, plan)
        assert pairs and all(e["connection"] == 2 and e.get("separation") == "open" for e in pairs)
        assert TS.check_common_walls(ctx(dict(plan, edges=edges)))["ok"]
