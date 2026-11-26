"""Unit rules of 2026-11-26 (branch dev/rules): open plan for hall and living, stray halls, balcony frontage."""
from packages.floorplan_core import topo_sensors as TS
from packages.floorplan_core.placement_audit import programme_audit
from packages.floorplan_core.rectangular_arrange import reconcile_edges

MM = 1000.0
P = frozenset


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _ctx(rooms, edges=(), tb=None, room_edges=None):
    plan = {"rooms": [{"id": i, "type": t, "label": t, "polygon": p} for i, t, p in rooms], "edges": list(edges)}
    return TS._build_ctx(plan, room_edges or {}, None, tb, spec={"mm_per_unit": MM})


# -- rule 1: open plan -----------------------------------------------------------------------

def test_hall_living_hall_hall_living_living_open_whatever_the_spec_says():
    types = {"hh": ("hallway", "hallway"), "hl": ("hallway", "living"), "ll": ("living", "living")}
    srcs = [{"u": "A", "v": "B", "connection": 0, "separation": "wall"},
            {"u": "A", "v": "B", "connection": 1, "separation": "door"}]
    for ta, tb in types.values():
        rooms = [{"id": "A", "type": ta}, {"id": "B", "type": tb}]
        for src in srcs:
            edges, rep = reconcile_edges({P(("A", "B"))}, [src], rooms)
            assert edges[0]["connection"] == 2 and edges[0]["separation"] == "open" and rep["dropped_connections"] == []


def test_living_dining_and_hall_dining_keep_their_door():
    door = [{"u": "A", "v": "B", "connection": 1}]
    for ta, tb in (("living", "dining"), ("hallway", "dining")):
        edges, _ = reconcile_edges({P(("A", "B"))}, door, [{"id": "A", "type": ta}, {"id": "B", "type": tb}])
        assert edges[0]["connection"] == 1


def test_common_walls_fails_hall_living_hall_hall_and_not_living_dining():
    for ta, tb, ok in (("hallway", "living", False), ("hallway", "hallway", False),
                       ("living", "dining", True), ("hallway", "dining", True)):
        for e in ({"u": "A", "v": "B", "connection": 0, "separation": "wall"}, {"u": "A", "v": "B", "connection": 1}):
            r = TS.check_common_walls(_ctx([("A", ta, _rect(0, 0, 3, 3)), ("B", tb, _rect(3, 0, 6, 3))], [e]))
            assert r["ok"] is ok, (ta, tb, e)


# -- rule 2: stray hall ----------------------------------------------------------------------

def _hall_plan(private):
    rooms = [("H", "hallway", _rect(0, 0, 8, 1.5)), ("L", "living", _rect(0, 1.5, 8, 5))]
    edges = [{"u": "H", "v": "L", "connection": 2}]
    for i, t in enumerate(private):
        rooms.append((f"R{i}", t, _rect(8 + 3 * i, 0, 11 + 3 * i, 3)))
        edges.append({"u": "H", "v": f"R{i}", "connection": 1})
    return {"rooms": [{"id": i, "type": t, "label": t, "polygon": p} for i, t, p in rooms], "edges": edges}


def test_hall_with_fewer_than_two_private_neighbours_is_stray():
    for private, stray in (([], True), (["bedroom"], True), (["bedroom", "bathroom"], False),
                           (["master_bedroom", "bedroom", "bathroom"], False), (["kitchen", "study"], True)):
        h = TS.hall_measures(_hall_plan(private), MM)[0]
        assert any(w.startswith("stray") for w in h["excess"]) is stray, private


def test_hall_area_over_six_is_a_note_not_a_check():
    obs = {"rooms": {"r_0": {"label": "living", "kind": "whole", "area_m2": 20.0, "norm_area_m2": 15.0},
                     "r_1/circ0a": {"label": "hallway", "kind": "arm", "area_m2": 7.2}}}
    a = programme_audit(obs, {"adjacencies": []}, {"bedrooms": 1, "bathrooms": 1})
    assert any("hall area 7.2 m2 is over 6 m2" in n for n in a["notes"])
    obs["rooms"]["r_1/circ0a"]["area_m2"] = 5.0
    assert not any("hall area" in n for n in programme_audit(obs, {"adjacencies": []}, {"bedrooms": 1, "bathrooms": 1})["notes"])


# -- rule 3: balcony frontage ----------------------------------------------------------------

TB = [(0, 0), (10, 0), (10, 8), (0, 8)]


def _bal(poly, ext_edge):
    rooms = [("B", "balcony", poly), ("L", "living", _rect(0, 2, 6, 8))]
    re = {"B": [{"edge_type": "external", "target_edge_index": ext_edge, "width_m": 2.0}]}
    return TS.check_balcony_frontage(_ctx(rooms, tb=TB, room_edges=re))


def test_balcony_on_its_long_side_passes():
    assert _bal(_rect(0, 0, 5, 2), 0)["ok"]               # 5 x 2 on the south edge (edge 0, horizontal)


def test_balcony_on_its_short_side_only_fails():
    r = _bal(_rect(8, 2, 10, 7), 1)                        # 2 x 5 against the east edge: long side vertical, edge vertical -> long
    assert r["ok"]
    r = _bal(_rect(8, 0, 10, 5), 0)                        # 2 x 5 touching the south edge by its 2 m side
    assert not r["ok"] and r["failing_rooms"] == ["B"]


def test_balcony_l_shape_uses_bounding_rectangle():
    l_poly = [(0, 0), (5, 0), (5, 1), (2, 1), (2, 2), (0, 2)]      # bbox 5 x 2, south run 5 m
    assert _bal(l_poly, 0)["ok"]


def test_balcony_without_contact_or_boundary_is_not_failed_and_registry_has_it():
    rooms = [("B", "balcony", _rect(0, 0, 5, 2))]
    assert TS.check_balcony_frontage(_ctx(rooms, tb=TB))["ok"]
    assert TS.check_balcony_frontage(_ctx(rooms))["skipped"]
    assert ("balcony_frontage", TS.check_balcony_frontage, "hard") in TS.REGISTRY
    assert "balcony_frontage" in TS.GEOMETRIC_SENSORS
