"""walk sensor (2026-11-26): an 800 mm disc walks from the entrance through drawn walls and doors."""
import copy

from packages.floorplan_core import topo_sensors as TS

MM = 1000.0   # test plans are drawn in metres


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _door(cx, cy, vertical, kind="door", w=0.9):
    seg = [(cx, cy - 0.5), (cx, cy + 0.5)] if vertical else [(cx - 0.5, cy), (cx + 0.5, cy)]
    return {"segment": seg, "centre": (cx, cy), "width": w, "kind": kind}


def _plan(with_inner_door=True, conn=0):
    """Hall A (0..4 x 0..4) and bedroom B (4..8 x 0..4); entrance on A's west wall."""
    rooms = [{"id": "A", "type": "hallway", "label": "hallway", "polygon": _rect(0, 0, 4, 4)},
             {"id": "B", "type": "bedroom", "label": "bedroom", "polygon": _rect(4, 0, 8, 4)}]
    doors = [_door(0, 2, True, "entrance")]
    if with_inner_door:
        doors.append(_door(4, 2, True))
    return {"rooms": rooms, "edges": [{"u": "A", "v": "B", "connection": conn}], "doors": doors,
            "entrance": [0, 1.5, 0, 2.5]}


def _walk(plan):
    ctx = TS._build_ctx(plan, {}, None, spec={"mm_per_unit": MM})
    return TS.check_walk(ctx)


def test_walk_passes_through_door():
    r = _walk(_plan(with_inner_door=True, conn=1))
    assert r["ok"] and r["failing_rooms"] == []


def test_walk_passes_through_open_edge():
    r = _walk(_plan(with_inner_door=False, conn=2))
    assert r["ok"]


def test_walk_fails_for_room_cut_off_by_wall():
    r = _walk(_plan(with_inner_door=False, conn=0))
    assert not r["ok"] and r["failing_rooms"] == ["B"]
    assert r["margin"] == -1.0


def test_walk_skipped_without_entrance_door():
    p = _plan()
    p["doors"] = [d for d in p["doors"] if d["kind"] != "entrance"]
    r = _walk(p)
    assert r["ok"] and r.get("skipped")


def test_walk_ignores_balcony():
    p = _plan(with_inner_door=True, conn=1)
    p["rooms"].append({"id": "C", "type": "balcony", "label": "balcony", "polygon": _rect(8, 0, 10, 4)})
    p["edges"].append({"u": "B", "v": "C", "connection": 0})
    assert _walk(p)["ok"]


def test_walk_in_registry_as_hard_geometric():
    assert ("walk", TS.check_walk, "hard") in TS.REGISTRY
    assert "walk" in TS.GEOMETRIC_SENSORS


def test_walk_fail3_still_fails_a_hard_check():
    """test-plate-002 mix 0/0/1/0 u1 rank 5 fix1 (2026-11-26): the living body is joined to its arm by a neck
    under 800 mm. walk judges door access only: the disc cannot pass the neck, so the rooms behind it
    (r_2, r_4) stay unreached; the neck itself is min_room_size's shape rule."""
    import json
    import pathlib
    d = json.loads((pathlib.Path(__file__).parent / "data" / "walk_fail3_plan.json").read_text())
    un = TS.walk_unreached(d["plan"], d["mm"])
    assert {"r_2", "r_4"} <= set(un)
    ctx = TS._build_ctx(d["plan"], {}, None, None, None)
    mrs = TS.check_min_room_size(ctx)
    assert not mrs["ok"] and "r_5/primary" in mrs["shape_rooms"]
    assert "neck 0.76 m" in mrs["detail"]


def _bath_plan(door_x, wide):
    """Hall H (0..8 x 0..3), entrance on its west wall. Bath: strip 0.66 m high (y -0.66..0) from x 0 to 4,
    plus, when `wide`, a 2 m high part above x 1.6..4. The door is in H's north wall at y 0."""
    strip = _rect(0, -0.66, 1.6, 0) if wide else _rect(0, -0.66, 4, 0)
    bath = strip if not wide else [(0, 0), (4, 0), (4, -2.5), (1.6, -2.5), (1.6, -0.66), (0, -0.66)]
    rooms = [{"id": "H", "type": "hallway", "label": "hallway", "polygon": _rect(0, 0, 8, 3)},
             {"id": "R", "type": "bathroom", "label": "bathroom", "polygon": bath}]
    doors = [_door(0, 1.5, True, "entrance"), _door(door_x, 0, False)]
    return {"rooms": rooms, "edges": [{"u": "R", "v": "H", "connection": 1}], "doors": doors,
            "entrance": [0, 1, 0, 2]}


def test_walk_narrow_strip_with_clear_door_passes():
    assert _walk(_bath_plan(0.8, wide=False))["ok"]


def test_walk_room_with_space_behind_a_stub_fails():
    """Camilo 2026-11-26 (case 1): the door sits at the corner and a wall stub leaves the disc no way into
    the room's wide part; the disc standing in the doorway does not make the room reached."""
    r = _walk(_bath_plan(1.1, wide=True))
    assert not r["ok"] and r["failing_rooms"] == ["R"]
