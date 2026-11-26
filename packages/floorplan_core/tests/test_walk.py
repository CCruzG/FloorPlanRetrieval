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


def test_walk_fail3_living_arm_does_not_count_as_reached():
    """test-plate-002 mix 0/0/1/0 u1 rank 5 fix1 (2026-11-26): the disc reaches a thin arm of r_5/primary
    (4 m2 of core) but cannot enter its living body; the room must count as unreached."""
    import json
    import pathlib
    d = json.loads((pathlib.Path(__file__).parent / "data" / "walk_fail3_plan.json").read_text())
    un = TS.walk_unreached(d["plan"], d["mm"])
    assert "r_5/primary" in un
    assert {"r_2", "r_4", "r_5/stor0"} <= set(un)
