"""kitchen_ratio and kitchen_access (2026-11-24), synthetic plans in metres."""
import pytest

from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.topo_sensors import _build_ctx, check_kitchen_access, check_kitchen_ratio


def _ctx(rooms, edges=()):
    plan = {"rooms": [{"id": i, "label": lab, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}
                      for i, (lab, (x0, y0, x1, y1)) in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges], "entrance": [0, 0, 0, 0]}
    return _build_ctx(plan, {}, None, None, {"mm_per_unit": 1000.0})


@pytest.mark.parametrize("w,ok", [(1.0, True), (2.0, True), (2.1, False), (8.0, False)])
def test_ratio_limit(w, ok):
    r = check_kitchen_ratio(_ctx({"K": ("kitchen", (0, 0, w, 4)), "L": ("living", (9, 0, 13, 4))}))
    assert r["ok"] is ok and bool(r["failing_rooms"]) is (not ok)


def test_living_arms_count_kitchen_arms_do_not():
    arms = {"r_1/primary": ("living", (0, 0, 4, 4)), "r_1/circ0": ("hallway", (4, 0, 5, 4)),
            "r_0": ("kitchen", (6, 0, 8.5, 4))}
    assert check_kitchen_ratio(_ctx(arms))["ratio"] == 0.5
    sw = {"r_1/primary": ("kitchen", (0, 0, 4, 4)), "r_1/circ0": ("hallway", (4, 0, 5, 4)),
          "r_0": ("living", (6, 0, 8.5, 4))}
    r = check_kitchen_ratio(_ctx(sw))
    assert not r["ok"] and r["ratio"] == 1.6 and set(r["failing_rooms"]) == {"r_1/primary", "r_0"}


def test_ratio_skips_without_kitchen_or_living():
    assert check_kitchen_ratio(_ctx({"L": ("living", (0, 0, 4, 4))}))["skipped"]
    assert check_kitchen_ratio(_ctx({"K": ("kitchen", (0, 0, 4, 4))}))["skipped"]


@pytest.mark.parametrize("lab,conn,ok", [("bedroom", 1, False), ("master_bedroom", 1, False),
                                         ("bathroom", 2, False), ("bedroom", 0, True),
                                         ("living", 1, True), ("storage", 1, True), ("balcony", 1, True)])
def test_kitchen_access(lab, conn, ok):
    r = check_kitchen_access(_ctx({"K": ("kitchen", (0, 0, 3, 3)), "X": (lab, (3, 0, 6, 3))}, [("X", "K", conn)]))
    assert r["ok"] is ok and r["pairs"] == ([] if ok else [["X", "K"]])


def _state(adj, labels):
    return {"spec": {"nodes": [{"id": i, "label": x} for i, x in labels.items()],
                     "adjacencies": [{"u": u, "v": v, "connection": c} for u, v, c in adj]},
            "sensors": {"checks": [{"sensor": "kitchen_access", "ok": False, "failing_rooms": ["B"],
                                    "pairs": [["B", "K"]]}]}}


def _t(moves):
    return [[(s["params"]["u"], s["params"]["v"], s["params"]["type"]) for s in m] for m in moves]


def test_door_move_prefers_hall_then_living():
    lab = {"B": "bedroom", "K": "kitchen", "H": "hallway", "L": "living"}
    m = PS._door_moves(_state([("B", "K", 1), ("B", "L", 0), ("B", "H", 0)], lab))
    assert _t(m) == [[("B", "H", "door"), ("B", "K", "wall")], [("B", "L", "door"), ("B", "K", "wall")]]
    m = PS._door_moves(_state([("B", "K", 1), ("B", "H", 1), ("B", "L", 0)], lab))
    assert _t(m) == [[("B", "K", "wall")]]
    assert PS._door_moves(_state([("B", "K", 1)], lab)) == []


def test_door_move_combines_rooms():
    st = _state([("B", "K", 1), ("B", "H", 0), ("W", "K", 1), ("W", "H", 0)],
                {"B": "bedroom", "W": "bathroom", "K": "kitchen", "H": "hallway"})
    st["sensors"]["checks"][0]["pairs"] = [["B", "K"], ["W", "K"]]
    m = PS._door_moves(st)
    assert len(m) == 3 and len(m[0]) == 4 and m[0] == m[1] + m[2]
