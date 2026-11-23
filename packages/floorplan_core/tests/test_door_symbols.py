"""Door swing symbols (T8): one source for the swing rule."""
import importlib
import json
import math
import sys
from pathlib import Path

import pytest

from packages.floorplan_core.doors import derive_doors, door_symbols
from packages.floorplan_core.generate import generate
from packages.floorplan_core.tests.test_spec import _good_spec

MM = 10000.0


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _rooms():
    return [{"id": "liv", "type": "living", "polygon": _rect(0.0, 0.0, 0.5, 0.4)},
            {"id": "bed", "type": "bedroom", "polygon": _rect(0.5, 0.0, 1.0, 0.4)},
            {"id": "hall", "type": "hallway", "polygon": _rect(0.0, 0.4, 1.0, 0.45)}]


BND = _rect(0, 0, 1, 0.45)


def _syms(edges, entrance=None, rooms=None):
    rooms = rooms or _rooms()
    doors, _ = derive_doors(rooms, edges, BND, entrance, MM)
    return doors, door_symbols(rooms, doors, MM)


def _side_room(rooms, d, sym):
    """Room containing the point just past the door centre along the swing direction."""
    from shapely.geometry import Point, Polygon
    pt = Point(d["centre"][0] + sym["n"][0] * 0.01, d["centre"][1] + sym["n"][1] * 0.01)
    for r in rooms:
        if Polygon(r["polygon"]).contains(pt):
            return r["id"]
    return None


def test_entrance_swings_into_the_unit():
    doors, syms = _syms([], entrance=[0.5, 0.45, 0.5, 0.45])
    assert len(doors) == 1 and len(syms) == 1
    assert _side_room(_rooms(), doors[0], syms[0]) == "hall"


def test_bedroom_living_door_swings_into_bedroom():
    doors, syms = _syms([{"u": "liv", "v": "bed", "connection": 1}])
    assert len(syms) == 1
    assert _side_room(_rooms(), doors[0], syms[0]) == "bed"
    # order of u and v in the edge does not matter
    doors, syms = _syms([{"u": "bed", "v": "liv", "connection": 1}])
    assert _side_room(_rooms(), doors[0], syms[0]) == "bed"


def test_door_without_adjacent_room_gets_no_symbol():
    doors = [{"u": "x", "v": "y", "kind": "internal", "centre": [5.0, 5.0], "width_mm": 900.0,
              "wall": [[4.0, 5.0], [6.0, 5.0]]}]
    assert door_symbols(_rooms(), doors, MM) == []


def test_symbol_geometry():
    doors, syms = _syms([{"u": "liv", "v": "bed", "connection": 1},
                         {"u": "hall", "v": "bed", "connection": 1}], entrance=[0.5, 0.45, 0.5, 0.45])
    assert len(syms) == len(doors) == 3
    for s in syms:
        d = doors[s["door_index"]]
        a, b = d["wall"]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        wx, wy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        # hinge on the wall line, half a door width from the centre
        off = (s["hinge"][0] - a[0]) * -wy + (s["hinge"][1] - a[1]) * wx
        assert abs(off) < 1e-9
        assert math.isclose(math.hypot(s["hinge"][0] - d["centre"][0], s["hinge"][1] - d["centre"][1]),
                            d["width_mm"] / MM / 2, rel_tol=1e-9)
        assert math.isclose(s["w"], d["width_mm"] / MM, rel_tol=1e-9)
        assert math.isclose(math.hypot(*s["u"]), 1.0) and math.isclose(math.hypot(*s["n"]), 1.0)
        assert abs(s["u"][0] * s["n"][0] + s["u"][1] * s["n"][1]) < 1e-9
        json.dumps(s)


def test_generate_carries_door_syms():
    p = generate(_good_spec())
    assert "door_syms" in p and len(p["door_syms"]) <= len(p["doors"])
    assert p["door_syms"] == door_symbols(p["rooms"], p["doors"], p["frame"]["mm_per_unit"])
    json.dumps(p["door_syms"])


CRITIQUE = Path(__file__).resolve().parents[6] / "experiments" / "critique"


def test_parity_with_critique_pairs():
    if not CRITIQUE.is_dir():
        pytest.skip("experiments/critique not found")
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(CRITIQUE))
        pairs = importlib.import_module("pairs")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pairs.py not importable: {exc}")
    finally:
        sys.path[:] = saved
    mm = pairs.MM_PER_UNIT
    rooms = _rooms()
    doors, _ = derive_doors(rooms, [{"u": "liv", "v": "bed", "connection": 1},
                                    {"u": "hall", "v": "bed", "connection": 1}],
                            BND, [0.5, 0.45, 0.5, 0.45], mm)
    ref = pairs.door_symbols({"rooms": rooms}, doors)
    got = door_symbols(rooms, doors, mm)
    assert len(ref) == len(got) == len(doors)
    for r, g in zip(ref, got):
        for k in ("hinge", "u", "n"):
            assert r[k] == pytest.approx(g[k], abs=1e-9)
        assert r["w"] == pytest.approx(g["w"], abs=1e-9)
