"""F3: touching circulation spaces become one open space in reconcile_edges (both realisers)."""
import json
import logging
import sys
from pathlib import Path

import pytest

from packages.floorplan_core.rectangular_arrange import reconcile_edges

P = frozenset


def _edge(edges, a, b):
    return next(e for e in edges if {e["u"], e["v"]} == {a, b})


def test_two_hallways_without_spec_adjacency_open():
    rooms = [{"id": "A", "type": "hallway"}, {"id": "B", "type": "hallway"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, [], rooms)
    e = _edge(edges, "A", "B")
    assert e["connection"] == 2 and e["separation"] == "open"


def test_circ_ids_open_without_types():
    edges, _ = reconcile_edges({P(("r_4/circ0", "r_4/circ1"))}, [])
    assert _edge(edges, "r_4/circ0", "r_4/circ1")["connection"] == 2


def test_hallway_bedroom_stays_wall():
    rooms = [{"id": "A", "type": "hallway"}, {"id": "B", "type": "bedroom"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, [], rooms)
    assert _edge(edges, "A", "B")["connection"] == 0


def test_spec_set_pair_unchanged():
    rooms = [{"id": "A", "type": "hallway"}, {"id": "B", "type": "dining"}]
    door = [{"u": "A", "v": "B", "connection": 1}]
    edges, _ = reconcile_edges({P(("A", "B"))}, door, rooms)
    assert _edge(edges, "A", "B")["connection"] == 1       # hall-dining: a Spec door is kept
    rooms = [{"id": "A", "type": "hallway"}, {"id": "B", "type": "hallway"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, door, rooms)
    assert _edge(edges, "A", "B")["connection"] == 2       # hall-hall: a door opens (2026-11-26)
    # an explicit wall between two halls opens since 2026-11-26 (test_hall_hall_explicit_wall_opens)


# ── integration: test-plate-001, unit u1 (skipped without the index) ──────────
REPO = Path(__file__).resolve().parents[3]
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"


@pytest.mark.skipif(not (NPZ.exists() and DATA.exists()), reason="index not available")
def test_compose_plate_001_circulation_open():
    sys.path.insert(0, str(REPO))
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(NPZ), data_dir=str(DATA),
                                               logger=logging.getLogger("t"))
    r = S.app.test_client().post("/compose_plate", json={
        "plate_id": "test-plate-001", "mix": {"1B1b": 1, "2B1b": 0, "2B2b": 0, "3B2b": 1},
        "options": {"realiser": "relative"}})
    assert r.status_code == 200
    txt = json.dumps(r.get_json())
    assert '"r_4/circ0"' in txt
    seen = []

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("edges"), list) and isinstance(o.get("rooms"), list):
                for e in o["edges"]:
                    if "/circ" in str(e.get("u")) and "/circ" in str(e.get("v")):
                        seen.append(e)
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(r.get_json())
    assert seen and all(e["connection"] == 2 for e in seen), seen


# Hall rule (Camilo 2026-11-26): a hall never has a wall to a living area or to another hall.

def test_hall_living_touch_opens():
    rooms = [{"id": "H", "type": "hallway"}, {"id": "L", "type": "living"}]
    edges, _ = reconcile_edges({P(("H", "L"))}, [], rooms)
    e = _edge(edges, "H", "L")
    assert e["connection"] == 2 and e["separation"] == "open"


def test_hall_dining_touch_opens():
    rooms = [{"id": "H", "type": "hallway"}, {"id": "D", "type": "dining"}]
    edges, _ = reconcile_edges({P(("H", "D"))}, [], rooms)
    assert _edge(edges, "H", "D")["connection"] == 2


def test_hall_living_door_opens():
    rooms = [{"id": "H", "type": "hallway"}, {"id": "L", "type": "living"}]
    edges, _ = reconcile_edges({P(("H", "L"))}, [{"u": "H", "v": "L", "connection": 1}], rooms)
    assert _edge(edges, "H", "L")["connection"] == 2       # open plan: no door between hall and living (2026-11-26)


def test_hall_living_explicit_wall_opens():
    rooms = [{"id": "H", "type": "hallway"}, {"id": "L", "type": "living"}]
    edges, _ = reconcile_edges({P(("H", "L"))}, [{"u": "H", "v": "L", "connection": 0, "separation": "wall"}], rooms)
    assert _edge(edges, "H", "L")["connection"] == 2       # the Spec wall opens too (2026-11-26)


def test_absorbed_hall_arm_opens_to_remaining_hall():
    # r_4/circ1 became the living nook r_4/nook0 (absorb_hall); it still touches hall r_4/circ0
    rooms = [{"id": "r_4/circ0", "type": "hallway"}, {"id": "r_4/nook0", "type": "living"}]
    edges, _ = reconcile_edges({P(("r_4/circ0", "r_4/nook0"))}, [], rooms)
    assert _edge(edges, "r_4/circ0", "r_4/nook0")["connection"] == 2


def test_hall_hall_explicit_wall_opens():
    rooms = [{"id": "A", "type": "hallway"}, {"id": "B", "type": "hallway"}]
    edges, _ = reconcile_edges({P(("A", "B"))}, [{"u": "A", "v": "B", "connection": 0, "separation": "wall"}], rooms)
    assert _edge(edges, "A", "B")["connection"] == 2
