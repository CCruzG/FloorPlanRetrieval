"""Balcony doors are sliding doors (2026-11-24): wide, centred on the shared wall, no swing."""
import pytest

from packages.floorplan_core.doors import derive_doors, door_symbols

MM = 1000.0  # 1 plan unit = 1 m


def _rooms():
    # living 5 x 4, balcony 5 x 1.5 along its north side
    return [{"id": "liv", "type": "living", "polygon": [[0, 0], [5, 0], [5, 4], [0, 4]]},
            {"id": "bal", "type": "balcony", "polygon": [[0, 4], [5, 4], [5, 5.5], [0, 5.5]]},
            {"id": "bed", "type": "bedroom", "polygon": [[5, 0], [8, 0], [8, 4], [5, 4]]}]


@pytest.mark.parametrize("conn", [1, 2])
def test_balcony_edge_gets_a_wide_centred_sliding_door(conn):
    doors, unplaced = derive_doors(_rooms(), [{"u": "liv", "v": "bal", "connection": conn}], None, None, MM)
    assert not unplaced and len(doors) == 1
    d = doors[0]
    assert d["kind"] == "sliding"
    assert d["width_mm"] == pytest.approx(2400.0)          # 5 m wall: capped at 2400
    assert d["centre"] == pytest.approx([2.5, 4.0])


def test_short_balcony_wall_keeps_the_jambs():
    rooms = _rooms()
    rooms[1]["polygon"] = [[0, 4], [2, 4], [2, 5.5], [0, 5.5]]   # 2 m shared wall
    doors, _ = derive_doors(rooms, [{"u": "liv", "v": "bal", "connection": 1}], None, None, MM)
    assert doors[0]["width_mm"] == pytest.approx(1600.0)    # 2000 - 2 x 200


def test_other_doors_unchanged_and_open_edges_without_balcony_get_none():
    doors, _ = derive_doors(_rooms(), [{"u": "liv", "v": "bed", "connection": 1},
                                       {"u": "liv", "v": "bal", "connection": 0}], None, None, MM)
    assert [d["kind"] for d in doors] == ["internal"] and doors[0]["width_mm"] == 900.0
    doors, _ = derive_doors(_rooms(), [{"u": "liv", "v": "bed", "connection": 2}], None, None, MM)
    assert doors == []


def test_sliding_symbol_has_no_swing():
    rooms = _rooms()
    doors, _ = derive_doors(rooms, [{"u": "liv", "v": "bal", "connection": 1},
                                    {"u": "liv", "v": "bed", "connection": 1}], None, None, MM)
    syms = door_symbols(rooms, doors, MM)
    sl = [s for s in syms if s.get("kind") == "sliding"]
    assert len(sl) == 1 and sl[0]["w"] == pytest.approx(2.4)
    assert sl[0]["hinge"] == pytest.approx([1.3, 4.0])     # one jamb; u runs along the wall
    assert abs(sl[0]["u"][0]) == pytest.approx(1.0)
    assert len([s for s in syms if s.get("kind") != "sliding"]) == 1
