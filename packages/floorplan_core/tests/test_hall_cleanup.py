"""Hall cleanup (2026-11-25): hall_measures, absorb_hall, the excess rules. Synthetic, metres."""
import copy

import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core.graph_tools import GraphToolRejected, absorb_targets, apply
from packages.floorplan_core.room_norms import HALL_EXCESS_MAX_DOORS, HALL_EXCESS_SHORT_M
from packages.floorplan_core.spec import spec_problems
from packages.floorplan_core.topo_sensors import hall_measures

from .test_graph_tools import _pair, _rect, _spec


def _plan(rooms, edges):
    return {"rooms": [{"id": i, "label": lab, "polygon": poly} for i, (lab, poly) in rooms.items()],
            "edges": [{"u": u, "v": v, "connection": c} for u, v, c in edges]}


def test_constants():
    assert HALL_EXCESS_SHORT_M == 2.0 and HALL_EXCESS_MAX_DOORS == 1


def test_hall_measures_short_side_and_ratio():
    rooms = {"l": ("living", _rect(0, 0, 4, 3)), "h": ("hallway", _rect(4, 0, 6.9, 3.3))}
    m = hall_measures(_plan(rooms, [("l", "h", 0)]), 1000.0)
    assert len(m) == 1 and m[0]["hall"] == "h" and m[0]["short_m"] == pytest.approx(2.9, abs=0.01)
    assert m[0]["area_m2"] == pytest.approx(9.57, abs=0.01) and m[0]["ratio_to_living"] == pytest.approx(0.8, abs=0.01)
    assert m[0]["excess"] and "short side" in m[0]["excess"][0]
    thin = hall_measures(_plan({"l": rooms["l"], "h": ("hallway", _rect(4, 0, 5.2, 3.3))}, [("l", "h", 0)]), 1000.0)
    assert thin[0]["excess"] == []


def test_hall_that_serves_one_room_and_is_open_to_living_is_excess():
    rooms = {"l": ("living", _rect(0, 0, 4, 3)), "h": ("hallway", _rect(4, 0, 5.2, 3)),
             "b": ("bathroom", _rect(4, 3, 5.2, 5)), "d": ("bedroom", _rect(5.2, 0, 8, 3))}
    one = hall_measures(_plan(rooms, [("l", "h", 2), ("h", "b", 1)]), 1000.0)[0]
    assert one["serves"] == ["b"] and one["open_to"] == ["l"] and one["excess"]
    two = hall_measures(_plan(rooms, [("l", "h", 2), ("h", "b", 1), ("h", "d", 1)]), 1000.0)[0]
    assert two["serves"] == ["b", "d"] and two["excess"] == []
    closed = hall_measures(_plan(rooms, [("l", "h", 0), ("h", "b", 1)]), 1000.0)[0]
    assert closed["excess"] == []                          # not open to living: no reason by doors


def _hall_spec(conn=2, label_h="hallway"):
    s = _spec(entry="b")
    lab = {"a": "bathroom", "b": "living", "c": "kitchen", "d": label_h}
    for n in s["nodes"]:
        n["label"] = lab[n["id"]]
    return s                                                # b-d connection 2 (open), a-b door, b-c wall


def test_absorb_makes_the_hall_part_of_the_living_room():
    s = _hall_spec()
    before = copy.deepcopy(s)
    r = apply("absorb_hall", s, {"hall": "d"})
    assert s == before and spec_problems(r.spec) == []
    ids = {n["id"]: n for n in r.spec["nodes"]}
    assert "d" not in ids and "b" not in ids and ids["b/primary"]["kind"] == "primary"
    nook = ids["b/nook0"]
    assert nook["label"] == "living" and nook["kind"] == "nook" and nook["room_id"] == ids["b/primary"]["room_id"]
    assert _pair(r.spec, "b/primary", "b/nook0")[0]["connection"] == 2         # the open edge stays
    assert r.spec["entry_room"] == "b/primary"
    assert r.spec["demands"] == {} or "d" not in r.spec["demands"]
    assert {c["kind"] for c in r.changes} >= {"node_label", "node_id"}


def test_absorb_into_dining_and_a_second_nook():
    s = _hall_spec()
    s["nodes"][1]["label"] = "dining"
    assert absorb_targets(s, "d") == ["b"]
    r = apply("absorb_hall", s, {"hall": "d"})
    assert next(n for n in r.spec["nodes"] if n["id"] == "b/nook0")["label"] == "dining"


@pytest.mark.parametrize("edit,why", [
    (lambda s: _pair(s, "b", "d")[0].update(connection=0), "not open to a living or dining room"),
    (lambda s: _pair(s, "b", "d")[0].update(connection=1), "not open to a living or dining room"),
    (lambda s: s["nodes"][3].update(label="bedroom"), "not a hallway node"),
    (lambda s: s["nodes"][1].update(label="kitchen"), "not open to a living or dining room"),
])
def test_absorb_rejects(edit, why):
    s = _hall_spec()
    edit(s)
    with pytest.raises(GraphToolRejected) as ei:
        apply("absorb_hall", s, {"hall": "d"})
    assert why in ei.value.reason


def test_absorbed_part_follows_the_room_label_in_a_swap():
    s = apply("absorb_hall", _hall_spec(), {"hall": "d"}).spec
    s2 = apply("swap_rooms", s, {"a": "b/primary", "b": "c"}).spec
    lab = {n["id"]: n["label"] for n in s2["nodes"]}
    assert lab["b/primary"] == "kitchen" and lab["b/nook0"] == "kitchen" and lab["c"] == "living"
