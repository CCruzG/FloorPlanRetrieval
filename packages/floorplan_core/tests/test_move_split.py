"""move_node_to_cell and split_cell (T3, T4, 2026-11-26) on the two-row Spec of test_graph_tools."""
import copy

import pytest
from shapely.geometry import Polygon

from packages.floorplan_core.graph_tools import GraphToolRejected, apply, observe
from packages.floorplan_core.realise_relative import cell_table, realise, tagged_lines
from packages.floorplan_core.spec import spec_problems
from packages.floorplan_core.tests.test_graph_tools import _spec6

SPLIT = {"cell": "x1:x2,y1:yb1", "axis": "x", "at_m": 6.0}      # cell e, node at x = 5


def _areas(s):
    return {str(r["id"]): round(Polygon(r["polygon"]).area, 6) for r in realise(s)["rooms"]}


def _pairs(s):
    return {frozenset((str(e["u"]), str(e["v"]))): e["connection"] for e in s["adjacencies"]}


def _split():
    return apply("split_cell", _spec6(), SPLIT)


def test_no_extra_lines_no_pins_is_identical():
    s = _spec6()
    assert realise(s) == realise({**s, "extra_lines": [], "cell_overrides": []})


# split_cell

def test_split_adds_a_free_line_and_keeps_every_owner():
    s = _spec6()
    before = copy.deepcopy(s)
    r = apply("split_cell", s, SPLIT)
    assert s == before and spec_problems(r.spec) == []
    assert r.spec["extra_lines"] == [{"id": "x3", "axis": "x", "coord": 6.0}]
    assert _areas(r.spec) == _areas(s)                       # no `to`: the plan is the same
    old, new = cell_table(s), cell_table(r.spec)
    assert len(new) == len(old) + 2                          # the line crosses the whole plan: two rows
    for c in new.values():
        mid = (c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2
        was = next(o for o in old.values() if o["box"][0] < mid[0] < o["box"][2] and o["box"][1] < mid[1] < o["box"][3])
        assert c["owner"] == was["owner"]


def test_split_to_gives_the_half_without_the_node():
    s = _spec6()
    r = apply("split_cell", s, {**SPLIT, "to": "f"})
    a0, a1 = _areas(s), _areas(r.spec)
    assert a1["f"] - a0["f"] == pytest.approx(1.0 * 3.0)     # the strip x 6..7, y 3..6
    assert a0["e"] - a1["e"] == pytest.approx(3.0)
    assert any(c["kind"] == "cell_half" for c in r.changes)
    assert _pairs(r.spec)[frozenset(("e", "f"))] == 0        # the pair still touches: kept


def test_split_to_the_half_with_the_node_side():
    r = apply("split_cell", _spec6(), {"cell": "x1:x2,y1:yb1", "axis": "x", "at_m": 4.0, "to": "d"})
    assert _areas(r.spec)["d"] > _areas(_spec6())["d"]       # the low half (x 3..4) has no node: d takes it


@pytest.mark.parametrize("params", [
    {**SPLIT, "at_m": 3.5}, {**SPLIT, "at_m": 6.5}, {**SPLIT, "axis": "z"}, {**SPLIT, "cell": "zz"},
    {**SPLIT, "to": "nope"}, {**SPLIT, "to": "e"}, {**SPLIT, "to": "a"}, {**SPLIT, "at_m": float("nan")}])
def test_split_rejections(params):
    with pytest.raises(GraphToolRejected):
        apply("split_cell", _spec6(), params)


def test_split_to_needs_a_cell_with_a_node():
    r = _split()
    free = next(k for k, c in cell_table(r.spec).items() if not c["has_node"])
    c = cell_table(r.spec)[free]
    with pytest.raises(GraphToolRejected):
        apply("split_cell", r.spec, {"cell": free, "axis": "y", "at_m": (c["box"][1] + c["box"][3]) / 2, "to": "f"})


def test_free_line_moves_with_set_line_inside_its_neighbours():
    r = _split()
    r2 = apply("set_line", r.spec, {"line": "x3", "coord_m": 5.5})
    assert r2.spec["extra_lines"][0]["coord"] == 5.5
    assert "x3" in observe(r2.spec, realise(r2.spec), {"checks": [], "summary": {}})["lines"]
    assert observe(r2.spec, realise(r2.spec), {"checks": [], "summary": {}})["lines"]["x3"]["free"] is True
    for c in (3.1, 6.95, 6.0):
        with pytest.raises(GraphToolRejected):
            apply("set_line", r.spec, {"line": "x3", "coord_m": c})


# move_node_to_cell

def _moved():
    """f moves to the half of e's cell that holds no node (x 6..7, y 3..6)."""
    r = apply("split_cell", _spec6(), SPLIT)
    cid = next(k for k, c in cell_table(r.spec).items() if c["owner"] == "e" and not c["has_node"])
    return r.spec, cid, apply("move_node_to_cell", r.spec, {"node": "f", "cell": cid})


def test_move_puts_the_node_at_the_cell_centre_and_frees_the_rest():
    s, cid, r = _moved()
    box = cell_table(s)[cid]["box"]
    assert next(n for n in r.spec["nodes"] if n["id"] == "f")["pos"] == [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
    a0, a1 = _areas(s), _areas(r.spec)
    assert a1["f"] == pytest.approx(3.0) and a0["e"] - a1["e"] == pytest.approx(3.0)
    assert a1["c"] - a0["c"] == pytest.approx(9.0)           # f's old 3 x 3 cell: c is the only neighbour
    assert spec_problems(r.spec) == [] and sum(a1.values()) == pytest.approx(sum(a0.values()))
    assert "cell_overrides_missed" not in realise(r.spec)["report"]
    assert not realise(r.spec)["report"]["dropped"] and not realise(r.spec)["report"]["split_regions"]


def test_move_keeps_every_line_coordinate():
    s, _, r = _moved()
    assert tagged_lines(r.spec) == tagged_lines(s)


def test_move_line_without_a_wall_becomes_a_free_line():
    s = _spec6()
    cid = "x2:xb1,y1:yb1"                                      # f's own cell: build a free cell first
    r = apply("split_cell", s, {"cell": cid, "axis": "x", "at_m": 8.5})
    # d's room loses nothing; move c to f's free half: c's wall to f stays, line x2 keeps its coordinate
    free = next(k for k, c in cell_table(r.spec).items() if c["owner"] == "f" and not c["has_node"])
    m = apply("move_node_to_cell", r.spec, {"node": "e", "cell": free, "freed_to": "d"})
    assert tagged_lines(m.spec) == tagged_lines(r.spec)
    walls_left = {w["line"] for e in m.spec["adjacencies"] for w in e["walls"]}
    free_ids = {l["id"] for l in m.spec.get("extra_lines") or []}
    assert {ln for _c, ln in tagged_lines(m.spec)["x"] + tagged_lines(m.spec)["y"]} <= walls_left | free_ids


def test_move_rebuilds_adjacencies_from_contact():
    s, _, r = _moved()
    before, after = _pairs(s), _pairs(r.spec)
    assert after[frozenset(("c", "f"))] == before[frozenset(("c", "f"))]      # kept with its connection
    assert frozenset(("e", "f")) in after
    touch = {frozenset((str(a["id"]), str(b["id"]))) for a in realise(r.spec)["rooms"] for b in realise(r.spec)["rooms"]
             if a["id"] < b["id"] and Polygon(a["polygon"]).boundary.intersection(Polygon(b["polygon"]).boundary).length > 1e-7}
    assert set(after) == touch


def test_move_new_contacts_are_walls():
    s = _spec6()
    r = apply("split_cell", s, {"cell": "x1:x2,yb0:y1", "axis": "x", "at_m": 6.0, "to": "c"})
    cid = next(k for k, c in cell_table(r.spec).items() if c["owner"] == "c" and not c["has_node"] and c["box"][0] == 6.0)
    m = apply("move_node_to_cell", r.spec, {"node": "d", "cell": cid, "freed_to": "a"})
    new = [p for p in _pairs(m.spec) if p not in _pairs(r.spec)]
    assert new and all(_pairs(m.spec)[p] == 0 for p in new)


def test_move_rejections():
    s, cid, _ = _moved()
    held = next(k for k, c in cell_table(s).items() if c["has_node"] and c["owner"] == "c")
    for node, params in (("a", {"cell": cid}),                  # entry room
                         ("f", {"cell": held}), ("f", {"cell": "zz"}), ("zz", {"cell": cid}),
                         ("f", {"cell": cid, "freed_to": "a"})):   # a touches no freed cell of f
        with pytest.raises(GraphToolRejected):
            apply("move_node_to_cell", s, {"node": node, **params})


def test_move_rejects_a_room_of_several_nodes():
    s, cid, _ = _moved()
    s = copy.deepcopy(s)
    next(n for n in s["nodes"] if n["id"] == "d")["room_id"] = "b"
    with pytest.raises(GraphToolRejected, match="several nodes"):
        apply("move_node_to_cell", s, {"node": "b", "cell": cid})


def test_move_donor_stays_whole_and_a_node_cell_is_refused():
    """e owns x 3..4 (free), 4..5.5 (node), 5.5..7 (free) in its row."""
    r = apply("split_cell", _spec6(), {"cell": "x1:x2,y1:yb1", "axis": "x", "at_m": 4.0})
    r = apply("split_cell", r.spec, {"cell": next(k for k, c in cell_table(r.spec).items() if c["box"][0] == 4.0 and c["box"][1] == 3.0),
                                     "axis": "x", "at_m": 5.5})
    cells = cell_table(r.spec)
    ends = [k for k, c in cells.items() if c["owner"] == "e" and not c["has_node"]]
    held = next(k for k, c in cells.items() if c["owner"] == "e" and c["has_node"])
    assert len(ends) == 2
    m = apply("move_node_to_cell", r.spec, {"node": "f", "cell": ends[0]})
    assert not realise(m.spec)["report"]["split_regions"]
    with pytest.raises(GraphToolRejected):
        apply("move_node_to_cell", r.spec, {"node": "f", "cell": held})
