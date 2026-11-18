"""Relative realiser (2026-11-17): attach_walls, line building, cell assignment, dropped
node, split region, the `walls` Spec field. Rooms are rectangles in a 10 x 6 boundary."""
import copy

import pytest
from shapely.geometry import Polygon

from packages.floorplan_core.generate import generate
from packages.floorplan_core.realise_relative import assign_cells, line_coordinates, realise
from packages.floorplan_core.spec import build_options, spec_problems, validate_spec
from packages.floorplan_core.spec_walls import attach_walls

BOUNDARY = [[0, 0], [10, 0], [10, 6], [0, 6]]


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _spec(pos=None):
    pos = pos or {"a": [1.5, 2], "b": [5, 2], "c": [8.5, 2], "d": [5, 5]}
    return {
        "boundary": copy.deepcopy(BOUNDARY), "edge_types": None, "mm_per_unit": 1000.0,
        "nodes": [{"id": k, "room_id": k, "kind": "whole", "label": "bedroom", "pos": list(v)}
                  for k, v in pos.items()],
        "adjacencies": [{"u": "a", "v": "b", "connection": 1}, {"u": "b", "v": "c", "connection": 0},
                        {"u": "b", "v": "d", "connection": 2}],
        "demands": {}, "boundary_demands": {}, "entrance": None, "entry_room": None,
        "precedence": [],
    }


SOURCE = {"a": _rect(0, 0, 3, 4), "b": _rect(3, 0, 7, 4), "c": _rect(7, 0, 10, 4),
          "d": _rect(3, 4, 7, 6)}


def _walls(spec, u, v):
    return next(e for e in spec["adjacencies"] if (e["u"], e["v"]) == (u, v))["walls"]


def _room(plan, rid):
    return Polygon(next(r["polygon"] for r in plan["rooms"] if r["id"] == rid))


# attach_walls

def test_attach_walls_fields_and_no_mutation():
    spec = _spec()
    before = copy.deepcopy(spec)
    out = attach_walls(spec, SOURCE, BOUNDARY)
    assert spec == before                      # input untouched
    ab, bc, bd = _walls(out, "a", "b"), _walls(out, "b", "c"), _walls(out, "b", "d")
    assert ab[0]["axis"] == "x" and ab[0]["t"] == pytest.approx((3 - 1.5) / (5 - 1.5))
    assert bc[0]["axis"] == "x" and bd[0]["axis"] == "y"
    assert len({ab[0]["line"], bc[0]["line"]}) == 2
    assert all(isinstance(w["line"], str) for w in ab + bc + bd)
    validate_spec(out)


def test_attach_walls_degenerate_t_is_null():
    spec = _spec({"a": [1.5, 2], "b": [1.8, 2], "c": [8.5, 2], "d": [5, 5]})
    out = attach_walls(spec, SOURCE, BOUNDARY)
    assert _walls(out, "a", "b")[0]["t"] is None
    validate_spec(out)


def test_attach_walls_skips_pairs_without_wall():
    spec = _spec()
    spec["adjacencies"].append({"u": "a", "v": "c", "connection": 0})
    out = attach_walls(spec, SOURCE, BOUNDARY)
    assert "walls" not in out["adjacencies"][-1]


# lines

def test_lines_group_mean_and_unmoved_reproduce_source():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    ln = line_coordinates(out)
    assert ln["x"] == pytest.approx([3.0, 7.0]) and ln["y"] == pytest.approx([4.0])


def test_lines_follow_moved_nodes():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["nodes"][1]["pos"] = [5.5, 2]          # b moves +0.5 on x
    ab_t = _walls(out, "a", "b")[0]["t"]
    expect = 1.5 + ab_t * (5.5 - 1.5)
    assert line_coordinates(out)["x"][0] == pytest.approx(expect)


def test_shared_line_group_is_the_mean():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["adjacencies"] = [{"u": "a", "v": "b", "connection": 1,
                           "walls": [{"axis": "x", "t": 0.5, "line": "g"}]},
                          {"u": "d", "v": "b", "connection": 2,
                           "walls": [{"axis": "x", "t": 0.5, "line": "g"}]}]
    # a-b at 0.5 * (1.5 + 5) = 3.25 ; d-b at 0.5 * (5 + 5) = 5.0 ; mean 4.125
    assert line_coordinates(out)["x"] == pytest.approx([4.125])


def test_degenerate_only_group_dropped_and_boundary_snap_merges():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["adjacencies"] = [{"u": "a", "v": "b", "connection": 1,
                           "walls": [{"axis": "x", "t": None, "line": "g"},
                                     {"axis": "y", "t": 0.5, "line": "h"}]}]
    # y: 0.5 * (2 + 2) = 2.0 stays; the all-degenerate x group is dropped
    assert line_coordinates(out) == {"x": [], "y": [pytest.approx(2.0)]}
    out["adjacencies"][0]["walls"] = [{"axis": "x", "t": 0.0, "line": "g"}]
    out["nodes"][0]["pos"] = [0.01, 2]         # t=0 -> x = 0.01, within 0.5% of extent 10 of x=0
    assert line_coordinates(out)["x"] == []


# cell assignment

def test_assignment_seed_and_nearest():
    xs, ys = [0, 5, 10], [0, 6]
    owner, _ = assign_cells(BOUNDARY, xs, ys, {"a": [1, 3], "b": [9, 3]})
    assert owner == {(0, 0): "a", (1, 0): "b"}


def test_assignment_ties_to_lower_id_and_seed_conflict():
    xs, ys = [0, 5, 10], [0, 6]
    # both nodes sit in cell (0,0): the lower id seeds it; the other node then fills by distance
    owner, _ = assign_cells(BOUNDARY, xs, ys, {"b": [1, 3], "a": [2, 3]})
    assert owner[(0, 0)] == "a" and owner[(1, 0)] == "a"      # a is nearer to (7.5, 3) and b is unseeded
    # nodes outside the boundary seed nothing; both are 6 from the cell centre: tie to "a"
    owner, _ = assign_cells(BOUNDARY, [0, 10], [0, 6], {"b": [-1.0, 3], "a": [11.0, 3]})
    assert owner[(0, 0)] == "a"


def test_cells_outside_boundary_get_no_owner():
    L = [[0, 0], [10, 0], [10, 3], [5, 3], [5, 6], [0, 6]]
    owner, _ = assign_cells(L, [0, 5, 10], [0, 3, 6], {"a": [2, 3.0]})
    assert (1, 1) not in owner and len(owner) == 3


# realise

def test_realise_unmoved_reproduces_source_rooms():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    plan = generate(out, build_options(realiser="relative"))
    assert plan["report"]["realiser"] == "relative" and plan["feasible"]
    # the cell rule gives the corner cells to the nearest node: a and c take the strip above them
    for k in ("b", "d"):
        assert _room(plan, k).symmetric_difference(Polygon(SOURCE[k])).area < 1e-9
    assert _room(plan, "a").bounds == pytest.approx((0, 0, 3, 6))
    assert plan["report"]["coverage"] == pytest.approx(1.0)
    pairs = {frozenset((e["u"], e["v"])): e["connection"] for e in plan["edges"]}
    assert pairs[frozenset("ab")] == 1 and pairs[frozenset("bd")] == 2
    assert plan["report"]["dropped"] == [] and plan["report"]["split_regions"] == []
    assert plan["report"]["unmet"] == []


def test_realise_moved_node_moves_wall():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["nodes"][1]["pos"] = [5.5, 2]
    plan = realise(out, build_options())
    ab = _walls(out, "a", "b")[0]["t"]
    wall = 1.5 + ab * 4.0
    assert _room(plan, "a").bounds[2] == pytest.approx(wall)


def test_dropped_node_reported():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["nodes"].append({"id": "e", "room_id": "e", "kind": "whole", "label": "study",
                         "pos": [5, 2.0]})       # same cell as b: "b" seeds it, "e" owns none...
    plan = realise(out, build_options())
    assert "e" in plan["report"]["dropped"]
    assert all(r["id"] != "e" for r in plan["rooms"])
    assert plan["feasible"] is False


def test_split_region_reported_largest_piece_kept():
    # U-shaped boundary. Node "a" sits in the notch (outside, seeds nothing): the nearest rule
    # gives it both arms; "m" takes the bottom strip. a is split in two pieces.
    U = [[0, 0], [10, 0], [10, 6], [6, 6], [6, 2], [4, 2], [4, 6], [0, 6]]
    sp = _spec({"a": [5, 3], "m": [5, 0.5]})
    sp["boundary"] = U
    sp["adjacencies"] = []
    plan = realise(sp, build_options())
    assert plan["report"]["split_regions"] == ["a"]
    assert Polygon(next(r["polygon"] for r in plan["rooms"] if r["id"] == "a")).area == pytest.approx(16.0)
    assert plan["feasible"] is False


def test_generate_default_path_unchanged_and_bad_realiser_rejected():
    spec = _spec()
    base = generate(spec)
    assert generate(spec, build_options(realiser="grid")) == base
    with pytest.raises(ValueError):
        generate(spec, build_options(realiser="nope"))


def test_determinism_relative():
    out = attach_walls(_spec(), SOURCE, BOUNDARY)
    out["nodes"][1]["pos"] = [5.5, 2]
    import json
    o = build_options(realiser="relative")
    assert json.dumps(generate(out, o), sort_keys=True, default=str) == \
        json.dumps(generate(out, o), sort_keys=True, default=str)


# walls field in validate_spec

def test_walls_field_accepted_and_optional():
    s = _spec()
    validate_spec(s)                                   # no walls: as before
    s["adjacencies"][0]["walls"] = [{"axis": "x", "t": 0.4, "line": "x0"},
                                    {"axis": "y", "t": None, "line": "y1"}]
    validate_spec(s)


@pytest.mark.parametrize("wall", [
    {"axis": "z", "t": 0.5, "line": "a"},
    {"axis": "x", "t": float("nan"), "line": "a"},
    {"axis": "x", "t": float("inf"), "line": "a"},
    {"axis": "x", "t": "0.5", "line": "a"},
    {"axis": "x", "t": 0.5, "line": 3},
    {"axis": "x", "t": 0.5},
])
def test_walls_field_rejected(wall):
    s = _spec()
    s["adjacencies"][0]["walls"] = [wall]
    assert spec_problems(s)
    with pytest.raises(ValueError):
        validate_spec(s)


# line rule shared with the grid test tab (2026-11-18)

def _wall(axis, line, t, coord, fixed=None):
    w = {"axis": axis, "line": line, "t": t, "coord": coord}
    if fixed is not None:
        w["fixed"] = fixed
    return w


def _spec_with_walls(walls_by_pair, pos):
    s = _spec(pos)
    s["adjacencies"] = [{"u": u, "v": v, "connection": 0, "walls": w}
                        for (u, v), w in walls_by_pair.items()]
    return s


def test_line_coordinates_degenerate_only_line_stays_at_source():
    # a and b are 0.2 apart on x (degenerate): t None; the nodes then move; the line stays
    spec = _spec_with_walls({("a", "b"): [_wall("x", "x1", None, 4.0, True)]},
                            {"a": [3.0, 2], "b": [3.2, 2], "c": [8.5, 2], "d": [5, 5]})
    assert line_coordinates(spec)["x"] == [pytest.approx(4.0)]
    spec["nodes"][0]["pos"] = [1.0, 2]
    assert line_coordinates(spec)["x"] == [pytest.approx(4.0)]


def test_line_coordinates_boundary_snap_uses_source_coordinate():
    # source 0.02 from the boundary (10 x 6: snap = 0.05): merged, whatever its wall does now
    spec = _spec_with_walls({("a", "b"): [_wall("x", "x1", 0.5, 0.02)]},
                            {"a": [0.0, 2], "b": [4.0, 2], "c": [8.5, 2], "d": [5, 5]})
    assert line_coordinates(spec)["x"] == []
    # a degenerate-only group near the boundary is merged as well
    spec = _spec_with_walls({("a", "b"): [_wall("x", "x1", None, 9.98, True)]},
                            {"a": [1.0, 2], "b": [1.1, 2], "c": [8.5, 2], "d": [5, 5]})
    assert line_coordinates(spec)["x"] == []


def test_line_coordinates_free_line_moves_by_mean_displacement():
    # two walls on one line, source 3.0 and 3.2 (line source 3.1); only the first has an estimate
    walls = {("a", "b"): [_wall("x", "x1", 0.5, 3.0)], ("c", "d"): [_wall("x", "x1", None, 3.2)]}
    spec = _spec_with_walls(walls, {"a": [2.0, 2], "b": [4.0, 2], "c": [5.0, 2], "d": [5.05, 5]})
    assert line_coordinates(spec)["x"] == [pytest.approx(3.1)]       # unmoved: the source mean
    spec["nodes"][1]["pos"] = [4.4, 2]                                # b moves +0.4: wall +0.2
    assert line_coordinates(spec)["x"] == [pytest.approx(3.3)]


def test_line_coordinates_without_coord_keeps_old_rule():
    spec = _spec_with_walls({("a", "b"): [{"axis": "x", "line": "x1", "t": None}]},
                            {"a": [3.0, 2], "b": [3.2, 2], "c": [8.5, 2], "d": [5, 5]})
    assert line_coordinates(spec)["x"] == []                          # degenerate-only, no coord: dropped
