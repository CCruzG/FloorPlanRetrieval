"""Circulation-first layout (circulation_first.py, 2026-11-26). Four library plates embedded: the live library is user data."""
import json
import sys
from pathlib import Path

import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from packages.floor_plate_design.assembler import assemble_plate, verify_result  # noqa: E402
from packages.floor_plate_design.circulation_first import assemble_circulation_first  # noqa: E402

PLATES = {
    "plate-5": [[3.0838535049439324, 2.9323765398000328], [23.083053637518642, 2.9323765398000328],
                [23.083053637518642, 18.934210489974035], [3.0838535049439324, 18.934210489974035]],
    "test-plate-006": [[3.064484339612221, 14.859402645970285], [3.064484339612221, 5.849175567585483],
                       [28.034687289399553, 5.849175567585483], [28.034687289399553, 14.859402645970285]],
    "test-plate-007": [[3.1927160074215837, 3.0453269046512697], [39.17480177291383, 3.0453269046512697],
                       [39.17480177291383, 19.03527186734298], [3.1927160074215837, 19.03527186734298]],
    "test-plate-008": [[4.908067141899342, 2.5599428413360146], [34.91604815401891, 2.5599428413360146],
                       [34.91604815401891, 10.52676464361042], [18.89144357550743, 10.52676464361042],
                       [18.89144357550743, 18.53906693286616], [4.908067141899342, 18.53906693286616]],
}
MIX = {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}


@pytest.fixture(scope="module", params=sorted(PLATES))
def case(request):
    return request.param, assemble_circulation_first(PLATES[request.param], MIX)


def test_ok_and_schema(case):
    _, r = case
    assert r["status"] == "ok", r["reason"]
    for k in ("status", "reason", "boundary", "typology", "cores", "corridors", "units", "metrics", "rejects"):
        assert k in r
    for c in r["cores"]:
        assert "stair_polygon" in c and "lift_polygon" in c
    assert all(c["role"] in ("corridor", "landing") for c in r["corridors"])


def test_no_zero_weight_type(case):
    _, r = case
    assert all(u["type"] in ("1B1b", "2B1b", "2B2b") for u in r["units"])


def test_covers_plate_without_overlap(case):
    _, r = case
    plate = Polygon(r["boundary"])
    vds = [Polygon(v["polygon"]) for v in r.get("voids", [])]
    if vds:  # rule 7 voids are cut from the plate
        plate = plate.difference(unary_union(vds))
    parts = [Polygon(u["polygon"]) for u in r["units"]] + [Polygon(c["polygon"]) for c in r["corridors"]] \
        + [Polygon(c["polygon"]) for c in r["cores"]]
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert parts[i].intersection(parts[j]).area < 1e-6
    assert plate.difference(unary_union(parts)).area <= 0.5
    assert abs(sum(p.area for p in parts) - plate.area) <= 0.5


def test_units_touch_circulation(case):
    _, r = case
    circ = unary_union([Polygon(c["polygon"]) for c in r["corridors"]])
    for u in r["units"]:
        assert Polygon(u["polygon"]).intersection(circ).length >= 0.9, u["id"]


def test_deterministic(case):
    name, r = case
    assert json.dumps(assemble_circulation_first(PLATES[name], MIX), sort_keys=True) == json.dumps(r, sort_keys=True)


def test_plate_008_no_donated_strip_no_big_unit():
    r = assemble_circulation_first(PLATES["test-plate-008"], MIX)
    assert max(len(u["polygon"]) for u in r["units"]) <= 8
    assert r["metrics"]["unit_faults"] == 0


def test_dispatch_and_default():
    b = PLATES["test-plate-007"]
    assert assemble_plate(b, MIX, layout="circulation_first") == assemble_circulation_first(b, MIX)
    assert assemble_plate(b, MIX) == assemble_plate(b, MIX, layout="rows")
    with pytest.raises(ValueError):
        assemble_plate(b, MIX, layout="x")


def test_verify_result_runs(case):
    _, r = case
    v = verify_result(r, ("1B1b", "2B1b", "2B2b"))
    assert v["overlap"] == 0 and v["outside_outline"] == 0 and v["unit_no_door"] == 0 and v["hall_disconnected"] == 0


def test_rule8_merge_needs_adj_min():
    """Rule 8 v1: a leftover piece merges only into a unit it shares at least 1.0 m of edge with."""
    from shapely.geometry import box
    from packages.floor_plate_design.circulation_first import merge_frags
    plate = box(0, 0, 10, 10)
    unit = box(0, 0, 6, 10)
    near = box(6, 0, 7, 3)          # 3.0 m of shared edge: merged
    corner = box(6.5, 9.5, 7.5, 10)  # touches the unit along nothing: stays out
    rec = []
    from shapely.ops import unary_union
    obst = plate.difference(unary_union([unit, near, corner]))  # everything else is taken
    units = merge_frags([[unit, "row", None, None]], [near, corner], plate, obst, rec)
    assert len(rec) == 1 and abs(rec[0]["area"] - 3.0) < 1e-6
    assert abs(units[0][0].area - 63.0) < 1e-3


L_FLUSH = [[0, 0], [31.9, 0], [31.9, 9.4], [10.8, 9.4], [10.8, 6.8], [0, 6.8]]  # wings flush on the north edge


@pytest.mark.parametrize("north", [0.0, 90.0, 180.0])
def test_f3_shallow_host_carries_corridor_on_its_edge(north):
    """F3: a host too shallow for a double-loaded corridor (6.8 m) may carry the main wing's corridor along its
    own outer edge, so the corridors meet at the junction. Every unit meets the requirements."""
    r = assemble_circulation_first(L_FLUSH, {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, north_deg=north)
    assert r["status"] == "ok", r["reason"]
    assert not [f for u in r["units"] for f in u["faults"] if f in ("facade", "door", "small", "split")]


@pytest.mark.parametrize("mix", [{"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 1}],
                         ids=["A", "B"])
def test_f2_repair_makes_l_flush_feasible(mix):
    """F2: a unit cut off from the corridor by a core box joins a neighbour that keeps its access, so the flush L
    plate is feasible at all eight bearings and every unit meets the requirements."""
    for north in range(0, 360, 45):
        r = assemble_circulation_first(L_FLUSH, mix, north_deg=float(north))
        assert r["status"] == "ok", (north, r["reason"])
        assert not [f for u in r["units"] for f in u["faults"] if f in ("facade", "door", "small", "split")], north


L_SHALLOW = [[0, 0], [31.1, 0], [31.1, 9.3], [9.0, 9.3], [9.0, 6.3], [0, 6.3]]  # 6.3 m wing: no corridor of its own


@pytest.mark.parametrize("north", [45.0, 90.0])
def test_split_oversize_unit(north):
    """Split: the wing unit joined to a slab unit (F2) made one 140 m2 unit; a unit over 1.4 x target is cut in two
    when both parts meet the requirements. No oversize unit remains on this plate."""
    r = assemble_circulation_first(L_SHALLOW, {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, north_deg=north)
    assert r["status"] == "ok", r["reason"]
    assert len(r["units"]) == 3
    assert not [u["id"] for u in r["units"] if "oversize" in u["faults"]]
    assert not [f for u in r["units"] for f in u["faults"] if f in ("facade", "door", "small", "split")]


def test_one_piece_rejects_thin_neck():
    """H0: two rectangles joined only by a line (or a sliver under 0.1 m) are two pieces."""
    from shapely.geometry import Polygon, box
    from packages.floor_plate_design.circulation_first import _one_piece
    ring = [(14.4, 15.0), (9.2, 15.0), (9.2, 10.751), (9.2, 9.249), (9.2, 0.0), (16.1333, 0.0), (16.1333, 9.25),
            (9.2, 9.25), (9.2, 10.75), (10.4, 10.75), (10.4, 12.75), (14.4, 12.75)]  # sweep 2026-12-01, rect_45x20
    assert not _one_piece(Polygon(ring).buffer(0)) and not _one_piece(Polygon(ring))
    assert _one_piece(box(0, 0, 6, 10)) and _one_piece(box(0, 0, 6, 10).union(box(6, 0, 9, 4)))


def test_units_one_piece_rect_45x20():
    """The 2026-12-01 sweep case: rect 45 x 20, mix A, north 180 returned a unit joined across the corridor."""
    from shapely.geometry import Polygon
    from packages.floor_plate_design.circulation_first import assemble_circulation_first, _one_piece
    r = assemble_circulation_first([[0, 0], [45, 0], [45, 20], [0, 20]],
                                   {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, north_deg=180)
    assert r["status"] == "ok"
    for u in r["units"]:
        assert _one_piece(Polygon(u["polygon"])), u["id"]
