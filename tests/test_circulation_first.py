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


def test_plate_5_short_corridor():
    r = assemble_circulation_first(PLATES["plate-5"], MIX)
    assert r["status"] == "ok", r["reason"]
    assert [c["role"] for c in r["corridors"]] == ["corridor"]
    x0, y0, x1, y1 = Polygon(r["corridors"][0]["polygon"]).bounds
    assert abs((x1 - x0) - 8.4) < 1e-3
    px0, _, px1, _ = Polygon(r["boundary"]).bounds
    assert abs((x0 - px0) - 5.8) < 1e-3 and abs((px1 - x1) - 5.8) < 1e-3
    st = Polygon(r["cores"][0]["stair_polygon"]).bounds
    assert abs((st[0] + st[2]) / 2 - (x0 + x1) / 2) < 1e-3 and abs((st[2] - st[0]) - 6.0) < 1e-3
    ends = [Polygon(u["polygon"]) for u in r["units"] if Polygon(u["polygon"]).bounds[0] < x0 + 1e-3
            or Polygon(u["polygon"]).bounds[2] > x1 - 1e-3]
    assert len(ends) == 4
    circ = Polygon(r["corridors"][0]["polygon"])
    assert all(g.intersection(circ).length >= 0.9 for g in ends)


@pytest.mark.parametrize("name,n", [("test-plate-006", 3), ("test-plate-007", 9), ("test-plate-008", 5)])
def test_other_plates_keep_landings(name, n):
    r = assemble_circulation_first(PLATES[name], MIX)
    assert len(r["units"]) == n


def test_plate_5_u5_is_l():
    r = assemble_circulation_first(PLATES["plate-5"], MIX)
    circ = Polygon(r["corridors"][0]["polygon"])
    mid = [Polygon(u["polygon"]) for u in r["units"] if Polygon(u["polygon"]).bounds[0] > 9.0
           and Polygon(u["polygon"]).bounds[2] < 17.0 and Polygon(u["polygon"]).bounds[3] < 10.5]
    assert len(mid) == 1
    g = mid[0].simplify(1e-6)
    assert len(g.exterior.coords) - 1 <= 6 and abs(g.area - 39.5) < 0.5
    assert g.intersection(circ).length >= 0.9
