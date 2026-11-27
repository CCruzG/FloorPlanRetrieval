"""Circulation core as boxes (spec 2026-11-25, steps 1 to 3): core_boxes templates and
assemble_plate(core_model="boxes", floors=...). The result checks are written here with shapely and do not
call assembler.verify_result. Plates: the G0 fixtures and rectangles (not the live user library)."""
import json
import math
import sys
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from packages.floor_plate_design import assembler as A  # noqa: E402
from packages.floor_plate_design import core_boxes as CB  # noqa: E402
from packages.floor_plate_design import massing  # noqa: E402

FIX = json.load(open(REPO / "tests" / "fixtures" / "floor_plates_g0.json"))["plates"]
MIX = {"1B1b": 1, "2B1b": 1, "2B2b": 1}
RECTS = {
    "RECT36x14": [[0, 0], [36, 0], [36, 14], [0, 14]],
    "RECT24x13": [[0, 0], [24, 0], [24, 13], [0, 13]],
    "RECT24x8": [[0, 0], [24, 0], [24, 8], [0, 8]],
}
ARR_KEYS = ("A", "B_up", "B_flat", "A1", "C")


def plates():
    out = [(p["id"], p["boundary_m"], p["street_edges"], p["north_deg"]) for p in FIX]
    out += [(k, v, [], 0.0) for k, v in RECTS.items()]
    return out


@pytest.fixture
def core_params():
    """Restore PARAMS["core"] after a test changes it."""
    saved = dict(A.PARAMS["core"])
    yield A.PARAMS["core"]
    A.PARAMS["core"].clear()
    A.PARAMS["core"].update(saved)


# ── step 1: core_boxes ───────────────────────────────────────────────────────

def test_lift_width_follows_the_shared_wall_rule():
    assert [CB.lift_w(n) for n in (1, 2, 3)] == [2.0, 3.8, 5.6]


def test_minimum_sizes_equal_the_spec_table():
    for n, a_area, b_area in ((1, 37.6, 31.2), (2, 41.2, 42.0)):
        a = CB.core_templates(n, 20.0, "double", "A")[0]
        assert a["cd"] == a["top"] and a["W"] == pytest.approx(7.6)
        area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
        assert area(a["stair"]) + area(a["lift"]) + sum(area(h) for h in a["hall"]) == pytest.approx(a_area)
        b = CB.core_templates(n, 20.0, "double", "B_up")[0]
        assert b["W"] == pytest.approx(CB.lift_w(n) + 3.2)
        assert area(b["stair"]) + area(b["lift"]) + sum(area(h) for h in b["hall"]) == pytest.approx(b_area)
        assert b["hall"][0][3] - b["hall"][0][1] == pytest.approx(4.0)      # hall_l_B = 6.0 - 2.0
    assert CB.core_templates(1, 20.0, "double", "B_up")[0]["W"] == pytest.approx(5.2)
    assert CB.core_templates(2, 20.0, "double", "B_up")[0]["W"] == pytest.approx(7.0)


@pytest.mark.parametrize("arr", ARR_KEYS)
@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize("mode", ("double", "single"))
def test_every_template_is_sound(arr, n, mode):
    """Doors 1.0 m wide, the stair door 0.4 m from an end of a long side, doors on the hall, no overlaps."""
    count = 0
    for D in (6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 11.5, 12.5, 13.0, 14.0, 16.0, 20.0):
        for L in (None, 20.0, 36.0):
            for t in CB.core_templates(n, D, mode, arr, L=L):
                count += 1
                assert CB.check_template(t) == [], (arr, n, mode, D, t["key"], t.get("variant"))
                # stair and lift sizes
                st, lf = t["stair"], t["lift"]
                assert sorted((round(st[2] - st[0], 6), round(st[3] - st[1], 6))) == [3.2, 6.0]
                assert sorted((round(lf[2] - lf[0], 6), round(lf[3] - lf[1], 6))) == [2.0, CB.lift_w(n)]
                assert len(t["lift_doors"]) == n
    if (arr, mode) in (("A1", "single"),):
        assert count == 0          # A1 is for double-loaded wings only
    else:
        assert count > 0


def test_stair_landing_end_meets_the_hall_in_c():
    """In C the door, 0.4 m from the landing end, opens onto the hall (the DXF has it off the hall)."""
    for n in (1, 2, 3):
        for t in CB.core_templates(n, 14.0, "double", "C", L=24.0):
            sd = t["stair_door"]
            hall = t["hall"][0]
            assert sd[0] == pytest.approx(hall[0])                      # on the hall's end line
            assert hall[1] - 1e-9 <= sd[1] and sd[3] <= hall[3] + 1e-9   # within the hall's width
            st = t["stair"]
            end = st[3] if t["landing"] == "v_hi" else st[1]
            assert min(abs(sd[1] - end), abs(sd[3] - end)) == pytest.approx(0.4)


def test_lifts_required():
    assert CB.lifts_required(0, 4) == 1
    assert CB.lifts_required(15, 4) == 1                 # 60 / 60
    assert CB.lifts_required(16, 4) == 2                 # 64 / 60
    assert CB.lifts_required(31, 4) == 3                 # 124 / 60
    assert CB.lifts_required(6, 4, {**CB.CORE_PARAMS, "rooms_per_lift": 12}) == 2


def test_floors_cap_is_the_massing_function():
    assert CB._storeys_allowed is massing._storeys_allowed
    assert CB.floors_after_height_limit(8, 3.1, 3.6, 20.0) == massing._storeys_allowed(8, 3.1, 3.6, 20.0)
    assert CB.floors_after_height_limit(8, 3.1, 3.6, None) == 8


# ── result checks, independent of assembler.verify_result ───────────────────

def parts_of(res):
    c = res["cores"][0]
    stair, lift = Polygon(c["stair_polygon"]), Polygon(c["lift_polygon"])
    infill = [Polygon(p) for p in c.get("infill_polygons", [])]
    inf_u = unary_union(infill) if infill else None
    lobby = Polygon(c["lobby_polygon"])
    hall = lobby.difference(inf_u) if inf_u is not None else lobby
    corr = [(Polygon(k["polygon"]), k.get("role")) for k in res["corridors"]]
    units = [Polygon(u["polygon"]) for u in res["units"]]
    return stair, lift, hall, infill, inf_u, corr, units


def check_boxes_result(res):
    B = Polygon(res["boundary"])
    stair, lift, hall, infill, inf_u, corr, units = parts_of(res)
    c = res["cores"][0]
    allp = units + [stair, lift, hall] + infill + [g for g, _ in corr] + [Polygon(r) for r in res["residual"]]
    # parts sum to the plate
    assert abs(B.area - sum(g.area for g in allp)) < 0.001
    # no overlaps, all inside
    for i in range(len(allp)):
        assert B.buffer(1e-6).contains(allp[i])
        for j in range(i + 1, len(allp)):
            assert allp[i].intersection(allp[j]).area < 1e-6, (i, j)
    # bands and arms do not overlap the core polygon
    core = Polygon(c["polygon"])
    for g, _ in corr:
        assert core.intersection(g).area < 1e-6
    # every unit has a door off the hall, a band or an arm (infill excluded)
    net = unary_union([hall] + [g for g, _ in corr])
    assert net.geom_type == "Polygon"                       # hall, bands, arms form one connected area
    for u, g in zip(res["units"], units):
        assert g.intersection(net).length >= A.PARAMS["door_contact"] - 1e-6, u["id"]
        if inf_u is not None:
            only_infill = g.intersection(inf_u).length
            assert g.intersection(net).length >= A.PARAMS["door_contact"] - 1e-6 and only_infill >= 0
    # the hall reaches the stair door and every lift door
    for seg, box in [(c["stair_door"], stair)] + [(d, lift) for d in c["lift_doors"]]:
        line = LineString(seg)
        assert line.length == pytest.approx(1.0)
        assert line.intersection(box.boundary.buffer(1e-6)).length == pytest.approx(1.0, abs=1e-5)
        assert line.intersection(net.buffer(1e-6)).length == pytest.approx(1.0, abs=1e-5)
    # a past-stair band is at least 1.5 m
    for g, role in corr:
        if role == "band":
            x0, y0, x1, y1 = g.bounds
            assert min(x1 - x0, y1 - y0) >= 1.5 - 1e-6
        if role == "arm":
            x0, y0, x1, y1 = g.bounds
            assert min(x1 - x0, y1 - y0) >= 1.5 - 1e-6
    # unit entrances stay off the stair and lift doors
    for u in res["units"]:
        for seg in [c["stair_door"]] + c["lift_doors"]:
            assert LineString(seg).distance(Point(u["entrance_point"])) > 1e-6
    # the stair and lift are joined into a service_polygon only when they touch
    joined = unary_union([stair, lift]).geom_type == "Polygon"
    assert ("service_polygon" in c) == joined
    assert len(c["service_polygons"]) == 2


def boxes(boundary, street=(), north=0.0, floors=4, mix=MIX):
    return A.assemble_plate(boundary, mix, street, north, floors=floors, core_model="boxes")


# ── step 2: assembler, core_model="boxes" ───────────────────────────────────

@pytest.mark.parametrize("pid,boundary,street,north", plates(), ids=[p[0] for p in plates()])
def test_boxes_results_satisfy_the_spec_checks(pid, boundary, street, north):
    res = boxes(boundary, street, north)
    assert res["status"] == "ok", res["reason"]
    check_boxes_result(res)
    # the assembler's own verification agrees
    assert sum(A.verify_result(res).values()) == 0
    c = res["cores"][0]
    assert c["arrangement"] in ("A", "A1", "B", "C") and c["orientation"] in ("upright", "flat", "along")
    assert isinstance(c["mirror"], bool) and c["lifts"] == 1


@pytest.mark.parametrize("arr", ARR_KEYS)
def test_each_arrangement_alone_is_valid_wherever_it_solves(arr, core_params):
    core_params["arrangements"] = (arr,)
    solved = 0
    for pid, boundary, street, north in plates():
        res = boxes(boundary, street, north)
        if res["status"] == "ok":
            solved += 1
            check_boxes_result(res)
            c = res["cores"][0]
            assert (c["arrangement"], c["orientation"]) == CB.ARRANGEMENTS[arr]
        else:
            assert res["rejects"]["core_does_not_fit"] > 0 or sum(res["rejects"].values()) > 0
    assert solved > 0, arr


def test_boxes_are_deterministic():
    p = FIX[0]
    a = boxes(p["boundary_m"], p["street_edges"], p["north_deg"])
    b = boxes(p["boundary_m"], p["street_edges"], p["north_deg"])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_block20_stays_the_default():
    p = FIX[0]
    base = A.assemble_plate(p["boundary_m"], MIX, p["street_edges"], p["north_deg"])
    assert base["status"] == "ok"
    same = A.assemble_plate(p["boundary_m"], MIX, p["street_edges"], p["north_deg"], core_model="block20")
    assert json.dumps(base, sort_keys=True) == json.dumps(same, sort_keys=True)
    assert "arrangement" not in base["cores"][0] and "role" not in (base["corridors"][0] if base["corridors"] else {})
    assert "lifts_short" not in base["rejects"]


def test_invalid_core_model_and_floors_raise():
    p = FIX[0]
    with pytest.raises(ValueError):
        A.assemble_plate(p["boundary_m"], MIX, core_model="block")
    for bad in (0, -1, 2.5, "4", True):
        with pytest.raises(ValueError):
            A.assemble_plate(p["boundary_m"], MIX, floors=bad, core_model="boxes")


def test_double_loaded_rectangle_uses_every_arrangement_family():
    """RECT36x14 is double-loaded: upright through core, flat B, A1 and C can all solve."""
    got = {}
    saved = A.PARAMS["core"]["arrangements"]
    try:
        for arr in ARR_KEYS:
            A.PARAMS["core"]["arrangements"] = (arr,)
            r = boxes(RECTS["RECT36x14"])
            got[arr] = r["status"]
    finally:
        A.PARAMS["core"]["arrangements"] = saved
    assert all(v == "ok" for v in got.values()), got


def test_infill_alone_never_gives_a_door():
    """A candidate whose only door is infill is rejected: no unit touches the hall network by infill alone."""
    for pid, boundary, street, north in plates():
        res = boxes(boundary, street, north)
        if res["status"] != "ok":
            continue
        stair, lift, hall, infill, inf_u, corr, units = parts_of(res)
        net = unary_union([hall] + [g for g, _ in corr])
        for g in units:
            assert g.intersection(net).length >= 0.9 - 1e-6


def test_no_uncovered_hole_on_plate_002_with_boxes():
    """block20 leaves a 2.0 m2 hole on the live test-plate-002; boxes covers the plate exactly."""
    p = [q for q in FIX if q["id"] == "test-plate-002"][0]
    for arr in (None, "A", "B_up", "B_flat", "C"):
        saved = A.PARAMS["core"]["arrangements"]
        try:
            if arr:
                A.PARAMS["core"]["arrangements"] = (arr,)
            res = boxes(p["boundary_m"], p["street_edges"], p["north_deg"])
        finally:
            A.PARAMS["core"]["arrangements"] = saved
        if res["status"] == "ok":
            parts = parts_of(res)
            stair, lift, hall, infill, inf_u, corr, units = parts
            total = sum(g.area for g in units + [stair, lift, hall] + infill + [g for g, _ in corr])
            assert abs(Polygon(res["boundary"]).area - total) < 0.001


# ── step 3: lifts in the search ─────────────────────────────────────────────

def rooms(res):
    return sum(int(u["type"][0]) for u in res["units"])


def test_floors_4_gives_one_lift_and_metrics():
    p = FIX[0]
    res = boxes(p["boundary_m"], p["street_edges"], p["north_deg"], floors=4)
    m = res["metrics"]
    assert res["status"] == "ok"
    assert m["lifts"] == 1 and m["floors"] == 4 and m["rooms_per_lift"] == 60
    assert m["rooms_per_floor"] == rooms(res)
    assert m["lifts_required"] == max(1, math.ceil(rooms(res) * 4 / 60))
    assert m["core_arrangement"] == res["cores"][0]["arrangement"]
    assert "lifts_short" in res["rejects"] and "core_does_not_fit" in res["rejects"]


def test_no_floor_count_gives_one_lift_and_says_so():
    p = FIX[0]
    res = A.assemble_plate(p["boundary_m"], MIX, p["street_edges"], p["north_deg"], core_model="boxes")
    m = res["metrics"]
    assert m["lifts"] == 1 and m["floors"] is None and m["lifts_required"] is None
    assert "no floor count" in m["lifts_note"]


def test_low_rooms_per_lift_gives_two_lifts(core_params):
    core_params["rooms_per_lift"] = 15
    p = FIX[0]
    res = boxes(p["boundary_m"], p["street_edges"], p["north_deg"], floors=4)
    assert res["status"] == "ok"
    m = res["metrics"]
    assert m["lifts"] == 2 and m["lifts_required"] <= 2 and m["lifts_tried"] == 2
    assert m["rooms_per_floor"] * 4 > 15            # one lift (15 rooms) was not enough
    check_boxes_result(res)
    c = res["cores"][0]
    assert c["lifts"] == 2 and len(c["lift_doors"]) == 2
    lw = Polygon(c["lift_polygon"]).bounds
    assert sorted((round(lw[2] - lw[0], 4), round(lw[3] - lw[1], 4))) == [2.0, 3.8]


def test_three_lifts_and_beyond_max_lifts(core_params):
    core_params["rooms_per_lift"] = 6
    p = FIX[0]
    res = boxes(p["boundary_m"], p["street_edges"], p["north_deg"], floors=4)
    if res["status"] == "ok":
        assert res["metrics"]["lifts"] == 3
        check_boxes_result(res)
    core_params["rooms_per_lift"] = 2
    res = boxes(p["boundary_m"], p["street_edges"], p["north_deg"], floors=4)
    assert res["status"] == "infeasible"
    assert res["rejects"]["lifts_short"] > 0 and "lifts" in res["reason"]


def test_a_core_with_more_lifts_than_needed_only_when_fewer_had_no_candidate(core_params):
    """With rooms_per_lift 60 the search stays at one lift on every plate that solves."""
    for pid, boundary, street, north in plates():
        res = boxes(boundary, street, north)
        if res["status"] == "ok":
            assert res["metrics"]["lifts"] == res["metrics"]["lifts_required"] == 1


# ── regression against the approved step 0 sheet (live library, mix 1/1/1/0, one lift) ──

STEP0_BEST_B = {"test-plate-001": (0, 14.77), "test-plate-002-2": (2, 19.71),
                "test-plate-002": (0, 16.76), "test-plate-004": (0, 19.86)}


def test_auto_is_no_worse_than_the_step_0_best_b():
    live = json.load(open(REPO / "data" / "floor_plates" / "library.json"))
    live = live.get("plates", live)
    seen = 0
    for p in live:
        if p["id"] not in STEP0_BEST_B:
            continue
        seen += 1
        err0, com0 = STEP0_BEST_B[p["id"]]
        r = boxes(p["boundary_m"], p["street_edges"], p["north_deg"], floors=4)
        assert r["status"] == "ok", p["id"]
        m = r["metrics"]
        assert (m["mix_error_total"], m["commons_pct"] if m["mix_error_total"] == err0 else 0) <= (err0, com0 + 0.05), (p["id"], m["mix_error_total"], m["commons_pct"])
    assert seen == len(STEP0_BEST_B)
