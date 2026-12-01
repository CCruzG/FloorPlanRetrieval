"""Stage 1 floor-plate contract (handover-rebuild-plan.md, "Stage 1 - Floor plate").
General tests must pass on current code. Rule tests are strict xfail until the rule is built.
Canvas coordinates, +y down. north_deg is the bearing of north, clockwise from canvas up."""
import math
import sys
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from packages.floor_plate_design.assembler import PARAMS  # noqa: E402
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
MIXES = {"A": {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, "B": {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 1}}
TYPES = ("1B1b", "2B1b", "2B2b", "3B2b")
RANK = {"3B2b": 4, "2B2b": 3, "2B1b": 2, "1B1b": 1}
LIM = PARAMS["types"]
MAXF = PARAMS["max_area_factor"]
CASES = [(p, m) for p in sorted(PLATES) for m in sorted(MIXES)]
_cache = {}


def run(plate, mix, north=0.0):
    key = (plate, mix, north)
    if key not in _cache:
        _cache[key] = assemble_circulation_first(PLATES[plate], MIXES[mix], north_deg=north)
    return _cache[key]


@pytest.fixture(params=CASES, ids=[f"{p}-{m}" for p, m in CASES])
def res(request):
    r = run(*request.param)
    r.setdefault("_case", tuple(request.param))
    return r


def poly(rec):
    return Polygon(rec["polygon"])


def net_plate(r):
    """The plate less its rule 7 voids (the strip behind a turned stair). The boundary itself is unchanged."""
    plate = Polygon(r["boundary"])
    vds = [poly(v) for v in r.get("voids", [])]
    return plate.difference(unary_union(vds)) if vds else plate


def edges(rec):
    pts = rec["polygon"]
    return [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def elen(e):
    return math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1])


def circ_union(r):
    return unary_union([poly(c) for c in r["corridors"]])


def all_parts(r):
    parts = [poly(u) for u in r["units"]] + [poly(c) for c in r["corridors"]] + [poly(c) for c in r["cores"]]
    parts += [Polygon(v if isinstance(v, list) else v["polygon"]) for v in r.get("voids", [])]
    return parts


# ── general contract ─────────────────────────────────────────────────────────
def test_status_ok(res):
    assert res["status"] == "ok", res["reason"]


def test_core_has_stair_and_lift(res):
    assert any(c.get("stair_polygon") for c in res["cores"])
    assert any(c.get("lift_polygon") for c in res["cores"])


def test_circulation_connected(res):
    """One corridor network, every core box opens onto it, every unit entrance lies on it. All eight bearings."""
    for b in range(0, 360, 45):
        r = run(*res["_case"], float(b))
        assert r["status"] == "ok", (b, r["reason"])
        net = unary_union([poly(c).buffer(1e-3) for c in r["corridors"]])
        assert net.geom_type == "Polygon", (b, "corridors in parts")
        for c in r["cores"]:
            for k in ("stair_polygon", "lift_polygon"):
                if c.get(k):
                    assert Polygon(c[k]).buffer(1e-3).intersection(net).area > 1e-4, (b, c["id"], k)
        for u in r["units"]:
            assert net.distance(Point(u["entrance_point"])) < 0.01, (b, u["id"])


_UNALIGNED = {"plate-5-A": "the 20 m slab, 90 deg: end groups scaled to meet leave no wall for both boxes"}


def _aligned(r, box):
    """A box edge across the corridor continues past the box's outer face as a wall (two units, the plate, or a
    unit and another core box)."""
    plate = net_plate(r)
    units = [poly(u) for u in r["units"]]
    x0, y0, x1, y1 = box.bounds
    # the axis of the longest corridor
    nx0, ny0, nx1, ny1 = poly(max(r["corridors"], key=lambda c: poly(c).area)).bounds
    ax = "x" if (nx1 - nx0) >= (ny1 - ny0) else "y"
    if ax == "x":
        lo_side = y1 <= min(poly(c).bounds[1] for c in r["corridors"] if poly(c).intersects(box.buffer(1e-3))) + 1e-3
        probes = [(x, (y0 - 0.05) if lo_side else (y1 + 0.05)) for x in (x0, x1)]
    else:
        lo_side = x1 <= min(poly(c).bounds[0] for c in r["corridors"] if poly(c).intersects(box.buffer(1e-3))) + 1e-3
        probes = [((x0 - 0.05) if lo_side else (x1 + 0.05), y) for y in (y0, y1)]
    others = [poly({"polygon": c[k]}) for c in r["cores"] for k in ("stair_polygon", "lift_polygon")
              if c.get(k) and not poly({"polygon": c[k]}).equals(box)]
    for q in probes:
        pt = Point(q)
        if plate.exterior.distance(pt) < 0.01 or not plate.contains(pt) \
                or sum(1 for u in units if u.exterior.distance(pt) < 0.01) >= 2:
            return True
        # the wall between a unit and another core box (a lift beside a turned stair)
        if any(o.exterior.distance(pt) < 0.01 for o in others) and any(u.exterior.distance(pt) < 0.01 for u in units):
            return True
    return False


@pytest.mark.parametrize("res", [pytest.param(c, marks=pytest.mark.xfail(strict=True, reason=_UNALIGNED.get(c[0])
                                                                         or _UNALIGNED[f"{c[0]}-{c[1]}"]))
                                 if c[0] in _UNALIGNED or f"{c[0]}-{c[1]}" in _UNALIGNED else c for c in CASES],
                         ids=[f"{p}-{m}" for p, m in CASES], indirect=True)
def test_core_on_party_walls(res):
    """Rule 6 (two-pass): every stair and lift box has an edge across the corridor that continues as a party
    wall or the plate edge. All eight bearings."""
    for b in range(0, 360, 45):
        r = run(*res["_case"], float(b))
        for c in r["cores"]:
            for k in ("stair_polygon", "lift_polygon"):
                if c.get(k):
                    assert _aligned(r, Polygon(c[k])), (b, c["id"], k)


def test_stair_turned(res):
    """Rule 5, turned stair: a stair flagged `stair_turned` has its short side (3.2 m) on the corridor and its
    long side at least 6.0 m, running from the corridor to the row's far face. All eight bearings."""
    for b in range(0, 360, 45):
        r = run(*res["_case"], float(b))
        corr = unary_union([poly(c) for c in r["corridors"]]).buffer(0.02)
        for c in r["cores"]:
            if not c.get("stair_polygon"):
                continue
            g = Polygon(c["stair_polygon"])
            x0, y0, x1, y1 = g.bounds
            dx, dy = x1 - x0, y1 - y0
            short = [LineString([(x0, y0), (x1, y0)]), LineString([(x0, y1), (x1, y1)])] if dx < dy else \
                [LineString([(x0, y0), (x0, y1)]), LineString([(x1, y0), (x1, y1)])]
            on = [s.intersection(corr).length > 0.5 for s in short]
            assert c["stair_turned"] == any(on), (b, c["id"])
            if c["stair_turned"]:
                assert min(dx, dy) >= 3.2 - 0.01 and max(dx, dy) >= 6.0 - 0.01, (b, dx, dy)


def test_stair_void(res):
    """Rule 7: a turned stair keeps its 6.0 m length when the row is deeper by 1.0 m or more; the strip behind
    it to the facade is a void, and unit edges along the void are external. Otherwise it reaches the facade."""
    for b in range(0, 360, 45):
        r = run(*res["_case"], float(b))
        plate = Polygon(r["boundary"])
        vds = [poly(v) for v in r.get("voids", [])]
        for c in r["cores"]:
            if not c.get("stair_turned"):
                continue
            g = Polygon(c["stair_polygon"])
            x0, y0, x1, y1 = g.bounds
            long_ = max(x1 - x0, y1 - y0)
            mine = [v for v in vds if v.intersection(g.buffer(0.01)).length > 3.0 or v.buffer(0.01).intersects(g)]
            if mine:
                v = mine[0]
                assert abs(long_ - 6.0) < 0.01, (b, long_)
                vx0, vy0, vx1, vy1 = v.bounds
                assert min(vx1 - vx0, vy1 - vy0) >= 1.0 - 0.01, (b, v.bounds)
                assert plate.exterior.intersection(v.buffer(0.01)).length >= 3.2 - 0.01, (b, "void off the facade")
                for u in r["units"]:
                    pts = u["polygon"]
                    for k, e in enumerate(u["typed_edges"]):
                        seg = LineString([pts[k], pts[(k + 1) % len(pts)]])
                        if seg.length > 0.2 and v.buffer(0.01).contains(seg):
                            assert e["type"] == "external", (b, u["id"], k, e["type"])
            else:
                assert plate.exterior.distance(Point(g.centroid)) < long_ / 2 + 0.6, (b, "turned stair short of the facade")
        assert abs(sum(v.area for v in vds) - r["metrics"]["voids_m2"]) <= 0.05


def test_stair_turned_used():
    """The turned stair is chosen where the rows are deep enough: 006 (rows about 7.5 m) at its library bearing."""
    assert any(c.get("stair_turned") for c in run("test-plate-006", "A")["cores"])


def test_stair_minimum(res):
    """The stair box (6.0 x 3.2 m) is a minimum: it may stretch, never shrink. All eight bearings."""
    for b in range(0, 360, 45):
        r = run(*res["_case"], float(b)) if "_case" in res else res
        for c in r["cores"]:
            if c.get("stair_polygon"):
                x0, y0, x1, y1 = Polygon(c["stair_polygon"]).bounds
                w, h = sorted((x1 - x0, y1 - y0), reverse=True)
                assert w >= 6.0 - 0.01 and h >= 3.2 - 0.01, (b, w, h)


def test_entrances_on_circulation(res):
    circ = circ_union(res)
    for u in res["units"]:
        assert circ.distance(Point(u["entrance_point"])) <= 0.05, u["id"]


def test_covers_plate_no_overlap(res):
    plate = net_plate(res)
    parts = all_parts(res)
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            assert parts[i].intersection(parts[j]).area <= 0.01, (i, j)
    uncovered = plate.difference(unary_union(parts)).area
    assert abs(uncovered - res["metrics"]["residual_m2"]) <= 0.05, (uncovered, res["metrics"]["residual_m2"])


def test_unit_record_fields(res):
    for u in res["units"]:
        assert u["type"] in TYPES, u["id"]
        assert len(u["polygon"]) >= 3
        te = u["typed_edges"]
        assert len(te) == len(u["polygon"]), u["id"]
        assert all(t["type"] in ("external", "facing_corridor", "shared_wall") for t in te), u["id"]
        ent = Point(u["entrance_point"])
        fc = [LineString(e) for e, t in zip(edges(u), te) if t["type"] == "facing_corridor"]
        assert fc and min(g.distance(ent) for g in fc) <= 0.05, u["id"]
        assert u["kind"] in ("end", "row"), u["id"]


def test_unit_limits(res):
    for u in res["units"]:
        lim = LIM[u["type"]]
        a = poly(u).area
        assert lim["min_area"] - 1e-6 <= a <= MAXF * lim["target_area"] + 1e-6, (u["id"], u["type"], a)
        fr = sum(elen(e) for e, t in zip(edges(u), u["typed_edges"]) if t["type"] == "external")
        assert fr >= lim["min_frontage"] - 1e-6, (u["id"], u["type"], fr)


# ── helpers for rule tests ───────────────────────────────────────────────────
def corridor_axis(r, unit):
    """Unit vector along the long side of the corridor that touches the unit most."""
    up = poly(unit)
    best = max((c for c in r["corridors"]), key=lambda c: up.buffer(0.05).intersection(poly(c)).area)
    x0, y0, x1, y1 = poly(best).bounds
    return ((1.0, 0.0) if (x1 - x0) >= (y1 - y0) else (0.0, 1.0)), best


def extent(p, ax):
    ds = [q[0] * ax[0] + q[1] * ax[1] for q in p.exterior.coords]
    return min(ds), max(ds)


def end_units(r):
    return [u for u in r["units"] if u.get("kind") == "end"]


# ── rule 2: corridor end ─────────────────────────────────────────────────────
def test_rule2_corridor_end(res):
    """Double-loaded: the corridor runs into each end unit, leaving at least 1.2 m of its long side clear of
    the core boxes; the door sits on that long side.
    Single-loaded: the corridor stops at the inner face of the full-depth end unit (door on that face).
    Faces are measured on the end unit without its merged leftovers (rule 8 moves those)."""
    assert not [c for c in res["corridors"] if c["role"] == "landing"]
    for u in end_units(res):
        ax, cor = corridor_axis(res, u)
        cp = poly(cor)
        up = poly(u).difference(unary_union([Polygon(m["polygon"]).buffer(1e-3) for m in res.get("merged", [])
                                             if m["unit_id"] == u["id"]] or [Polygon()]))
        up = max(getattr(up, "geoms", [up]), key=lambda g: g.area)
        u0, u1 = extent(up, ax)
        c0, c1 = extent(cp, ax)
        te = u["typed_edges"]
        ent = Point(u["entrance_point"])
        ee = [e for e, t in zip(edges(u), te) if t["type"] == "facing_corridor" and LineString(e).distance(ent) <= 0.05]
        assert ee, u["id"]
        access = _access(res, cp)
        if access == "double_loaded":  # the entrance edge is parallel to the corridor axis
            d = (ee[0][1][0] - ee[0][0][0], ee[0][1][1] - ee[0][0][1])
            assert abs(d[0] * ax[1] - d[1] * ax[0]) <= 0.05 * elen(ee[0]), u["id"]
            assert elen(ee[0]) >= 1.2 - 0.05, (u["id"], elen(ee[0]))
        # the corridor end that lies in this unit's range along the axis
        end = c1 if u0 - 0.05 <= c1 <= u1 + 0.05 else c0 if u0 - 0.05 <= c0 <= u1 + 0.05 else None
        assert end is not None, u["id"]
        inner = u0 if end == c1 else u1
        if access == "double_loaded":
            assert abs(end - inner) >= 1.2 - 0.05, (u["id"], abs(end - inner))
        else:
            outer = u0 if end == c1 else u1
            assert abs(end - (u0 if abs(end - u0) < abs(end - u1) else u1)) <= 0.05, (u["id"], outer)


def _access(r, corr_poly):
    for t in r["typology"]:
        x0, y0, x1, y1 = t["rect"]
        if Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]).buffer(0.05).intersects(corr_poly.representative_point()):
            return t["access"]
    return "double_loaded"


# ── rule 3: end-unit depth ───────────────────────────────────────────────────
_SHORT_SLAB = pytest.mark.xfail(strict=True, reason="plate-5: the slab (20 m) is shorter than the two end depths; "
                                                  "the end groups are scaled to meet")


@pytest.mark.parametrize("res", [pytest.param(c, marks=_SHORT_SLAB) if c[0] == "plate-5" else c for c in CASES],
                         ids=[f"{p}-{m}" for p, m in CASES], indirect=True)
def test_rule3_end_unit_depth(res):
    """Depth = target area of the end unit's type / its width (rule 3)."""
    ends = end_units(res)
    assert ends
    for u in ends:
        ax, _ = corridor_axis(res, u)
        perp = (-ax[1], ax[0])
        a0, a1 = extent(poly(u), ax)
        p0, p1 = extent(poly(u), perp)
        width, depth = p1 - p0, a1 - a0
        assert abs(depth - LIM[u["type"]]["target_area"] / width) <= 0.1, (u["id"], depth, width)


# ── rule 4: orientation ──────────────────────────────────────────────────────
def _corner_units(r, plate, ne, nw):
    """The unit at the plate corner nearest north-east, and the unit at the corner nearest north-west.
    When one unit holds both corners, the second is the unit at the next corner nearest north-west."""
    ups = [poly(u) for u in r["units"]]
    at = lambda v: next((i for i, g in enumerate(ups) if g.distance(Point(v)) <= 0.05), None)
    i_ne = at(max(plate, key=lambda p: p[0] * ne[0] + p[1] * ne[1]))
    i_nw = next((i for i in (at(v) for v in sorted(plate, key=lambda p: -(p[0] * nw[0] + p[1] * nw[1])))
                 if i is not None and i != i_ne), None)
    pick = lambda i: r["units"][i] if i is not None else None
    return pick(i_ne), pick(i_nw)


@pytest.mark.parametrize("plate", sorted(PLATES))
def test_rule4_orientation(plate):
    """All four bearings in one test: one bearing can pass by chance. The unit at the corner nearest north-east
    has the largest type."""
    for bearing in (0, 90, 180, 270):
        r = run(plate, "B", float(bearing))
        assert r["status"] == "ok"
        th = math.radians(bearing)
        n, e = (math.sin(th), -math.cos(th)), (math.cos(th), math.sin(th))
        ne = (n[0] + e[0], n[1] + e[1])
        nw = (n[0] - e[0], n[1] - e[1])
        ranked = sorted((u["type"] for u in r["units"]), key=lambda t: -RANK[t])
        ru, _ = _corner_units(r, r["boundary"], ne, nw)
        assert ru is not None and ru["type"] == ranked[0], (bearing, ru and ru["type"], ranked)
        # the order after the north-east corner is checked by test_rule4_north_order (corner fallbacks are
        # ambiguous on an L-plate and at oblique bearings)


def _north_order(r, units, bearing):
    """End units from north to south by the most northern end of the outer face (the external edge across the
    corridor axis), to 0.1 m; ties to the east."""
    th = math.radians(bearing)
    n, e = (math.sin(th), -math.cos(th)), (math.cos(th), math.sin(th))
    dn = lambda q: q[0] * n[0] + q[1] * n[1]
    de = lambda q: q[0] * e[0] + q[1] * e[1]

    def top(u):
        ax, _ = corridor_axis(r, u)
        across = [e_ for e_, t in zip(edges(u), u["typed_edges"]) if t["type"] == "external"
                  and abs((e_[1][0] - e_[0][0]) * ax[0] + (e_[1][1] - e_[0][1]) * ax[1]) <= 0.05 * elen(e_)]
        pts = [q for e_ in across for q in e_]
        return max(pts, key=lambda q: (round(dn(q) / 0.1), de(q)))
    tops = {u["id"]: top(u) for u in units}
    return sorted(units, key=lambda u: (-round(dn(tops[u["id"]]) / 0.1), -de(tops[u["id"]])))


@pytest.mark.parametrize("plate", sorted(PLATES))
def test_rule4_north_order(plate):
    """Oblique bearings too: end units ranked from north to south (outer face, ties to the east) carry types
    that never grow down the ranking."""
    for bearing in range(0, 360, 45):
        r = run(plate, "B", float(bearing))
        ends = _north_order(r, end_units(r), bearing)
        ranks = [RANK[u["type"]] for u in ends]
        assert ranks == sorted(ranks, reverse=True), (bearing, [(u["id"], u["type"]) for u in ends])


# ── rule 5: lift ─────────────────────────────────────────────────────────────
def test_rule5_double_lift(res):
    """More than three units: one lift box of 4.0 x 2.0 m, its long side on the corridor. Otherwise 2.0 x 2.0."""
    lifts = [Polygon(c["lift_polygon"]) for c in res["cores"] if c.get("lift_polygon")]
    assert len(lifts) == 1
    x0, y0, x1, y1 = lifts[0].bounds
    w, h = sorted((x1 - x0, y1 - y0), reverse=True)
    want = (4.0, 2.0) if len(res["units"]) > 3 else (2.0, 2.0)
    assert abs(w - want[0]) <= 0.05 and abs(h - want[1]) <= 0.05, (len(res["units"]), w, h)
    if want[0] > want[1]:  # the long side lies on the corridor
        circ = circ_union(res).buffer(1e-3)
        assert lifts[0].exterior.intersection(circ).length >= want[0] - 0.05


# ── rule 6: core alignment ───────────────────────────────────────────────────
def party_walls(r):
    """Axis-aligned party-wall segments between two units: (orientation, coordinate)."""
    out = []
    polys = [poly(u) for u in r["units"]]
    for i, u in enumerate(r["units"]):
        for e, t in zip(edges(u), u["typed_edges"]):
            if t["type"] != "shared_wall" or elen(e) < 0.5:
                continue
            seg = LineString(e)
            if not any(j != i and polys[j].buffer(0.02).contains(seg.interpolate(0.5, normalized=True)) for j in range(len(polys))):
                continue
            if abs(e[0][0] - e[1][0]) < 1e-6:
                out.append(("x", e[0][0]))
            elif abs(e[0][1] - e[1][1]) < 1e-6:
                out.append(("y", e[0][1]))
    return out


@pytest.mark.xfail(strict=True, reason="rule 6 not built")
def test_rule6_core_alignment():
    """All cases in one test: single plates can align by chance."""
    for plate, mix in CASES:
        res = run(plate, mix)
        walls = party_walls(res)
        assert walls, (plate, mix)
        for c in res["cores"]:
            for key in ("stair_polygon", "lift_polygon"):
                if not c.get(key):
                    continue
                x0, y0, x1, y1 = Polygon(c[key]).bounds
                ok = any(min(abs(lo - v), abs(hi - v), abs((lo + hi) / 2 - v)) <= 0.05
                         for o, v in walls for lo, hi in [(x0, x1) if o == "x" else (y0, y1)])
                assert ok, (plate, mix, c["id"], key)
        for u in res["units"]:
            fc = sum(elen(e) for e, t in zip(edges(u), u["typed_edges"]) if t["type"] == "facing_corridor")
            assert fc >= 1.2 - 1e-6, (plate, mix, u["id"], fc)


# ── rule 8: leftovers ────────────────────────────────────────────────────────
def test_rule8_leftovers(res):
    """Rule 8 contract on the output: a `voids` list, merged pieces sharing at least 1.0 m with their unit, and
    every unit within its type's area and frontage limits. It passes on current output (2026-12-01, voids from
    rule 7); rule 8's own steps (R1a-R3) are not built and not tested here."""
    assert isinstance(res.get("voids"), list)
    units = {u["id"]: poly(u) for u in res["units"]}
    for m in res.get("merged", []):
        piece = Polygon(m["polygon"])
        rest = units[m["unit_id"]].difference(piece)
        shared = piece.boundary.intersection(rest.buffer(1e-3)).length
        assert shared >= 1.0 - 1e-6, (m["unit_id"], shared)
    for u in res["units"]:
        lim = LIM[u["type"]]
        a = poly(u).area
        assert lim["min_area"] - 1e-6 <= a <= MAXF * lim["target_area"] + 1e-6, (u["id"], a)
        fr = sum(elen(e) for e, t in zip(edges(u), u["typed_edges"]) if t["type"] == "external")
        assert fr >= lim["min_frontage"] - 1e-6, (u["id"], fr)
