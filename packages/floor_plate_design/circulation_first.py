"""Circulation-first plate layout (project-44, prototype circ3.py, 2026-11-26). Brain only: no IO, no plotting.

    assemble_circulation_first(boundary_m, mix, street_edges=(), north_deg=0.0) -> dict

Same result schema as `assembler.assemble_plate`. Rules (order of work):
  0. Cut the outline into rectangles at the shortest reflex cut; the most compact piece is the tower.
  1. Wings set their corridor first (single: darker facade; double: middle); the tower corridor follows the
     wing corridor line. End units (7.5 m deep) at free corridor ends; a landing (2.4 x 1.5 m) between them.
  2. Core on the tower corridor. Double: stair flat on the darker side, lift opposite; both can slide so a box
     edge sits on a unit cut. A tower corridor end that meets a cut also gets the stair flush at that end
     (stretched to the corridor when the slack is under 1 m), lift opposite or flush at the cut.
     Single: stair and lift side by side, flush to a corridor end or on a cut.
  3. Rows between corridor and facade are cut into units by the mix; strips too small are merged into a neighbour.
  4. Candidates are ranked by (faults, mix error, distance of the stair from the corridor middle).
Canvas coordinates: +y down; north_deg is the bearing of north clockwise from canvas up.
Pure functions, deterministic. The prototype and this module share logic; keep them in step.
"""
import math

from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import split, unary_union
from shapely import affinity

from .assembler import PARAMS as _AP, REJECT_KEYS, TYPES, _empty, _prepare, _proportions, _r

P = dict(hall=1.5, min_depth=5.0, end_depth=7.5, end_max_w=9.75, min_corr=1.0,
         stair_l=6.0, stair_w=3.2, lift=2.0, land_w=2.4, land_d=1.5,
         door=0.9, access=1.2, facade_min=2.4, snap=1.0, lift_reach=4.0)
_TY = {t: (_AP["types"][t]["min_area"], _AP["types"][t]["target_area"], _AP["types"][t]["min_frontage"]) for t in TYPES}
MAXF = _AP["max_area_factor"]
EPS = 1e-6
MIN_UNIT = min(t[0] for t in _TY.values())


def _reflex_cuts(poly):
    poly = orient(poly, 1.0)
    pts = list(poly.exterior.coords)[:-1]
    n, B, cuts = len(pts), poly.exterior, []
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if cr >= -EPS:
            continue
        for d in ((b[0] - a[0], b[1] - a[1]), (b[0] - c[0], b[1] - c[1])):
            L = math.hypot(*d)
            d = (d[0] / L, d[1] / L)
            ray = LineString([b, (b[0] + d[0] * 1e3, b[1] + d[1] * 1e3)])
            best = None
            hit = ray.intersection(B)
            for g in getattr(hit, "geoms", [hit]):
                for q in g.coords:
                    dist = math.hypot(q[0] - b[0], q[1] - b[1])
                    if dist > 1e-4 and (best is None or dist < best[0]):
                        best = (dist, q)
            if best:
                cut = LineString([b, best[1]])
                if poly.buffer(1e-6).contains(cut):
                    cuts.append((best[0], cut))
    return cuts


def decompose(poly):
    cuts = _reflex_cuts(poly)
    if not cuts:
        return [poly], []
    _, cut = min(cuts, key=lambda t: t[0])
    parts = split(poly, affinity.scale(cut, 1.001, 1.001))
    rects, cl = [], [cut]
    for g in parts.geoms:
        r, c = decompose(g)
        rects += r
        cl += c
    return rects, cl



def _lr(props, n):
    tot = sum(props.values()) or 1
    raw = {t: props[t] * n / tot for t in props}
    out = {t: int(math.floor(raw[t])) for t in props}
    for t in sorted(props, key=lambda t: -(raw[t] - out[t]))[: n - sum(out.values())]:
        out[t] += 1
    return out


def type_for(area, allowed=TYPES):
    ok = [(abs(area - _TY[t][1]), t) for t in allowed if _TY[t][0] - EPS <= area <= MAXF * _TY[t][1] + EPS]
    return min(ok)[1] if ok else None


def nverts(g):
    g = g.simplify(0.01)
    if g.geom_type != "Polygon" or len(g.interiors):
        return 99
    return len(g.exterior.coords) - 1



# ── pieces ───────────────────────────────────────────────────────────────────
class Piece:
    def __init__(s, poly, plate, north):
        s.poly, s.plate, s.north = poly, plate, north
        s.r = poly.bounds
        w, h = s.r[2] - s.r[0], s.r[3] - s.r[1]
        s.setup("x" if w >= h else "y")
        s.area = poly.area

    def setup(s, axis):
        s.axis = axis
        w, h = s.r[2] - s.r[0], s.r[3] - s.r[1]
        s.L, s.D = (w, h) if axis == "x" else (h, w)
        s.mode = ("double" if s.D >= 2 * P["min_depth"] + P["hall"] - EPS else
                  "single" if s.D >= P["min_depth"] + P["hall"] - EPS else "none")
        bnd = s.plate.exterior.buffer(1e-3)
        on = lambda seg: bnd.contains(LineString(seg))
        s.free = [on([s.pt(0, 0), s.pt(0, s.D)]), on([s.pt(s.L, 0), s.pt(s.L, s.D)])]
        s.facade_side = [on([s.pt(0, 0), s.pt(s.L, 0)]), on([s.pt(0, s.D), s.pt(s.L, s.D)])]
        n0 = (0, -1) if axis == "x" else (-1, 0)
        s.light = []
        for k, n in enumerate((n0, (-n0[0], -n0[1]))):
            brg = math.degrees(math.atan2(n[0], -n[1])) - s.north
            s.light.append(math.cos(math.radians(brg)) if s.facade_side[k] else None)

    def pt(s, u, v):
        return (s.r[0] + u, s.r[1] + v) if s.axis == "x" else (s.r[0] + v, s.r[1] + u)

    def rect(s, u0, u1, v0, v1):
        (a, b), (c, d) = s.pt(u0, v0), s.pt(u1, v1)
        return box(min(a, c), min(b, d), max(a, c), max(b, d))

    def wv(s, v):  # local v -> world across coordinate
        return (s.r[1] if s.axis == "x" else s.r[0]) + v

    def wu(s, u):
        return (s.r[0] if s.axis == "x" else s.r[1]) + u

    def dark_side(s):
        """0 if the v=0 side is darker (or the only non-facade), else 1."""
        l0, l1 = s.light
        if l0 is None and l1 is None:
            return 1
        if l0 is None:
            return 0
        if l1 is None:
            return 1
        return 0 if l0 < l1 - 1e-9 else 1


def along(axis, g):
    x0, y0, x1, y1 = g.bounds
    return (x0, x1) if axis == "x" else (y0, y1)


def across(axis, g):
    x0, y0, x1, y1 = g.bounds
    return (y0, y1) if axis == "x" else (x0, x1)


def wrect(axis, a0, a1, c0, c1):
    return box(a0, c0, a1, c1) if axis == "x" else box(c0, a0, c1, a1)


# ── steps 1 and 2: end units, corridor, landings ─────────────────────────────
def ends_and_corridor(s, band=None):
    nf = sum(s.free)
    e = min(P["end_depth"], (s.L - P["min_corr"]) / nf) if nf else 0.0
    s.e, h = e, P["hall"]
    # short-corridor rule: two free ends, own corridor (no wing band), corridor under stair + 2 x access
    # between standard end units -> shorter end units, no landings
    s.short = False
    corr_min = P["stair_l"] + 2 * P["access"]
    if s.mode == "double" and nf == 2 and band is None and s.L - 2 * e < corr_min - EPS:
        e2 = (s.L - corr_min) / 2
        if e2 >= P["min_depth"] - EPS:
            s.e, e, s.short = e2, e2, True
    if s.mode == "none":
        s.band, s.rows, s.corr = None, [(0.0, s.D)], None
    elif band is not None:
        s.band = band
    elif s.mode == "double":
        s.band = (s.D / 2 - h / 2, s.D / 2 + h / 2)
    else:
        s.band = (0.0, h) if s.dark_side() == 0 else (s.D - h, s.D)
    s.cu = (e if s.free[0] else 0.0, s.L - e if s.free[1] else s.L)
    s.end_units, s.landings = [], []
    if s.band:
        a0, a1 = s.band
        if s.mode == "double":
            s.rows = [(0.0, a0), (a1, s.D)]
        else:
            s.rows = [(a1, s.D)] if a0 < EPS else [(0.0, a0)]
        s.corr = s.rect(s.cu[0], s.cu[1], a0, a1)
    for k, fr in enumerate(s.free):
        if not fr or s.mode == "none":
            continue
        u0, u1 = (0, e) if k == 0 else (s.L - e, s.L)
        if s.mode == "double":
            c = sum(s.band) / 2
            for lo, hi in ((0.0, c), (c, s.D)):
                n = max(1, math.ceil((hi - lo) / P["end_max_w"] - 1e-9))
                for j in range(n):
                    g = s.rect(u0, u1, lo + (hi - lo) * j / n, lo + (hi - lo) * (j + 1) / n)
                    if s.short and j == (n - 1 if lo == 0.0 else 0):
                        # the unit reaches the corridor along the access stretch beside the core
                        v = (lo + (hi - lo) * j / n, a0) if lo == 0.0 else (a1, lo + (hi - lo) * (j + 1) / n)
                        x = (u1, u1 + P["access"]) if k == 0 else (u0 - P["access"], u0)
                        g = unary_union([g, s.rect(x[0], x[1], v[0], v[1])])
                    s.end_units.append(g)
            if s.short:
                continue
            lu = (e - P["land_d"], e) if k == 0 else (s.L - e, s.L - e + P["land_d"])
            s.landings.append(s.rect(lu[0], lu[1], c - P["land_w"] / 2, c + P["land_w"] / 2))
        else:
            n = max(1, math.ceil(s.D / P["end_max_w"] - 1e-9))
            for j in range(n):
                s.end_units.append(s.rect(u0, u1, s.D * j / n, s.D * (j + 1) / n))
    s.corr_ext = []
    s.ru = (s.cu[0] + (P["access"] if s.short else 0.0), s.cu[1] - (P["access"] if s.short else 0.0))


def connect(pieces, cuts):
    for cut in cuts:
        cb = cut.buffer(1e-3)
        touching = [p for p in pieces if box(*p.r).intersects(cb)]
        for p in touching:
            if p.corr is None:
                continue
            for k in (0, 1):
                if p.free[k]:
                    continue
                endseg = LineString([p.pt(p.L * k, 0), p.pt(p.L * k, p.D)])
                if endseg.intersection(cb).length < 1e-2:
                    continue
                for q in touching:
                    if q is p or q.corr is None:
                        continue
                    cx0, cy0, cx1, cy1 = p.corr.bounds
                    qx0, qy0, qx1, qy1 = q.corr.bounds
                    if p.axis == "x":
                        ext = (box(cx1, cy0, qx1 if q.axis == "y" else qx0, cy1) if k == 1
                               else box(qx0 if q.axis == "y" else qx1, cy0, cx0, cy1))
                        if q.axis == "y":
                            q.corr = box(qx0, min(qy0, cy0), qx1, max(qy1, cy1))
                    else:
                        ext = (box(cx0, cy1, cx1, qy1 if q.axis == "x" else qy0) if k == 1
                               else box(cx0, qy0 if q.axis == "x" else qy1, cx1, cy0))
                        if q.axis == "x":
                            q.corr = box(min(qx0, cx0), qy0, max(qx1, cx1), qy1)
                    if ext.area > EPS:
                        p.corr_ext.append(ext)


def shared_len(a, b):
    return box(*a.r).intersection(box(*b.r).buffer(1e-3)).length if False else \
        box(*a.r).exterior.intersection(box(*b.r).buffer(1e-3)).length


def setup_plate(pts, nd):
    plate = Polygon(pts).buffer(0)
    rects, cuts = decompose(plate)
    pieces = [Piece(g, plate, nd) for g in rects]
    tower = min(pieces, key=lambda p: (max(p.L, p.D) / min(p.L, p.D), -p.area))
    wings = [p for p in pieces if p is not tower]
    for w in wings:
        ends_and_corridor(w)
    band = None
    if wings:
        w = max(wings, key=lambda w: shared_len(tower, w))
        if w.corr is not None:
            tower.setup(w.axis)
            c0, c1 = across(w.axis, w.corr)
            v0, v1 = c0 - tower.wv(0), c1 - tower.wv(0)
            if v0 >= P["min_depth"] - EPS and tower.D - v1 >= P["min_depth"] - EPS:
                band = (v0, v1)
    ends_and_corridor(tower, band)
    connect(pieces, cuts)
    return plate, pieces, tower, cuts


# ── rows (world), merged across cuts when collinear ──────────────────────────
def world_rows(pieces):
    rows = []
    for p in pieces:
        for v0, v1 in p.rows:
            if p.ru[1] - p.ru[0] < EPS:
                continue
            a0, a1 = sorted((p.wu(p.ru[0]), p.wu(p.ru[1])))
            c0, c1 = sorted((p.wv(v0), p.wv(v1)))
            rows.append({"axis": p.axis, "a0": a0, "a1": a1, "c0": c0, "c1": c1})
    merged = True
    while merged:
        merged = False
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                r, q = rows[i], rows[j]
                if (r["axis"] == q["axis"] and abs(r["c0"] - q["c0"]) < 1e-3 and abs(r["c1"] - q["c1"]) < 1e-3
                        and (abs(r["a1"] - q["a0"]) < 1e-3 or abs(q["a1"] - r["a0"]) < 1e-3)):
                    r["a0"], r["a1"] = min(r["a0"], q["a0"]), max(r["a1"], q["a1"])
                    rows.pop(j)
                    merged = True
                    break
            if merged:
                break
    for r in rows:
        r["geom"] = wrect(r["axis"], r["a0"], r["a1"], r["c0"], r["c1"])
    return rows


# ── step 4: units ────────────────────────────────────────────────────────────
def allocate(rows, end_geoms, obst, boxes, mix):
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    """Returns (units [[geom, kind]], frags [geom], cuts {row index: [along]})."""
    ends = [g.difference(obst) for g in end_geoms]
    end_types = [type_for(g.area, allowed) for g in ends]
    free = [r["geom"].difference(obst) for r in rows]
    ok = [i for i, g in enumerate(free) if g.area >= MIN_UNIT - EPS]
    A = sum(free[i].area for i in ok)
    best = None
    for n in range(0, 30):
        want = _lr(mix, len(ends) + n)
        rem = dict(want)
        for t in end_types:
            if t and rem.get(t, 0) > 0:
                rem[t] -= 1
        while sum(rem.values()) > n:
            t = max(rem, key=lambda t: rem[t]); rem[t] -= 1
        while sum(rem.values()) < n:
            t = max(mix, key=lambda t: want[t] - rem[t] + mix[t] * 1e-3); rem[t] += 1
        tgt = sum(_TY[t][1] * k for t, k in rem.items())
        err = abs(A - tgt) / max(A, 1) if n else (1.0 if A >= MIN_UNIT else 0.0)
        if best is None or err < best[0] - 1e-9:
            best = (err, n, rem)
    _, n, rem = best
    types = sorted([t for t, k in rem.items() for _ in range(k)], key=lambda t: -_TY[t][1])
    k_r = _lr({i: free[i].area for i in ok}, n) if ok and n else {}
    units = [[g, "end"] for g in ends if g.area > EPS]
    frags, cuts_out = [], {}
    box_edges = {}
    for i, r in enumerate(rows):
        box_edges[i] = sorted({e for g in boxes for e in along(r["axis"], g)
                               if g.intersects(r["geom"]) and g.intersection(r["geom"]).area > 1e-3})
    for i, r in enumerate(rows):
        k = k_r.get(i, 0)
        if k == 0:
            mid = (r["a0"] + r["a1"]) / 2
            for a, b in ((r["a0"], mid), (mid, r["a1"])):
                g = wrect(r["axis"], a, b, r["c0"], r["c1"]).difference(obst)
                for x in getattr(g, "geoms", [g]):
                    if x.area > 1e-3:
                        frags.append(x)
            continue
        mine = [types.pop(0) if j % 2 == 0 else types.pop(-1) for j in range(k)]
        tot = sum(_TY[t][1] for t in mine)
        cuts, acc = [r["a0"]], r["a0"]
        for t in mine[:-1]:
            acc += (r["a1"] - r["a0"]) * _TY[t][1] / tot
            near = [e for e in box_edges[i] if abs(e - acc) <= P["snap"]]
            cuts.append(min(near, key=lambda e: abs(e - acc)) if near else acc)
        cuts.append(r["a1"])
        cuts_out[i] = cuts[1:-1]
        for j in range(len(mine)):
            g = wrect(r["axis"], cuts[j], cuts[j + 1], r["c0"], r["c1"]).difference(obst)
            parts = sorted(getattr(g, "geoms", [g]), key=lambda x: -x.area)
            if parts and parts[0].area > EPS:
                units.append([parts[0], "row"])
                frags += [x for x in parts[1:] if x.area > 1e-3]
    return units, frags, cuts_out


def merge_frags(units, frags, plate, obst):
    covered = unary_union([u[0] for u in units] + frags + [obst])
    left = plate.difference(covered)
    pool = list(frags) + [x for x in getattr(left, "geoms", [left]) if x.area > 1e-2]
    for f in sorted(pool, key=lambda g: -g.area):
        sh = [(u[0].buffer(1e-3).intersection(f.buffer(1e-3)).area, i) for i, u in enumerate(units)]
        sh = [x for x in sh if x[0] > 1e-5]
        if sh:
            i = max(sh)[1]
            units[i][0] = unary_union([units[i][0], f]).buffer(1e-4, join_style=2).buffer(-1e-4, join_style=2)
    return units


def evaluate(units, plate, circ, mix):
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    out = []
    pb = plate.exterior
    for g, kind in units:
        t = type_for(g.area, allowed)
        fac = g.exterior.intersection(pb.buffer(1e-3)).length if g.geom_type == "Polygon" else 0
        door = g.buffer(1e-3).intersection(circ.buffer(1e-3)).area / 2e-3
        nv = nverts(g)
        faults = []
        if t is None:
            faults.append("area")
        if fac < max(P["facade_min"], _TY[t][2] if t else 0) - 1e-6:
            faults.append("facade")
        if door < P["door"]:
            faults.append("door")
        if nv > 6:
            faults.append(f"{nv} sides" if nv < 99 else "split")
        out.append({"geom": g, "kind": kind, "type": t, "area": g.area, "facade": fac, "door": door,
                    "sides": nv, "faults": faults})
    counts = {t: sum(1 for u in out if u["type"] == t) for t in TYPES}
    want = _lr(mix, len(out))
    return out, {"units": len(out), "faults": sum(len(u["faults"]) for u in out),
                 "mix_err": sum(abs(counts[t] - want[t]) for t in TYPES), "counts": counts}


# ── step 3: core candidates on the tower corridor ────────────────────────────
def core_candidates(tower, rows, prov_cuts, plate, corridors):
    ax = tower.axis
    ha0, ha1 = sorted((tower.wu(tower.cu[0]), tower.wu(tower.cu[1])))
    b0, b1 = sorted((tower.wv(tower.band[0]), tower.wv(tower.band[1])))
    mid = (ha0 + ha1) / 2
    S, W, Lf = P["stair_l"], P["stair_w"], P["lift"]
    dark = tower.dark_side()  # 0: low across side is darker
    lo_side = lambda a, al, d: wrect(ax, a, a + al, b0 - d, b0)
    hi_side = lambda a, al, d: wrect(ax, a, a + al, b1, b1 + d)

    def row_cuts(side):
        cs = []
        for i, r in enumerate(rows):
            touches = abs(r["c1"] - b0) < 1e-3 if side == "lo" else abs(r["c0"] - b1) < 1e-3
            if touches and r["a1"] > ha0 and r["a0"] < ha1:
                cs += prov_cuts.get(i, [])
        return cs

    def row_ends(side):
        """Ends (a0, a1) of rows on this side that become one unit (no cut): a box slides to line up with one."""
        out = []
        for i, r in enumerate(rows):
            touches = abs(r["c1"] - b0) < 1e-3 if side == "lo" else abs(r["c0"] - b1) < 1e-3
            if touches and r["a1"] > ha0 and r["a0"] < ha1 and not prov_cuts.get(i):
                out.append((r["a0"], r["a1"]))
        return out

    cands = []
    if tower.mode == "double":
        s_side = "lo" if dark == 0 else "hi"
        l_side = "hi" if s_side == "lo" else "lo"
        put = {"lo": lo_side, "hi": hi_side}
        s_pos = {round(mid - S / 2, 3): "centred"}
        for c in row_cuts(s_side):
            s_pos.setdefault(round(c, 3), "on cut")
            s_pos.setdefault(round(c - S, 3), "on cut")
        for sa, why in s_pos.items():
            sc = sa + S / 2
            l_pos = {round(sc - Lf / 2, 3): "opposite"}
            for c in row_cuts(l_side):
                if abs(c - sc) <= P["lift_reach"]:
                    l_pos.setdefault(round(c, 3), "lift on cut")
                    l_pos.setdefault(round(c - Lf, 3), "lift on cut")
            if not any(w == "lift on cut" for w in l_pos.values()):
                # slide the lift so one end lines up with an end of its unit's corridor side (west first)
                for a0_, a1_ in row_ends(l_side):
                    l_pos.setdefault(round(a0_, 3), "lift flush west")
                    l_pos.setdefault(round(a1_ - Lf, 3), "lift flush east")
            for la, lwhy in l_pos.items():
                cands.append({"label": f"opposite, stair {s_side}, {why}, {lwhy}", "pos": abs(sc - mid),
                              "boxes": {"stair": put[s_side](sa, S, W), "lift": put[l_side](la, Lf, Lf)}})
        for k in (0, 1):  # (b) stair at a corridor end that meets a cut
            if tower.free[k]:
                continue
            for s_side in ("lo", "hi"):
                l_side = "hi" if s_side == "lo" else "lo"
                put = {"lo": lo_side, "hi": hi_side}
                # the stair stretches to the corridor length when the slack is under the snap distance
                S2 = (ha1 - ha0) if (ha1 - ha0) - S < P["snap"] else S
                sa = ha0 if k == 0 else ha1 - S2
                sc = sa + S2 / 2
                for lwhy, la in (("lift opposite", sc - Lf / 2),
                                 ("lift flush at cut", (ha0 if k == 0 else ha1 - Lf))):
                    cands.append({"label": f"stair at cut end, stair {s_side}, {lwhy}", "pos": abs(sc - mid),
                                  "boxes": {"stair": put[s_side](sa, S2, W), "lift": put[l_side](la, Lf, Lf)}})
    else:
        r_side = "hi" if (tower.band[0] < EPS) == (tower.axis == tower.axis) and tower.band[0] < EPS else "lo"
        put = hi_side if r_side == "hi" else lo_side
        pos = [("flush start", ha0, ha0 + S), ("flush end", ha1 - S, ha1 - S - Lf)]
        for c in row_cuts(r_side):
            pos += [("on cut", c, c + S), ("on cut", c - S, c - S - Lf)]
        for why, sa, la in pos:
            cands.append({"label": f"side by side, {why}", "pos": sa - ha0,
                          "boxes": {"stair": put(sa, S, W), "lift": put(la, Lf, Lf)}})
    ok, bad = [], []
    for c in cands:
        g = unary_union(list(c["boxes"].values()))
        if not plate.buffer(1e-3).contains(g):
            bad.append((c["label"], "outside plate"))
        elif g.intersection(corridors).area > 1e-3:
            bad.append((c["label"], "crosses a corridor"))
        else:
            ok.append(c)
    return ok, bad



# ── result schema (same keys as assembler.assemble_plate) ────────────────────
def _poly_list(g):
    return [x for x in getattr(g, "geoms", [g]) if x.geom_type == "Polygon" and x.area > 1e-3]


def _clean(coords):
    pts = [(round(x, 6), round(y, 6)) for x, y in coords]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    out = []
    for i, b in enumerate(pts):
        a, c = pts[i - 1], pts[(i + 1) % len(pts)]
        if abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) > 1e-9:
            out.append(b)
    return out


def _ring_out(g):
    return [[_r(x), _r(y)] for x, y in _clean(orient(g, 1.0).exterior.coords)]


def _typed(g, ext_buf, circ_buf):
    """Ring with extra vertices where the contact changes, and one type per edge."""
    ring = _clean(orient(g, 1.0).exterior.coords)
    poly, types = [], []
    for k in range(len(ring)):
        a, b = ring[k], ring[(k + 1) % len(ring)]
        seg = LineString([a, b])
        n = seg.length
        cuts = {0.0, n}
        for buf in (ext_buf, circ_buf):
            hit = seg.intersection(buf)
            for q in getattr(hit, "geoms", [hit]):
                if q.geom_type == "LineString" and q.length > 1e-3:
                    for c in q.coords:
                        cuts.add(round(seg.project(Point(c)), 4))
        cs = sorted(c for c in cuts if 0.0 <= c <= n)
        keep = [cs[0]]
        for c in cs[1:]:
            if c - keep[-1] > 1e-3:
                keep.append(c)
        if n - keep[-1] > 1e-9:
            keep.append(n)
        for i in range(len(keep) - 1):
            m = seg.interpolate((keep[i] + keep[i + 1]) / 2)
            kind = "external" if ext_buf.contains(m) else "facing_corridor" if circ_buf.contains(m) else "shared_wall"
            poly.append(seg.interpolate(keep[i]).coords[0])
            types.append(kind)
    return poly, types


def _entrance(poly, types, circ_buf):
    best, pt = -1.0, None
    n = len(poly)
    for i in range(n):
        if types[i] != "facing_corridor":
            continue
        a, b = poly[i], poly[(i + 1) % n]
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if L > best:
            best, pt = L, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    return pt


def _unit_record(i, u, ext_buf, circ_buf):
    g = u["geom"]
    poly, types = _typed(g, ext_buf, circ_buf)
    ent = _entrance(poly, types, circ_buf) or g.representative_point().coords[0]
    nv = len(_clean(g.exterior.coords))
    return {
        "id": f"u{i + 1}", "type": u["type"], "polygon": [[_r(x), _r(y)] for x, y in poly],
        "typed_edges": [{"edge_index": k, "type": t} for k, t in enumerate(types)],
        "entrance_point": [_r(ent[0]), _r(ent[1])],
        "depth": _r(_unit_depth(g)), "area": _r(g.area),
        "shape": "rect" if nv == 4 else "L" if nv == 6 else "polygon",
        "faults": list(u["faults"]),
    }


def _unit_depth(g):
    x0, y0, x1, y1 = g.bounds
    return min(x1 - x0, y1 - y0)


def _core_records(boxes):
    st, li = boxes["stair"], boxes["lift"]
    groups = [(st, li)] if st.intersection(li).length > 1e-6 else [(st, None), (None, li)]
    out = []
    for k, (s_, l_) in enumerate(groups):
        parts = [g for g in (s_, l_) if g is not None]
        u = unary_union(parts)
        x0, y0, x1, y1 = u.bounds
        out.append({
            "id": f"core-{k + 1}", "type": "stair_lift" if len(parts) == 2 else ("stair" if s_ is not None else "lift"),
            "polygon": _ring_out(u), "service_polygon": _ring_out(u), "lobby_polygon": [],
            "stair_polygon": _ring_out(s_) if s_ is not None else None,
            "lift_polygon": _ring_out(l_) if l_ is not None else None,
            "centroid": [_r(u.centroid.x), _r(u.centroid.y)],
            "width": _r(x1 - x0), "depth": _r(y1 - y0), "facades": [], "sun_frontage_m": 0.0,
        })
    return out


def _corridor_records(pieces, landings_left):
    rects, seen = [], None
    for p in pieces:
        for g in ([p.corr] if p.corr is not None else []) + p.corr_ext:
            h = g if seen is None else g.difference(seen)
            seen = g if seen is None else unary_union([seen, g])
            rects += _poly_list(h)
    out = []
    for k, g in enumerate(rects):
        x0, y0, x1, y1 = g.bounds
        horiz = (x1 - x0) >= (y1 - y0)
        mid = (y0 + y1) / 2 if horiz else (x0 + x1) / 2
        cl = [[_r(x0), _r(mid)], [_r(x1), _r(mid)]] if horiz else [[_r(mid), _r(y0)], [_r(mid), _r(y1)]]
        out.append({"id": f"hall-{k + 1}", "kind": "hall", "role": "corridor", "polygon": _ring_out(g),
                    "width": _r(min(x1 - x0, y1 - y0)), "centreline": cl})
    for j, g in enumerate(_poly_list(landings_left)):
        x0, y0, x1, y1 = g.bounds
        out.append({"id": f"landing-{j + 1}", "kind": "hall", "role": "landing", "polygon": _ring_out(g),
                    "width": _r(min(x1 - x0, y1 - y0)),
                    "centreline": [[_r((x0 + x1) / 2), _r((y0 + y1) / 2)]] * 2})
    return out, unary_union(rects) if rects else Polygon()


def _fail(status, reason, boundary, props, rejects=None, extra=None):
    return _empty(status, reason, boundary, props, extra, rejects)


def assemble_circulation_first(boundary_m, mix, street_edges=(), north_deg=0.0):
    """Circulation-first assembly on an orthogonal outline (metres). Same result schema as
    `assemble_plate`; cores add stair_polygon and lift_polygon, landings are corridors with role "landing".
    street_edges is accepted for symmetry and not used. Status "ok", "infeasible" or "unsupported";
    ValueError for a malformed mix. Units may carry `faults` (see each unit); status stays "ok"."""
    props = _proportions(mix)
    nd = 0.0 if north_deg is None else float(north_deg)
    try:
        pts, err = _prepare(boundary_m)
    except (TypeError, ValueError, IndexError):
        pts, err = None, "boundary_m must be a list of [x, y]"
    raw = [[_r(float(p[0])), _r(float(p[1]))] for p in boundary_m] if boundary_m else []
    if pts is None:
        return _fail("unsupported", err, raw, props)
    boundary = [[_r(x), _r(y)] for x, y in pts]
    mixw = {t: float(mix.get(t, 0)) for t in TYPES}
    plate, pieces, tower, cuts = setup_plate(pts, nd)
    if tower.mode == "none" or tower.corr is None:
        return _fail("infeasible", "no piece is deep enough for a corridor and one row of units", boundary, props)
    corridors = unary_union([g for p in pieces for g in ([p.corr] if p.corr is not None else []) + p.corr_ext])
    landings = unary_union([g for p in pieces for g in p.landings]) if any(p.landings for p in pieces) else Polygon()
    ends_all = [g for p in pieces for g in p.end_units]
    rows = world_rows(pieces)
    _, _, prov = allocate(rows, ends_all, unary_union([corridors, landings]), [], mixw)
    cands, bad = core_candidates(tower, rows, prov, plate, corridors)
    rejects = {k: 0 for k in REJECT_KEYS}
    for _, why in bad:
        rejects["outside_outline" if why == "outside plate" else "overlap"] += 1
    tried = len(cands) + len(bad)
    if not cands:
        return _fail("infeasible", "no core position fits the corridor", boundary, props, rejects,
                     {"candidates_tried": tried, "candidates_survived": 0})
    scored = []
    for c in cands:
        bx = list(c["boxes"].values())
        land = landings.difference(unary_union(bx))
        circ = unary_union([corridors, land])
        obst = unary_union([circ] + bx)
        units, frags, _ = allocate(rows, ends_all, obst, bx, mixw)
        units = merge_frags(units, frags, plate, obst)
        us, m = evaluate(units, plate, circ, mixw)
        m["circ_share"] = unary_union([circ] + bx).area / plate.area
        c.update(units=us, m=m, circ=circ, land=land)
        scored.append(((m["faults"], m["mix_err"], round(c["pos"], 2)), c))
    scored.sort(key=lambda t: t[0])
    best = scored[0][1]
    if not best["units"]:
        return _fail("infeasible", "no units fit", boundary, props, rejects,
                     {"candidates_tried": tried, "candidates_survived": len(cands)})
    ext_buf = plate.exterior.buffer(1e-3)
    circ_buf = best["circ"].buffer(1e-3)
    units = [_unit_record(i, u, ext_buf, circ_buf) for i, u in enumerate(best["units"])]
    cores = _core_records(best["boxes"])
    corr_recs, _ = _corridor_records(pieces, best["land"])
    covered = unary_union([u["geom"] for u in best["units"]] + [best["circ"]] + list(best["boxes"].values()))
    left = [g for g in _poly_list(plate.difference(covered)) if g.area > 1e-2]
    n = len(units)
    achieved = {t: sum(1 for u in units if u["type"] == t) for t in TYPES}
    want = _lr(props, n)
    err_t = {t: achieved[t] - want[t] for t in TYPES}
    commons = unary_union([best["circ"]] + list(best["boxes"].values())).area
    lob = [g for g in best["circ"].geoms] if hasattr(best["circ"], "geoms") else [best["circ"]]
    walk = 0.0
    if lob:
        c0 = max(lob, key=lambda g: g.area).centroid
        walk = max(abs(u["entrance_point"][0] - c0.x) + abs(u["entrance_point"][1] - c0.y) for u in units)
    metrics = {
        "units": n, "requested_mix": {t: _r(props[t]) for t in TYPES},
        "requested_counts": want, "achieved_counts": achieved, "mix_error_per_type": err_t,
        "mix_error_total": sum(abs(v) for v in err_t.values()),
        "mix_within_one": all(abs(v) <= _AP["mix_tolerance"] for v in err_t.values()),
        "commons_pct": round(100 * commons / plate.area, 2), "max_walk_m": _r(walk),
        "residual_m2": _r(sum(g.area for g in left)),
        "unit_areas_m2": [u["area"] for u in units],
        "l_units": sum(1 for u in units if u["shape"] == "L"),
        "plate_area_m2": _r(plate.area), "unit_area_total_m2": _r(sum(u["area"] for u in units)),
        "commons_m2": _r(commons), "core_m2": _r(sum(g.area for g in best["boxes"].values())),
        "lobby_m2": 0.0, "service_m2": _r(sum(g.area for g in best["boxes"].values())),
        "core_facades": [], "core_sun_frontage_m": 0.0, "north_deg": nd,
        "candidates_tried": tried, "candidates_survived": len(cands),
        "layout": "circulation_first", "core_label": best["label"],
        "unit_faults": sum(len(u["faults"]) for u in units), "circ_share": _r(best["m"]["circ_share"]),
    }
    typology = []
    for k, p in enumerate(pieces):
        typology.append({"id": f"w{k + 1}", "rect": [_r(v) for v in p.r], "length": _r(p.L), "depth": _r(p.D),
                         "access": {"double": "double_loaded", "single": "single_loaded", "none": "through"}[p.mode],
                         "host": p is tower})
    return {"status": "ok", "reason": "", "boundary": boundary, "typology": typology, "cores": cores,
            "corridors": corr_recs, "units": units, "residual": [_ring_out(g) for g in left],
            "metrics": metrics, "rejects": rejects}
