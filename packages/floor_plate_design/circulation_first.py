"""Circulation-first plate layout (project-44, prototype circ3.py, 2026-11-26). Brain only: no IO, no plotting.

    assemble_circulation_first(boundary_m, mix, street_edges=(), north_deg=0.0) -> dict

Same result schema as `assembler.assemble_plate`. Rules (order of work):
  0. Cut the outline into rectangles at the shortest reflex cut; the most compact piece is the tower.
  1. Wings set their corridor first (single: darker facade; double: middle); the tower corridor follows the
     wing corridor line. The junction comes first: the main wing takes only a corridor side the tower can
     continue, giving up its darker side when it must (`_build_pieces`). A candidate whose corridors are not one
     network, or whose core box does not open onto it, is rejected (`_circulation_fault`); none left: infeasible. End units (7.5 m deep) at free corridor ends. Rule 2 (corridor end): single-loaded,
     the corridor stops at the inner face of the full-depth end unit; double-loaded, the corridor keeps its
     width and runs into the end units so that each has at least `end_run` (1.2 m) of corridor long side
     clear of the core boxes for its door (`_tower_run`). No landing.
  2. Core on the tower corridor. Double: stair flat on the darker side, lift opposite; both can slide so a box
     edge sits on a unit cut. A tower corridor end that meets a cut also gets the stair flush at that end
     (stretched to the corridor when the slack is under 1 m), lift opposite or flush at the cut.
     Single: stair and lift side by side, flush to a corridor end or on a cut.
  3. Rows between corridor and facade are cut into units by the mix; strips too small are merged into a neighbour.
  4. Rules 4 and 3 (`plan_ends`, before the geometry): end units ranked from north to south (`north_rank`, ties
     to the east) take the largest types of the mix; each end group's depth = target area / unit width. Rows
     take the remaining types from north to south, larger units at each row's northern end; labels follow the
     mix counts within each type's limits (`assign_types`).
  5. Rule 5 (lift): more than three units take a double lift box (4.0 x 2.0 m, long side on the corridor); both
     sizes are tried and only candidates whose unit count matches their lift count. Turned stair: where the row
     is at least `stair_l` deep from corridor to facade, the stair may stand with its short side (`stair_w`) on
     the corridor; its door is on that short side (`stair_turned` in the core record). Rule 7: where the row is
     deeper than the stair by `stair_void_min` (1.0 m) or more, the strip behind it to the far face is cut from
     the plate as a void (`voids`; the boundary is unchanged; unit edges on it are external); otherwise the stair
     stretches to the far face. Turned and flat candidates compete in the rule 6 ranking.
  6. Core placement, two passes (rule 6). Pass 1 lays the units out with no core (rows cut by the mix, leftovers
     merged); an end group that would leave a strip too short for a unit before a dead end runs to it (rule 3
     exception, `depth_by` "dead_end"). Pass 2 places the stair and lift with an edge on pass 1's walls along
     the corridor (party walls, unit ends, the plate edge at a dead end; not a decomposition line, not the outer
     facade at a free end), each scored on pass 1's cuts kept ("walls kept") and on rows cut afresh. Check: a
     box whose edge no longer continues as a wall is moved once to the nearest wall of its own result. Every
     unit keeps 1.2 m of corridor frontage. Ranking: hard faults (area, facade, door), mix beyond its tolerance,
     orientation misses, box area inside the planned end units, alignment, residual area (plate left outside
     units, corridors and boxes), most units, notch cost (vertices beyond a rectangle, summed), raw mix error, party wall
     before cut line, stair offset from the corridor middle.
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
         stair_l=6.0, stair_w=3.2, lift=2.0, lift2=(4.0, 2.0), lift2_above=3, end_run=1.2, stair_void_min=1.0, adj_min=1.0,
         door=0.9, facade_min=2.4, snap=1.0, lift_reach=4.0)
_TY = {t: (_AP["types"][t]["min_area"], _AP["types"][t]["target_area"], _AP["types"][t]["min_frontage"]) for t in TYPES}
MAXF = _AP["max_area_factor"]
EPS = 1e-6
# Stage 1 requirements (a layout that breaks one is never returned): H1 daylight ("facade"), H2 access ("door"),
# H4 minimum area ("small"), H0 a unit in one piece ("split"). H3 and the corridor network: `_circulation_fault`.
REQUIRED_FAULTS = ("facade", "door", "small", "split")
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


def _one_piece(g, neck=0.1):
    """H0: one polygon, no holes, and no neck thinner than `neck` (two parts joined by a line or a sliver,
    e.g. across a corridor, are two pieces)."""
    if g.geom_type != "Polygon" or len(g.interiors):
        return False
    core = g.buffer(-neck / 2, join_style=2)
    return core.is_empty or core.geom_type == "Polygon"


def nverts(g):
    if not _one_piece(g):
        return 99
    g = g.simplify(0.01)
    if g.geom_type != "Polygon" or len(g.interiors):
        return 99
    return len(g.exterior.coords) - 1



# ── pieces ───────────────────────────────────────────────────────────────────
class Piece:
    def __init__(s, poly, plate, north, axis=None):
        s.poly, s.plate, s.north = poly, plate, north
        s.r = poly.bounds
        w, h = s.r[2] - s.r[0], s.r[3] - s.r[1]
        s.axis0 = axis or ("x" if w >= h else "y")  # own axis (long side, or forced for a spur arm)
        s.spur = axis is not None
        s.setup(s.axis0)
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


# ── steps 1 and 2: end units and corridor (rule 2: corridor end) ─────────────
def ends_and_corridor(s, band=None, depths=None):
    """Steps 1-2 for one piece. `depths` {(end k, half): depth} sets each end group's depth (rule 3); a group
    not in it gets the default (`end_depth`, capped so the corridor keeps `min_corr`). Half 0 is v < band
    middle, half 1 the other side; a single-loaded end is one group (half 0). Each row keeps its own span:
    rows are (v0, v1, u0, u1). `cu` is the corridor span: from the shallower end group to the shallower one."""
    nf = sum(s.free)
    e_def = min(P["end_depth"], (s.L - P["min_corr"]) / nf) if nf else 0.0
    depths = depths or {}
    h = P["hall"]
    s.end_units, s.end_slots, s.landings, s.corr_ext = [], [], [], []
    if s.mode == "none":
        s.band, s.rows, s.corr, s.cu = None, [(0.0, s.D, 0.0, s.L)], None, (0.0, s.L)
        return
    if band is not None:
        s.band = band
    elif s.mode == "double":
        s.band = (s.D / 2 - h / 2, s.D / 2 + h / 2)
    else:
        s.band = (0.0, h) if s.dark_side() == 0 else (s.D - h, s.D)
    a0, a1 = s.band
    c = sum(s.band) / 2
    halves = [(0.0, c), (c, s.D)] if s.mode == "double" else [(0.0, s.D)]
    e = {(k, j): (depths.get((k, j), e_def) if s.free[k] else 0.0) for k in (0, 1) for j in range(len(halves))}
    span = lambda j: (e[(0, j)], s.L - e[(1, j)])
    if s.mode == "double":
        s.rows = [(0.0, a0) + span(0), (a1, s.D) + span(1)]
    else:
        s.rows = [((a1, s.D) if a0 < EPS else (0.0, a0)) + span(0)]
    s.cu = (min(e[(0, j)] for j in range(len(halves))), s.L - min(e[(1, j)] for j in range(len(halves))))
    run = [P["end_run"] if (fr and s.mode == "double") else 0.0 for fr in s.free]
    s.corr = s.rect(s.cu[0] - run[0], s.cu[1] + run[1], a0, a1)
    for k, fr in enumerate(s.free):
        if not fr:
            continue
        for j, (lo, hi) in enumerate(halves):
            d = e[(k, j)]
            u0, u1 = (0, d) if k == 0 else (s.L - d, s.L)
            n = max(1, math.ceil((hi - lo) / P["end_max_w"] - 1e-9))
            for i in range(n):
                g = s.rect(u0, u1, lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n)
                s.end_units.append(g)
                v0, v1 = lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n
                s.end_slots.append({"k": k, "half": j, "width": (hi - lo) / n, "geom": g, "v": (v0, v1),
                                    "face": (s.pt(s.L * k, v0), s.pt(s.L * k, v1))})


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


def _continuation(tower, w):
    """The tower band (local v0, v1) that continues wing `w`'s corridor line, or None when the tower cannot
    carry it (less than `min_depth` of units left on a side). Sets the tower's axis to the wing's."""
    if w.corr is None:
        return None
    tower.setup(w.axis)
    c0, c1 = across(w.axis, w.corr)
    v0, v1 = c0 - tower.wv(0), c1 - tower.wv(0)
    if v0 < -EPS or v1 > tower.D + EPS:
        return None
    # each side keeps a row of units (min_depth). A tower too shallow to be double-loaded may instead carry the
    # corridor along its own outer edge, single-loaded, with no row on that side (F3, 2026-12-01)
    edge = tower.mode != "double" or getattr(tower, "spur_edge", False)
    lo_ok = v0 >= P["min_depth"] - EPS or (edge and v0 <= EPS)
    hi_ok = tower.D - v1 >= P["min_depth"] - EPS or (edge and tower.D - v1 <= EPS)
    if lo_ok and hi_ok and (v0 > EPS or tower.D - v1 > EPS):
        return (max(v0, 0.0), min(v1, tower.D))
    return None


def _build_pieces(tower, wings, depths, own=False):
    """Steps 1-2 for every piece. `own` (spur variant "own"): the tower keeps its own long axis and default band;
    the wing corridors join it through `connect` (an L or T corridor). A spur arm (`Piece.spur`) is never the
    main wing. The junction comes first: the wing that shares most edge with the tower (the
    main wing) may only take a corridor side the tower corridor can continue. A single-loaded main wing takes its
    darker side when both sides continue, else the side that does (it gives up that facade for access). When no
    side continues, the darker side stays and the candidate check in `assemble_circulation_first` rejects the
    split circulation."""
    cand = [w for w in wings if not w.spur]
    main = max(cand, key=lambda w: shared_len(tower, w)) if cand else None
    for w in wings:
        if w is main and w.mode == "single" and not own:
            h = P["hall"]
            sides = [(0.0, h), (w.D - h, w.D)]
            if w.dark_side() == 1:
                sides.reverse()
            for band in sides:
                ends_and_corridor(w, band=band, depths=depths.get(id(w)))
                if _continuation(tower, w) is not None:
                    break
            else:
                ends_and_corridor(w, band=sides[0], depths=depths.get(id(w)))
        else:
            ends_and_corridor(w, depths=depths.get(id(w)))
    if own:
        tower.setup(tower.axis0)
        ends_and_corridor(tower, None, depths.get(id(tower)))
        return
    band = _continuation(tower, main) if main is not None else None
    if band is not None and tower.mode == "double" and (band[0] <= EPS or band[1] >= tower.D - EPS):
        tower.mode = "single"  # the band on an edge (spur rest piece): one row, on the other side
    ends_and_corridor(tower, band, depths.get(id(tower)))


def _row_continues(p, j, k, pieces):
    """True when row j of piece p carries on across p's end k into a collinear row of another piece."""
    if len(p.rows) <= j:
        return False
    v0, v1 = sorted((p.wv(p.rows[j][0]), p.wv(p.rows[j][1])))
    cut = p.wu(p.L if k == 1 else 0.0)
    for q in pieces:
        if q is p or q.axis != p.axis:
            continue
        for r in q.rows:
            w0, w1 = sorted((q.wv(r[0]), q.wv(r[1])))
            a0, a1 = sorted((q.wu(r[2]), q.wu(r[3])))
            if abs(w0 - v0) < 1e-3 and abs(w1 - v1) < 1e-3 and (abs(a0 - cut) < 1e-3 or abs(a1 - cut) < 1e-3):
                return True
    return False


def plan_ends(pieces, plate, nd, mix):
    """Rules 4 and 3 before any geometry. The end units are ordered from north to south by the most northern
    end of their outer face (`face_rank`; independent of depth, ties to the east). They take the
    largest types of the mix pool in that order; the pool is the mix (`_lr`) at the unit count whose target
    areas best fill the plate less corridors and core. Rule 3: each end group's depth = mean target area of its
    units / unit width. On a piece with both ends free, two groups that overrun the slab, or leave a row too
    short for a unit, are scaled to meet. Returns ({id(piece): {(k, half): depth}}, {id(piece): [type per
    end slot]})."""
    allowed = [t for t in TYPES if mix.get(t, 0) > 0]
    slots = [(p, i) for p in pieces for i in range(len(p.end_slots))]
    if not allowed or not slots:
        return {}, {}
    order = face_rank([p.end_slots[i]["face"] for p, i in slots], nd)
    corr = unary_union([p.corr for p in pieces if p.corr is not None])
    usable = plate.area - corr.area - (P["stair_l"] * P["stair_w"] + P["lift"] ** 2)
    n = min(range(len(slots), 41), key=lambda n: abs(usable - sum(_TY[t][1] * k for t, k in _lr(mix, n).items())))
    want = _lr(mix, n)
    pool = sorted([t for t in allowed for _ in range(want[t])], key=lambda t: -RANK[t])
    smallest = min(allowed, key=lambda t: RANK[t])
    types = [None] * len(slots)
    for rank, i in enumerate(order):
        types[i] = pool[rank] if rank < len(pool) else smallest
    depths, out_types = {}, {}
    for p in pieces:
        idx = [s for s, (q, _) in enumerate(slots) if q is p]
        out_types[id(p)] = [types[s] for s in idx]
        grp = {}
        for s in idx:
            sl = p.end_slots[slots[s][1]]
            grp.setdefault((sl["k"], sl["half"]), []).append(_TY[types[s]][1] / sl["width"])
        d = {key: sum(v) / len(v) for key, v in grp.items()}
        why = {key: "target" for key in d}
        planned = {}
        for j in {key[1] for key in d}:
            row_v = (p.rows[j][1] - p.rows[j][0]) if p.mode == "double" else p.rows[0][1] - p.rows[0][0]
            if (0, j) in d and (1, j) in d:
                tot = d[(0, j)] + d[(1, j)]
                if tot > p.L or (p.L - tot) * row_v < MIN_UNIT:
                    f = p.L / tot
                    d[(0, j)], d[(1, j)] = d[(0, j)] * f, d[(1, j)] * f
                    why[(0, j)] = why[(1, j)] = "scaled"
            else:
                # one free end: a strip too short for a unit that runs to a dead end (a cut no row continues
                # across, or the plate edge) joins the end group, so the plan's party walls are the final ones
                k = 0 if (0, j) in d else 1
                rest = p.L - d[(k, j)]
                if EPS < rest and rest * row_v < MIN_UNIT and not _row_continues(p, j, 1 - k, pieces):
                    planned[(k, j)] = d[(k, j)]
                    d[(k, j)], why[(k, j)] = p.L, "dead_end"
            for k in (0, 1):
                if (k, j) in d:
                    d[(k, j)] = min(d[(k, j)], p.L)
        depths[id(p)] = d
        p.depth_by = why
        p.depth_planned = {key: planned.get(key, d[key]) for key in d}
    return depths, out_types


# "own" is not in the candidate set: the wing corridor crosses the host rows and splits units (2026-12-01 test)
SPURS = (None, 0, 1)


def _spur_split(tower, wings, cuts, plate, nd, j):
    """Spur variant j (0: the tower side v < band, 1: v > band). With the tower on the main wing's axis, the
    tower part beyond the cross corridor on side j (an arm) becomes its own piece with its corridor across the
    tower axis (a spur), joined to the cross corridor by `connect`. The rest of the tower keeps the cross
    corridor on its edge and stays the tower. None when the arm is shorter than `end_depth` or narrower than a
    single-loaded slab, or when the tower carries no cross corridor."""
    if tower.band is None:
        return None
    a0, a1 = tower.band
    lo, hi = (0.0, a0) if j == 0 else (a1, tower.D)
    if hi - lo < P["end_depth"] - EPS or tower.L < P["min_depth"] + P["hall"] - EPS:
        return None
    arm_g = tower.rect(0.0, tower.L, lo, hi)
    rest_g = tower.rect(0.0, tower.L, a1, tower.D) if j == 0 else tower.rect(0.0, tower.L, 0.0, a0)
    if rest_g.area < EPS:
        return None
    perp = "y" if tower.axis == "x" else "x"
    arm = Piece(arm_g, plate, nd, axis=perp)
    rest = Piece(rest_g.union(tower.rect(0.0, tower.L, a0, a1)), plate, nd)
    rest.spur_edge = True
    cut = arm_g.exterior.intersection(rest.poly.buffer(1e-6))
    return rest, wings + [arm], cuts + [cut]


def setup_plate(pts, nd, mix=None, host=None, spur=None):
    """`host`: index of the piece that carries the core (the tower); default the most compact piece.
    `spur` (rule 9, L and T corridors): None, the tower on the main wing's axis (cross corridor); "own", the tower
    keeps its own long axis and the wing corridors join it; 0 or 1, a spur into that arm of the tower
    (`_spur_split`). Returns None when the variant does not apply (same layout as None, or no arm)."""
    plate = Polygon(pts).buffer(0)
    rects, cuts = decompose(plate)
    pieces = [Piece(g, plate, nd) for g in rects]
    tower = (pieces[host] if host is not None and 0 <= host < len(pieces)
             else min(pieces, key=lambda p: (max(p.L, p.D) / min(p.L, p.D), -p.area)))
    wings = [p for p in pieces if p is not tower]
    own = spur == "own"
    _build_pieces(tower, wings, {}, own)
    if spur is not None and not wings:
        return None
    if spur in (0, 1):
        sp = _spur_split(tower, wings, cuts, plate, nd, spur)
        if sp is None:
            return None
        tower, wings, cuts = sp
        pieces = [tower] + wings
        _build_pieces(tower, wings, {})
        if tower.band is None or tower.corr is None:
            return None
    elif own:
        ref = Piece(tower.poly, plate, nd)
        _build_pieces(ref, [Piece(w.poly, plate, nd) for w in wings], {})
        if ref.axis == tower.axis0:
            return None  # the tower already runs on its own axis: same layout as spur None
    depths, types = plan_ends(pieces, plate, nd, mix) if mix else ({}, {})
    if depths:
        _build_pieces(tower, wings, depths, own)
    for p in pieces:
        p.end_types = types.get(id(p), [None] * len(p.end_slots))
        by = getattr(p, "depth_by", {})
        p.end_depth_by = [by.get((sl["k"], sl["half"]), "default") for sl in p.end_slots]
        # the planned (target-depth) part of each end unit; a dead-end extension is not part of it
        dp = getattr(p, "depth_planned", {})
        p.end_planned = []
        for sl in p.end_slots:
            dd = dp.get((sl["k"], sl["half"]))
            if dd is None:
                p.end_planned.append(sl["geom"])
            else:
                u0, u1 = (0.0, dd) if sl["k"] == 0 else (p.L - dd, p.L)
                p.end_planned.append(p.rect(u0, u1, *sl["v"]))
    connect(pieces, cuts)
    if spur in (0, 1):
        # the core goes in the spur arm, beside the spur (rule 2's corridor run takes the spur past the boxes)
        tower = next(w for w in wings if w.spur)
    return plate, pieces, tower, cuts


# ── rows (world), merged across cuts when collinear ──────────────────────────
def world_rows(pieces):
    rows = []
    for p in pieces:
        for v0, v1, ru0, ru1 in p.rows:
            if ru1 - ru0 < EPS:
                continue
            a0, a1 = sorted((p.wu(ru0), p.wu(ru1)))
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
def _open(g, r=0.01):
    """Morphological opening: drops strips thinner than 2 r (slivers left by a box edge a hair off a wall)."""
    if g.is_empty:
        return g
    h = g.buffer(-r, join_style=2).buffer(r, join_style=2)
    return h if not h.is_empty else g


def allocate(rows, end_geoms, obst, boxes, mix, end_plan=None, north_deg=0.0, end_by=None, fixed=None, keep=None):
    """Returns (units [[geom, kind, planned type]], frags [geom], cuts {row index: [along]}). `end_plan`: the
    type planned for each end unit (rules 3-4); without it an end unit's type is the nearest by area.
    `keep`, a dict, receives the row plan ({"k_r", "picks", "cuts"}); `fixed`, a plan kept that way (pass 1),
    is reused as it stands: the same units per row and the same cuts, the core boxes only taking area."""
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    ends = [_open(g.difference(obst)) for g in end_geoms]
    end_types = list(end_plan) if end_plan else [type_for(g.area, allowed) for g in ends]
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
        # counts that miss the mix (planned end types + row types against `want`) weigh in, so that two
        # near-equal area fits go to the one that keeps the mix
        got = {t: rem.get(t, 0) + sum(1 for x in end_types if x == t) for t in want}
        err += 0.05 * sum(abs(got[t] - want[t]) for t in want)
        if best is None or err < best[0] - 1e-9:
            best = (err, n, rem)
    _, n, rem = best
    types = sorted([t for t, k in rem.items() for _ in range(k)], key=lambda t: -_TY[t][1])
    k_r = _lr({i: free[i].area for i in ok}, n) if ok and n else {}
    if fixed is not None:
        k_r = dict(fixed["k_r"])
    units = [[g, "end", (end_plan[j] if end_plan else None), (end_by[j] if end_by else "default")]
             for j, g in enumerate(ends) if g.area > EPS]
    frags, cuts_out = [], {}
    box_edges = {}
    for i, r in enumerate(rows):
        box_edges[i] = sorted({e for g in boxes for e in along(r["axis"], g)
                               if g.intersects(r["geom"]) and g.intersection(r["geom"]).area > 1e-3})
    # rule 4 in rows: rows take their types from north to south (the first pick is the largest); in each row
    # the larger types sit at the row's northern end (eastern when the row runs east-west of north)
    nv, ev = north_east(north_deg)
    picks = {}
    for i in (north_rank([r["geom"] for r in rows], north_deg) if fixed is None else []):
        k = k_r.get(i, 0)
        mine = sorted([types.pop(0) if j % 2 == 0 else types.pop(-1) for j in range(k)], key=lambda t: -_TY[t][1])
        d = (1.0, 0.0) if rows[i]["axis"] == "x" else (0.0, 1.0)
        s_n, s_e = d[0] * nv[0] + d[1] * nv[1], d[0] * ev[0] + d[1] * ev[1]
        if (s_n if abs(s_n) > 1e-6 else s_e) > 0:  # north lies towards a1
            mine.reverse()
        picks[i] = mine
    if fixed is not None:
        picks = {i: list(v) for i, v in fixed["picks"].items()}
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
        mine = picks[i]
        tot = sum(_TY[t][1] for t in mine)
        if fixed is not None and i in fixed["cuts"]:
            cuts = [r["a0"]] + list(fixed["cuts"][i]) + [r["a1"]]
        else:
            cuts, acc = [r["a0"]], r["a0"]
            for t in mine[:-1]:
                acc += (r["a1"] - r["a0"]) * _TY[t][1] / tot
                near = [e for e in box_edges[i] if abs(e - acc) <= P["snap"]]
                cuts.append(min(near, key=lambda e: abs(e - acc)) if near else acc)
            cuts.append(r["a1"])
        cuts_out[i] = cuts[1:-1]
        for j in range(len(mine)):
            g = _open(wrect(r["axis"], cuts[j], cuts[j + 1], r["c0"], r["c1"]).difference(obst))
            parts = sorted(getattr(g, "geoms", [g]), key=lambda x: -x.area)
            if parts and parts[0].area > EPS:
                units.append([parts[0], "row", None, None])
                frags += [x for x in parts[1:] if x.area > 1e-3]
    if keep is not None:
        keep.update(k_r=dict(k_r), picks={i: list(v) for i, v in picks.items()}, cuts=dict(cuts_out))
    return units, frags, cuts_out


def merge_frags(units, frags, plate, obst, record=None):
    """Rule 8 v1: merges each leftover piece into the unit it shares most edge with, when that edge is at least
    `adj_min` (1.0 m, a door width); a piece with no such unit stays residual. The 1.4 x target cap is checked
    in `score` once types are assigned. `record`, when a list, receives {"polygon", "area", "index"} per piece
    merged (index into `units`)."""
    covered = unary_union([u[0] for u in units] + frags + [obst])
    left = plate.difference(covered)
    pool = list(frags) + [x for x in getattr(left, "geoms", [left]) if x.area > 1e-2]
    for f in sorted(pool, key=lambda g: -g.area):
        sh = [(f.boundary.intersection(u[0].buffer(1e-3)).length, i) for i, u in enumerate(units)]
        sh = [x for x in sh if x[0] >= P["adj_min"] - 1e-6]
        if sh:
            i = max(sh)[1]
            if record is not None:
                record.append({"polygon": f, "area": f.area, "index": i})
            units[i][0] = unary_union([units[i][0], f]).buffer(1e-4, join_style=2).buffer(-1e-4, join_style=2)
    return units


# ── rule 4: orientation ──────────────────────────────────────────────────────
RANK = {"3B2b": 4, "2B2b": 3, "2B1b": 2, "1B1b": 1}


def north_east(north_deg):
    """Canvas unit vectors (+y down) for north and east, from the bearing of north."""
    th = math.radians(north_deg)
    return (math.sin(th), -math.cos(th)), (math.cos(th), math.sin(th))


def face_rank(faces, north_deg, tie=0.1):
    """Rule 4 order of end units: indices from north to south by the most northern end of each outer face
    (the slab end), to `tie` m; a tie goes to the more eastern point. The face does not move with the depth
    rule 3 gives, so the order holds after sizing."""
    n, e = north_east(north_deg)
    dn = lambda q: q[0] * n[0] + q[1] * n[1]
    de = lambda q: q[0] * e[0] + q[1] * e[1]
    top = [max(f, key=lambda q: (round(dn(q) / tie), de(q))) for f in faces]
    return sorted(range(len(faces)), key=lambda i: (-round(dn(top[i]) / tie), -de(top[i])))


def north_rank(geoms, north_deg, tie=0.1):
    """Rule 4 order: indices from the most northern unit to the most southern (centroid projected on north,
    to `tie` m); a tie goes to the more eastern unit. At 0 deg the north-east corner unit leads, then the
    north-west one; at 45 deg the units on the north-east facade lead."""
    n, e = north_east(north_deg)
    key = lambda i: (-round((geoms[i].centroid.x * n[0] + geoms[i].centroid.y * n[1]) / tie),
                     -(geoms[i].centroid.x * e[0] + geoms[i].centroid.y * e[1]))
    return sorted(range(len(geoms)), key=key)


def _fits(t, area, fac):
    return (_TY[t][0] - EPS <= area <= MAXF * _TY[t][1] + EPS) and fac >= max(P["facade_min"], _TY[t][2]) - 1e-6


def assign_types(geoms, facs, plate, north_deg, mix, fixed=None):
    """Rule 4. Labels each unit with a type: the counts follow the mix (`_lr`); of the units not fixed, the two
    most northern (`north_rank`) take the largest types that fit, the rest are matched by area. Every label stays within the type's area and frontage limits; a unit no pooled type fits gets its
    nearest type by area (`type_for`), which shows as mix error. `fixed` {index: type}: labels planned before
    the geometry (end units, rules 3-4), kept when they fit; they leave the pool. Returns (labels, misses)."""
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    n = len(geoms)
    if not n or not allowed:
        return [type_for(g.area, allowed) for g in geoms], 0
    want = _lr(mix, n)
    pool = sorted([t for t in allowed for _ in range(want[t])], key=lambda t: -RANK[t])
    full = list(pool)
    areas = [g.area for g in geoms]
    fixed = {i: t for i, t in (fixed or {}).items() if t and _fits(t, areas[i], facs[i])}
    for t in fixed.values():
        if t in pool:
            pool.remove(t)
    corners = [i for i in north_rank(geoms, north_deg) if i not in fixed][:2]
    corner_all = corners
    choices = [()]
    for _ in corners:  # every type choice for the corner units, in order
        choices = [c + (t,) for c in choices for t in dict.fromkeys(pool) if (c + (t,)).count(t) <= pool.count(t)]
    best = None
    for ch in choices:
        labels, rest = [None] * n, list(pool)
        for i, t in fixed.items():
            labels[i] = t
        for i, t in zip(corners, ch):
            labels[i] = t
            rest.remove(t)
        idx = sorted((i for i in range(n) if labels[i] is None), key=lambda i: areas[i])
        rest_s = sorted(rest, key=lambda t: _TY[t][1])
        rest_s = rest_s[len(rest_s) - len(idx):] if len(rest_s) > len(idx) else rest_s
        for i, t in zip(idx, rest_s):
            labels[i] = t
        labels = [t or type_for(areas[i], allowed) or allowed[0] for i, t in enumerate(labels)]
        unfit = sum(1 for i in range(n) if not _fits(labels[i], areas[i], facs[i]))
        ranked = sorted(pool, key=lambda t: -RANK[t])
        miss = sum(abs(RANK[ranked[k]] - RANK[labels[i]]) for k, i in enumerate(corner_all) if k < len(ranked))
        cost = sum(abs(areas[i] - _TY[labels[i]][1]) for i in range(n))
        if best is None or (unfit, miss, cost) < best[0]:
            best = ((unfit, miss, cost), labels)
    (_, miss, _), labels = best
    labels = [t if _fits(t, areas[i], facs[i]) else type_for(areas[i], allowed) for i, t in enumerate(labels)]
    return labels, miss


REPAIR_FAULTS = ("facade", "door", "small")


def repair_units(units, us, plate, circ, mix, north_deg=0.0, record=None, evaluate_fn=None):
    """F2 (2026-12-01): a unit failing H1 (facade), H2 (door) or H4 (small) joins one adjacent unit that has its
    own corridor access, sharing at least `adj_min` of wall. Of the partners, the joined unit must be one piece,
    reach the smallest allowed minimum area and `facade_min` of facade; among those, the one closest to a type's
    target wins. Repeats until no unit fails or no join is possible (then the candidate fails the requirement
    filter). `record`, a list of merged leftover records ({"index"}), is re-indexed as units are removed.
    Returns (units, us, m, joins)."""
    evaluate_fn = evaluate_fn or evaluate
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    a_min = min(_TY[t][0] for t in allowed) if allowed else MIN_UNIT
    pb = plate.exterior.buffer(1e-3)
    joins, m = 0, None
    for _ in range(len(units)):
        failing = sorted((i for i, u in enumerate(us) if set(u["faults"]) & set(REPAIR_FAULTS)),
                         key=lambda i: us[i]["area"])
        best = None
        for i in failing:
            g = units[i][0]
            for j, u in enumerate(us):
                if j == i or u["door"] < P["end_run"] - 1e-6 or set(u["faults"]) & set(REPAIR_FAULTS):
                    continue
                if g.boundary.intersection(units[j][0].buffer(1e-3)).length < P["adj_min"] - 1e-6:
                    continue
                h = unary_union([g, units[j][0]]).buffer(1e-4, join_style=2).buffer(-1e-4, join_style=2)
                if not _one_piece(h) or h.area < a_min - EPS:
                    continue
                if h.exterior.intersection(pb).length < P["facade_min"] - 1e-6:
                    continue
                cost = min(abs(h.area - _TY[t][1]) for t in allowed) if allowed else 0.0
                if best is None or (cost, i, j) < best[0]:
                    best = ((cost, i, j), i, j, h)
            if best is not None:
                break  # repair the smallest failing unit first
        if best is None:
            break
        _, i, j, h = best
        units[j][0] = h
        del units[i]
        if record is not None:
            for x in record:
                x["index"] = j if x["index"] == i else x["index"]
                if x["index"] > i:
                    x["index"] -= 1
        joins += 1
        us, m = evaluate_fn(units, plate, circ, mix, north_deg)
    return units, us, m, joins


def split_oversize(units, us, plate, circ, mix, north_deg=0.0, evaluate_fn=None):
    """Split (2026-12-01): a unit above 1.4 x its type's target (`oversize`) is cut in two across its corridor
    edge when both parts meet every requirement (one piece, smallest allowed minimum area, `end_run` of
    corridor, `facade_min` of facade, and no requirement fault after re-labelling). The cut closest to type
    targets for both parts wins (cuts every 0.1 m). Repeats while an oversize unit can be split.
    Returns (units, us, m, splits)."""
    evaluate_fn = evaluate_fn or evaluate
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    if not allowed:
        return units, us, None, 0
    a_min = min(_TY[t][0] for t in allowed)
    pb = plate.exterior.buffer(1e-3)
    cb = circ.buffer(1e-3)
    tcost = lambda a: min(abs(a - _TY[t][1]) for t in allowed)
    splits, m = 0, None
    tried = set()
    for _ in range(len(units) + 4):
        over = [i for i, u in enumerate(us) if "oversize" in u["faults"] and i not in tried]
        if not over:
            break
        i = max(over, key=lambda k: us[k]["area"])
        g = units[i][0]
        door = g.boundary.intersection(cb)
        segs = [x for x in getattr(door, "geoms", [door]) if x.length > 1e-6]
        if not segs:
            tried.add(i)
            continue
        x0_, y0_, x1_, y1_ = max(segs, key=lambda x: x.length).bounds
        ax = "x" if (x1_ - x0_) >= (y1_ - y0_) else "y"  # the corridor edge runs along ax; cuts cross it
        lo, hi = along(ax, g)
        best = None
        a = lo + 1.0
        while a <= hi - 1.0 + 1e-9:
            big = 1e4
            ha = box(lo - 1, -big, a, big) if ax == "x" else box(-big, lo - 1, big, a)
            hb = box(a, -big, hi + 1, big) if ax == "x" else box(-big, a, big, hi + 1)
            pa, pb_ = g.intersection(ha), g.intersection(hb)
            ok = all(_one_piece(p) and p.area >= a_min - EPS
                     and p.boundary.intersection(cb).length >= P["end_run"] - 1e-6
                     and p.exterior.intersection(pb).length >= P["facade_min"] - 1e-6 for p in (pa, pb_))
            if ok:
                cost = (tcost(pa.area) + tcost(pb_.area), abs(a - (lo + hi) / 2))
                if best is None or cost < best[0]:
                    best = (cost, pa, pb_)
            a = round(a + 0.1, 6)
        tried.add(i)
        if best is None:
            continue
        _, pa, pb_ = best
        trial = [list(u) for u in units]
        trial[i][0] = pa
        trial[i][2] = None  # the planned type no longer holds
        trial.append([pb_, trial[i][1], None, None])
        us2, m2 = evaluate_fn(trial, plate, circ, mix, north_deg)
        if any(set(u["faults"]) & set(REQUIRED_FAULTS) for u in us2):
            continue
        units[:] = trial
        us, m = us2, m2
        splits += 1
        tried = set()
    return units, us, m, splits


def evaluate(units, plate, circ, mix, north_deg=0.0):
    allowed = tuple(t for t in TYPES if mix.get(t, 0) > 0)
    out = []
    pb = plate.exterior
    geoms = [u[0] for u in units]
    facs = [g.exterior.intersection(pb.buffer(1e-3)).length if g.geom_type == "Polygon" else 0 for g in geoms]
    fixed = {i: u[2] for i, u in enumerate(units) if len(u) > 2 and u[2]}
    labels, miss = assign_types(geoms, facs, plate, north_deg, mix, fixed)
    for (g, kind, *extra), t, fac in zip(units, labels, facs):
        door = g.buffer(1e-3).intersection(circ.buffer(1e-3)).area / 2e-3
        nv = nverts(g)
        faults = []
        if t is None:  # no allowed type fits the area
            if g.area < min(_TY[a][0] for a in allowed) - EPS:
                faults.append("small")  # H4: below the smallest allowed type's minimum area (requirement)
            else:
                t = max(allowed, key=lambda a: _TY[a][1])  # larger than every cap: largest type, oversize
                faults.append("oversize")  # a preference, not a requirement
        if fac < max(P["facade_min"], _TY[t][2] if t else 0) - 1e-6:
            faults.append("facade")
        if door < P["end_run"] - 1e-6:  # every unit keeps 1.2 m of corridor frontage for its entrance
            faults.append("door")
        if nv > 6:
            faults.append(f"{nv} sides" if nv < 99 else "split")
        out.append({"geom": g, "kind": kind, "type": t, "area": g.area, "facade": fac, "door": door,
                    "sides": nv, "faults": faults, "depth_by": extra[1] if len(extra) > 1 else None})
    counts = {t: sum(1 for u in out if u["type"] == t) for t in TYPES}
    want = _lr(mix, len(out))
    return out, {"units": len(out), "faults": sum(len(u["faults"]) for u in out),
                 "mix_err": sum(abs(counts[t] - want[t]) for t in TYPES), "counts": counts, "orient_miss": miss,
                 # beyond the tolerance of the mix (within 1 unit per type, `mix_tolerance`)
                 "mix_over": sum(max(0, abs(counts[t] - want[t]) - _AP["mix_tolerance"]) for t in TYPES)}


# ── step 3: core candidates on the tower corridor ────────────────────────────
def core_candidates(tower, rows, prov_cuts, plate, corridors, lift=None, walls=None):
    """Core positions on the tower corridor. `lift` (along, across) sizes the lift box: single (2.0 x 2.0) by
    default, double (4.0 x 2.0, `lift2`) under rule 5, its long side on the corridor. `walls` {"lo", "hi"}:
    the along positions of the final unit edges on each corridor side (pass 1, `_side_walls`); box edges are
    placed on them. Without it, the provisional row cuts and end-unit faces stand in."""
    ax = tower.axis
    ha0, ha1 = sorted((tower.wu(tower.cu[0]), tower.wu(tower.cu[1])))
    b0, b1 = sorted((tower.wv(tower.band[0]), tower.wv(tower.band[1])))
    mid = (ha0 + ha1) / 2
    S, W = P["stair_l"], P["stair_w"]
    LW, LD = lift or (P["lift"], P["lift"])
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

    def party_walls(side):
        """Party walls a box edge may sit on: the final unit edges on that side (pass 1), else the row cuts and
        the faces of the end units. A decomposition line (wing cut) is not one; a box may cross it."""
        if walls is not None:
            return list(walls[side])
        cs = list(row_cuts(side))
        if tower.mode == "double":
            j = 0 if side == "lo" else 1
            if tower.free[0]:
                cs.append(tower.wu(tower.rows[j][2]))
            if tower.free[1]:
                cs.append(tower.wu(tower.rows[j][3]))
        return sorted(set(round(c, 6) for c in cs))

    def row_depth(side, a0, a1):
        """Depth from the corridor to the row's far face (facade) for a box at along [a0, a1] on `side`, or None
        when no single row holds that span (end-unit zone)."""
        for r in rows:
            touches = abs(r["c1"] - b0) < 1e-3 if side == "lo" else abs(r["c0"] - b1) < 1e-3
            if touches and r["a0"] - EPS <= a0 and a1 <= r["a1"] + EPS:
                return (b0 - r["c0"]) if side == "lo" else (r["c1"] - b1)
        return None

    def turned(side, sa):
        """Rule 5, turned stair: short side (stair_w) on the corridor; only where the row is at least stair_l
        deep. Rule 7: where the row is deeper by `stair_void_min` or more, the stair keeps its length and the
        strip behind it to the far face is a void; otherwise it stretches to the far face. Returns
        (box, void or None), or None."""
        d = row_depth(side, sa, sa + W)
        if d is None or d < S - EPS:
            return None
        put_ = {"lo": lo_side, "hi": hi_side}[side]
        if d - S >= P["stair_void_min"] - EPS:
            full, g = put_(sa, W, d), put_(sa, W, S)
            return g, full.difference(g)
        return put_(sa, W, d), None

    cands = []
    if tower.mode == "double":
        s_side = "lo" if dark == 0 else "hi"
        l_side = "hi" if s_side == "lo" else "lo"
        put = {"lo": lo_side, "hi": hi_side}
        s_pos = {round(mid - S / 2, 6): "centred"}
        for c in party_walls(s_side):
            s_pos.setdefault(round(c, 6), "on party wall")
            s_pos.setdefault(round(c - S, 6), "on party wall")
        for sa, why in s_pos.items():
            sc = sa + S / 2
            l_pos = {round(sc - LW / 2, 6): "opposite"}
            for c in party_walls(l_side):
                if abs(c - sc) <= P["lift_reach"]:
                    l_pos.setdefault(round(c, 6), "lift on cut")
                    l_pos.setdefault(round(c - LW, 6), "lift on cut")
            for la, lwhy in l_pos.items():
                cands.append({"label": f"opposite, stair {s_side}, {why}, {lwhy}", "pos": abs(sc - mid),
                              "boxes": {"stair": put[s_side](sa, S, W), "lift": put[l_side](la, LW, LD)}})
        # turned stair (rule 5): short side on the corridor, on a party wall or centred
        t_pos = {round(mid - W / 2, 6): "centred"}
        for c in party_walls(s_side):
            t_pos.setdefault(round(c, 6), "on party wall")
            t_pos.setdefault(round(c - W, 6), "on party wall")
        for sa, why in t_pos.items():
            tg = turned(s_side, sa)
            if tg is None:
                continue
            g, vd = tg
            sc = sa + W / 2
            l_pos = {round(sc - LW / 2, 6): "opposite"}
            for c in party_walls(l_side):
                if abs(c - sc) <= P["lift_reach"]:
                    l_pos.setdefault(round(c, 6), "lift on cut")
                    l_pos.setdefault(round(c - LW, 6), "lift on cut")
            for la, lwhy in l_pos.items():
                cands.append({"label": f"opposite, stair {s_side} turned, {why}, {lwhy}", "pos": abs(sc - mid),
                              "boxes": {"stair": g, "lift": put[l_side](la, LW, LD)},
                              "voids": [vd] if vd is not None else []})
        # each side's own row span: end groups of different depth (rule 3) give the two sides different spans
        side_span = {sd: tuple(sorted((tower.wu(tower.rows[j][2]), tower.wu(tower.rows[j][3]))))
                     for sd, j in (("lo", 0), ("hi", 1))}
        for k in (0, 1):  # (b) stair at a corridor end that meets a cut
            if tower.free[k]:
                continue
            for s_side in ("lo", "hi"):
                l_side = "hi" if s_side == "lo" else "lo"
                put = {"lo": lo_side, "hi": hi_side}
                s0, s1 = side_span[s_side]
                l0, l1 = side_span[l_side]
                # the stair stretches to its side's row length when the slack is under the snap distance;
                # it never shrinks below `stair_l` (a minimum)
                S2 = (s1 - s0) if 0.0 <= (s1 - s0) - S < P["snap"] else S
                sa = s0 if k == 0 else s1 - S2
                sc = sa + S2 / 2
                for lwhy, la in (("lift opposite", sc - LW / 2),
                                 ("lift flush at cut", (l0 if k == 0 else l1 - LW))):
                    cands.append({"label": f"stair at cut end, stair {s_side}, {lwhy}", "pos": abs(sc - mid),
                                  "boxes": {"stair": put[s_side](sa, S2, W), "lift": put[l_side](la, LW, LD)}})
                # the stair edge on a party wall near this end, crossing the cut line when it must
                for c in party_walls(s_side):
                    for sa_ in (c, c - S):
                        if not (s0 - EPS <= sa_ + S / 2 <= s1 + S + EPS) and not (s0 - S - EPS <= sa_ <= s1 + EPS):
                            continue
                        sc_ = sa_ + S / 2
                        for lwhy, la in (("lift opposite", sc_ - LW / 2),
                                         ("lift flush at cut", (l0 if k == 0 else l1 - LW))):
                            cands.append({"label": f"stair on party wall, stair {s_side}, {lwhy}",
                                          "pos": abs(sc_ - mid),
                                          "boxes": {"stair": put[s_side](sa_, S, W),
                                                    "lift": put[l_side](la, LW, LD)}})
    else:
        r_side = "hi" if (tower.band[0] < EPS) == (tower.axis == tower.axis) and tower.band[0] < EPS else "lo"
        put = hi_side if r_side == "hi" else lo_side
        pos = [("flush start", ha0, ha0 + S), ("flush end", ha1 - S, ha1 - S - LW)]
        for c in party_walls(r_side):
            pos += [("on party wall", c, c + S), ("on party wall", c - S, c - S - LW)]
        for why, sa, la in pos:
            cands.append({"label": f"side by side, {why}", "pos": sa - ha0,
                          "boxes": {"stair": put(sa, S, W), "lift": put(la, LW, LD)}})
        # turned stair (rule 5): short side on the corridor, the lift beside it
        t_pos = [("flush start", ha0, ha0 + W), ("flush end", ha1 - W, ha1 - W - LW)]
        for c in party_walls(r_side):
            t_pos += [("on party wall", c, c + W), ("on party wall", c - W, c - W - LW)]
        for why, sa, la in t_pos:
            tg = turned(r_side, sa)
            if tg is not None:
                g, vd = tg
                cands.append({"label": f"side by side, stair turned, {why}", "pos": sa - ha0,
                              "boxes": {"stair": g, "lift": put(la, LW, LD)},
                              "voids": [vd] if vd is not None else []})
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
            if c - keep[-1] > 2e-3:  # the contact buffers are 1 mm: closer splits are slivers
                keep.append(c)
        if n - keep[-1] > 2e-3:
            keep.append(n)
        elif len(keep) > 1:
            keep[-1] = n  # a split within 2 mm of the end would leave a sliver edge
        else:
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
        "faults": list(u["faults"]), "kind": u["kind"],
        **({"depth_by": u["depth_by"]} if u["kind"] == "end" and u.get("depth_by") else {}),
    }


def _unit_depth(g):
    x0, y0, x1, y1 = g.bounds
    return min(x1 - x0, y1 - y0)


def _band_world(tower):
    return tuple(sorted((tower.wv(tower.band[0]), tower.wv(tower.band[1]))))


def _side_walls(tower, geoms, plate):
    """Pass 1: along positions of the unit edges across the tower corridor axis that end on each corridor side
    line (party walls, unit ends, the plate edge at a dead end). Kept within one stair length of the tower."""
    ax = tower.axis
    b0, b1 = _band_world(tower)
    t0, t1 = sorted((tower.wu(0.0), tower.wu(tower.L)))
    lo_lim, hi_lim = t0 - P["stair_l"] - P["snap"], t1 + P["stair_l"] + P["snap"]
    out = {"lo": set(), "hi": set()}
    rings = [list(g.exterior.coords) for g in geoms if g.geom_type == "Polygon"] + [list(plate.exterior.coords)]
    for ring in rings:
        for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
            a_, c0_, c1_ = (x0, y0, y1) if ax == "x" else (y0, x0, x1)
            if abs(((x1 - x0) if ax == "x" else (y1 - y0))) > 1e-6:
                continue  # not across the corridor axis
            if not (lo_lim <= a_ <= hi_lim):
                continue
            lo_c, hi_c = sorted((c0_, c1_))
            if abs(hi_c - b0) < 1e-3 or (lo_c < b0 - 1e-3 < hi_c and lo_c <= b0 - 1.0):
                out["lo"].add(round(a_, 6))
            if abs(lo_c - b1) < 1e-3 or (lo_c < b1 + 1e-3 < hi_c and hi_c >= b1 + 1.0):
                out["hi"].add(round(a_, 6))
    # the outer facade at a free end is the end units' facade, not a wall for the core
    for k in (0, 1):
        if tower.free[k]:
            fe = round(tower.wu(tower.L * k), 6)
            for v in out.values():
                v.discard(fe)
    return {k: sorted(v) for k, v in out.items()}


def _box_side(tower, g):
    b0, b1 = _band_world(tower)
    c0, c1 = across(tower.axis, g)
    return "lo" if c1 <= b0 + 1e-3 else "hi"


def _box_aligned(tower, g, geoms, plate, others=()):
    """Check: a box edge across the corridor axis continues, past the box's outer face, as a wall: a party wall
    between two units, the plate edge, or the wall between a unit and another core box (`others`; a lift beside
    a turned stair). A box notched into the middle of a unit fails."""
    ax = tower.axis
    side = _box_side(tower, g)
    a0, a1 = along(ax, g)
    c0, c1 = across(ax, g)
    probe_c = c0 - 0.05 if side == "lo" else c1 + 0.05
    for a_ in (a0, a1):
        pt = Point(a_, probe_c) if ax == "x" else Point(probe_c, a_)
        if plate.boundary.distance(pt) < 0.01 or not plate.contains(pt):  # outside: the box reaches the facade
            return True
        if sum(1 for u in geoms if u.boundary.distance(pt) < 0.01) >= 2:
            return True
        if any(o.boundary.distance(pt) < 0.01 for o in others if o is not g) \
                and any(u.boundary.distance(pt) < 0.01 for u in geoms):
            return True
    return False


def _resnap(tower, g, walls):
    """The box moved the shortest way so that one edge across the axis sits on a wall of its side."""
    ax = tower.axis
    a0, a1 = along(ax, g)
    c0, c1 = across(ax, g)
    L_ = a1 - a0
    opts = [w - a0 for w in walls[_box_side(tower, g)]] + [w - a1 for w in walls[_box_side(tower, g)]]
    opts = [d for d in opts if abs(d) > 1e-3]
    if not opts:
        return None
    d = min(opts, key=abs)
    return wrect(ax, a0 + d, a1 + d, c0, c1)


def _circulation_fault(circ, boxes):
    """Stage 1 contract: the corridors form one network and every core box opens onto it. Returns a reason, or
    "" when it holds. (Every unit entrance on that network follows: `evaluate` faults a unit without a door.)"""
    parts = _poly_list(circ.buffer(1e-3))
    if len(parts) != 1:
        return f"corridors in {len(parts)} parts"
    net = parts[0]
    for k, g in enumerate(boxes):
        if g.boundary.intersection(net.buffer(1e-3)).length < P["end_run"] - 1e-6:
            return f"core box {k + 1} does not open onto the corridor along {P['end_run']} m"
    return ""


def _lift_cars(g):
    """Cars in a lift box: 2 for the double box of rule 5 (long side at least 1.5 x the short), else 1."""
    x0, y0, x1, y1 = g.bounds
    a, b = sorted((x1 - x0, y1 - y0))
    return 2 if b >= 1.5 * a - 1e-6 else 1


def _core_records(boxes, corridors=None):
    """`stair_turned`: the stair's short side lies on the corridor (rule 5); its door is on that short side."""
    st, li = boxes["stair"], boxes["lift"]
    stair_turned = False
    if corridors is not None:
        x0, y0, x1, y1 = st.bounds
        sh = [box(x0, y0 - .05, x1, y0), box(x0, y1, x1, y1 + .05)] if (x1 - x0) < (y1 - y0) else \
             [box(x0 - .05, y0, x0, y1), box(x1, y0, x1 + .05, y1)]
        stair_turned = any(q.intersection(corridors).area > 1e-4 for q in sh)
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
            "lift_cars": _lift_cars(l_) if l_ is not None else 0,
            "stair_turned": bool(s_ is not None and stair_turned),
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


def _tower_run(tower, boxes):
    """Rule 2, double-loaded tower: the corridor extended at each free end so that the end units keep at least
    `end_run` of corridor long side between the corridor end and the nearer of their face or a core box."""
    if tower.mode != "double" or tower.corr is None:
        return tower.corr
    ax = tower.axis
    A0, A1 = along(ax, tower.corr)
    c0, c1 = across(ax, tower.corr)
    ha0, ha1 = sorted((tower.wu(tower.cu[0]), tower.wu(tower.cu[1])))
    R = P["end_run"]
    if tower.free[0]:
        A0 = min(A0, min([ha0] + [along(ax, g)[0] for g in boxes]) - R)
    if tower.free[1]:
        A1 = max(A1, max([ha1] + [along(ax, g)[1] for g in boxes]) + R)
    lo, hi = along(ax, box(*tower.r))
    return wrect(ax, max(A0, lo), min(A1, hi), c0, c1)


def _fail(status, reason, boundary, props, rejects=None, extra=None):
    out = _empty(status, reason, boundary, props, extra, rejects)
    out.setdefault("voids", [])
    out.setdefault("merged", [])
    return out


def assemble_circulation_first(boundary_m, mix, street_edges=(), north_deg=0.0):
    """Circulation-first assembly on an orthogonal outline (metres). Same result schema as
    `assemble_plate`; cores add stair_polygon and lift_polygon, landings are corridors with role "landing".
    street_edges is accepted for symmetry and not used. Status "ok", "infeasible" or "unsupported";
    ValueError for a malformed mix. A returned layout meets every requirement (H0-H4, see REQUIRED_FAULTS);
    units may still carry preference faults (sides, oversize).
    Host fallback (F3): the core goes in the most compact piece; when that gives no feasible layout, every other
    piece is tried as host and the best feasible layout by the preference key is returned."""
    def run(host):
        best, first = None, None
        for sp in SPURS:
            rr = _assemble(boundary_m, mix, street_edges, north_deg, host, sp)
            if sp is None:
                first = rr
            if rr["status"] == "ok":
                rr["metrics"]["spur"] = sp
                # a spur wins only on the main preferences (residual to unit count, key[:7]); on a tie, no spur
                k = rr["_key"]
                rr["_key"] = tuple(k[:7]) + (0 if sp is None else 1,) + tuple(k[7:])
                if best is None or rr["_key"] < best["_key"]:
                    best = rr
        return best, first

    best, r = run(None)
    if best is not None:
        best.pop("_key", None)
        return best
    if r["status"] != "infeasible":
        return r
    try:
        pts, _ = _prepare(boundary_m)
        n = len(decompose(Polygon(pts).buffer(0))[0]) if pts is not None else 0
    except (TypeError, ValueError, IndexError):
        n = 0
    for h in range(n):
        rr, _ = run(h)
        if rr is not None and (best is None or rr["_key"] < best["_key"]):
            best = rr
    if best is None:
        return r
    best.pop("_key", None)
    best["metrics"]["host_fallback"] = True
    return best


def _assemble(boundary_m, mix, street_edges=(), north_deg=0.0, host=None, spur=None):
    """One assembly with the core in piece `host` (None: the most compact piece) and corridor variant `spur`
    (`setup_plate`). The ok result carries the preference key as "_key" for the host and spur choice;
    `assemble_circulation_first` removes it. A variant that does not apply returns status "n/a"."""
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
    setup = setup_plate(pts, nd, mixw, host, spur)
    if setup is None:
        return _fail("n/a", "spur variant does not apply", boundary, props)
    plate, pieces, tower, cuts = setup
    if tower.mode == "none" or tower.corr is None:
        return _fail("infeasible", "no piece is deep enough for a corridor and one row of units", boundary, props)
    corridors = unary_union([g for p in pieces for g in ([p.corr] if p.corr is not None else []) + p.corr_ext])
    landings = unary_union([g for p in pieces for g in p.landings]) if any(p.landings for p in pieces) else Polygon()
    ends_all = [g for p in pieces for g in p.end_units]
    end_plan = [t for p in pieces for t in p.end_types]
    rows = world_rows(pieces)
    end_by = [w for p in pieces for w in p.end_depth_by]
    end_planned = unary_union([g for p in pieces for g in p.end_planned]) if ends_all else Polygon()
    base_obst = unary_union([corridors, landings])
    # pass 1: the final unit walls without a core (rows cut by the mix, leftovers merged)
    plan1 = {}
    p_units, p_frags, prov = allocate(rows, ends_all, base_obst, [], mixw, end_plan, nd, end_by, keep=plan1)
    p_units = merge_frags(p_units, p_frags, plate, base_obst)
    walls = _side_walls(tower, [u[0] for u in p_units], plate)
    # pass 2: core boxes placed on those walls. Rule 5: more than `lift2_above` units take the double lift. The
    # count depends on the core, so both sizes are tried and a candidate counts only when its unit count
    # matches its lift; none consistent: all count.
    cands, bad = [], []
    for lift_n, dims in ((1, None), (2, P["lift2"])):
        ok_, bad_ = core_candidates(tower, rows, prov, plate, corridors, dims, walls)
        for c in ok_:
            c["lift_n"] = lift_n
            c["label"] += ", double lift" if lift_n == 2 else ""
        cands += ok_
        bad += bad_
    rejects = {k: 0 for k in REJECT_KEYS}
    for _, why in bad:
        rejects["outside_outline" if why == "outside plate" else "overlap"] += 1
    tried = len(cands) + len(bad)
    if not cands:
        return _fail("infeasible", "no core position fits the corridor", boundary, props, rejects,
                     {"candidates_tried": tried, "candidates_survived": 0})

    def score(c):
        bx = list(c["boxes"].values())
        fixed = plan1 if c.get("walls") == "fixed" else None
        # rule 7 voids (behind a turned stair): cut from the plate; their edges count as facade
        vds = [v for v in c.get("voids", []) if v.area > 1e-3]
        pe = plate.difference(unary_union(vds)) if vds else plate
        land = landings.difference(unary_union(bx))
        trun = _tower_run(tower, bx)
        circ = unary_union([corridors, land] + ([trun] if trun is not None else []))
        obst = unary_union([circ] + bx + vds)
        units, frags, _ = allocate(rows, ends_all, obst, bx, mixw, end_plan, nd, end_by, fixed=fixed)
        mrec = []
        units = merge_frags(units, frags, pe, obst, mrec)
        us, m = evaluate(units, pe, circ, mixw, nd)
        if any(set(u["faults"]) & set(REPAIR_FAULTS) for u in us):  # F2: repair before the requirement filter
            units, us, m2, joins = repair_units(units, us, pe, circ, mixw, nd, mrec)
            if joins:
                m = m2
            c["repairs"] = joins
        if any("oversize" in u["faults"] for u in us):  # split units over 1.4 x target when both parts qualify
            units, us, m3, splits = split_oversize(units, us, pe, circ, mixw, nd)
            if splits:
                m = m3
            c["splits"] = splits
        m["circ_share"] = unary_union([circ] + bx).area / plate.area
        # notch cost: vertices beyond a rectangle, summed over the units (an L costs 2, a U 4)
        m["notch"] = sum(min(u["sides"], 12) - 4 for u in us if u["sides"] > 4)
        geoms = [u["geom"] for u in us]
        aligned = all(_box_aligned(tower, g, geoms, pe, bx) for g in bx)
        c.update(units=us, m=m, circ=circ, land=land, merged=mrec, trun=trun, why=_circulation_fault(circ, bx),
                 aligned=aligned, pe=pe, vds=vds)
        on_wall = 0 if "party wall" in c["label"] else 1
        # shape is ranked by notch cost; the "sides" fault stays on the unit for the report only
        # requirements (stage 1 contract): H1 facade, H2 door, H4 small, plus a unit split in parts (H0).
        # H3 (core opening) and one corridor network are checked in `_circulation_fault` (c["why"]).
        hard_k = [f for u in us for f in u["faults"] if f in REQUIRED_FAULTS]
        hard = len(hard_k)
        c["hard_kinds"] = hard_k
        m["oversize"] = sum(1 for u in us if "oversize" in u["faults"])
        # boxes keep out of the planned end units (rules 3-4 sized and oriented them); m2, to 0.5
        m["end_bite"] = round(unary_union(bx).intersection(end_planned).area * 2) / 2
        # mix counts only beyond its tolerance here; within it, alignment and shape come first and the raw
        # mix error breaks ties
        # plate area left outside every unit, corridor and box (a strip too narrow for a unit); m2, to 0.5.
        # Residual and unit count rank before notch cost, so a lower notch never pays for a lost unit.
        left = pe.difference(unary_union(geoms + [circ] + bx)).area
        m["residual"] = round(left * 2) / 2 if left > 0.5 else 0.0
        # preferences, for layouts that meet every requirement: fill the plate first, then the mix, then the rest
        c["hard"] = hard
        c["key"] = (m["residual"], m["oversize"], m["mix_over"], m["orient_miss"], m["end_bite"],
                    0 if aligned else 1, -len(us), m["notch"], m["mix_err"], on_wall, round(c["pos"], 2))
        return c

    def valid(c):
        return not c["why"] and plate.buffer(1e-3).contains(unary_union(list(c["boxes"].values()))) \
            and unary_union(list(c["boxes"].values())).intersection(corridors).area <= 1e-3 \
            and c["boxes"]["stair"].intersection(c["boxes"]["lift"]).area <= 1e-6

    # each position is scored twice: on pass 1's walls kept as they stand, and with the rows cut afresh
    cands = [dict(c, walls=w, label=c["label"] + (", walls kept" if w == "fixed" else ""))
             for c in cands for w in ("fixed", "free")]
    scored, split = [], []
    for c in cands:
        score(c)
        if c["why"]:
            split.append(c)
            continue
        scored.append((c["key"], c))
    # check: a box that does not sit on a final wall is moved once to the nearest wall of its own result
    for _, c in list(scored):
        if c["aligned"]:
            continue
        geoms = [u["geom"] for u in c["units"]]
        cw = _side_walls(tower, geoms, plate)
        moved = dict(c["boxes"])
        for k_, g in c["boxes"].items():
            if not _box_aligned(tower, g, geoms, c["pe"], list(c["boxes"].values())):
                ng = _resnap(tower, g, cw)
                if ng is not None:
                    moved[k_] = ng
        if moved == c["boxes"]:
            continue
        vds2 = list(c.get("voids", []))
        if vds2 and moved["stair"] is not c["boxes"]["stair"]:  # the void moves with the stair
            dx = moved["stair"].bounds[0] - c["boxes"]["stair"].bounds[0]
            dy = moved["stair"].bounds[1] - c["boxes"]["stair"].bounds[1]
            vds2 = [affinity.translate(v, dx, dy) for v in vds2]
        c2 = {"label": c["label"] + ", re-snapped", "pos": c["pos"], "lift_n": c["lift_n"], "boxes": moved,
              "walls": c.get("walls"), "voids": vds2}
        score(c2)
        if valid(c2) and c2["aligned"]:
            scored.append((c2["key"], c2))
    # requirements filter: only layouts with no H0-H4 failure are returned; the rest never win on preference
    failing = [c for _, c in scored if c["hard"]]
    scored = [t for t in scored if not t[1]["hard"]]
    if not scored:
        tally = {}
        for c in failing:
            for f in set(c["hard_kinds"]):
                tally[f] = tally.get(f, 0) + 1
        for c in split:
            tally["circulation"] = tally.get("circulation", 0) + 1
        names = {"facade": "a unit without enough facade (H1)", "door": "a unit without corridor access (H2)",
                 "small": "a unit below minimum area (H4)", "split": "a unit in pieces",
                 "circulation": "corridors not connected or a core box not opening onto them (H3)"}
        why = "; ".join(f"{names[k]}: {v}" for k, v in sorted(tally.items(), key=lambda kv: -kv[1]))
        return _fail("infeasible", f"no layout meets the requirements ({len(failing) + len(split)} candidates; {why})"
                     if tally else "no core position fits the corridor", boundary, props, rejects,
                     {"candidates_tried": tried, "candidates_survived": 0, "requirement_failures": tally})
    consistent = [t for t in scored if (len(t[1]["units"]) > P["lift2_above"]) == (t[1]["lift_n"] == 2)]
    scored = consistent or scored
    scored.sort(key=lambda t: t[0])
    best = scored[0][1]
    if not best["units"]:
        return _fail("infeasible", "no units fit", boundary, props, rejects,
                     {"candidates_tried": tried, "candidates_survived": len(cands)})
    pe = best["pe"]
    ext_buf = pe.exterior.buffer(1e-3)  # void edges (rule 7) count as external
    circ_buf = best["circ"].buffer(1e-3)
    units = [_unit_record(i, u, ext_buf, circ_buf) for i, u in enumerate(best["units"])]
    cores = _core_records(best["boxes"], best["circ"])
    if best["trun"] is not None:
        # keep the corridor as scored: the run adds to it (the run is clipped to the tower; `connect` may have
        # carried the tower corridor beyond it to meet a spur or wing)
        u = best["trun"] if tower.corr is None else unary_union([tower.corr, best["trun"]])
        if u.geom_type == "Polygon" and abs(u.envelope.area - u.area) < 1e-6:
            tower.corr = u.envelope  # one rectangle: one corridor record
        else:
            tower.corr_ext = tower.corr_ext + _poly_list(best["trun"].difference(tower.corr))
    corr_recs, _ = _corridor_records(pieces, best["land"])
    covered = unary_union([u["geom"] for u in best["units"]] + [best["circ"]] + list(best["boxes"].values()))
    left = [g for g in _poly_list(pe.difference(covered)) if g.area > 1e-2]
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
        "unit_faults": sum(len(u["faults"]) for u in units), "orient_miss": best["m"]["orient_miss"],
        "notch": best["m"]["notch"], "core_aligned": best["aligned"], "circ_share": _r(best["m"]["circ_share"]),
        "voids_m2": _r(sum(v.area for v in best["vds"])),
    }
    typology = []
    for k, p in enumerate(pieces):
        typology.append({"id": f"w{k + 1}", "rect": [_r(v) for v in p.r], "length": _r(p.L), "depth": _r(p.D),
                         "access": {"double": "double_loaded", "single": "single_loaded", "none": "through"}[p.mode],
                         "host": p is tower})
    merged = [{"polygon": _ring_out(x["polygon"]), "area": _r(x["area"]), "unit_id": f"u{x['index'] + 1}"}
              for x in best["merged"] if x["polygon"].geom_type == "Polygon"]
    return {"status": "ok", "reason": "", "boundary": boundary, "typology": typology, "cores": cores,
            "corridors": corr_recs, "units": units, "residual": [_ring_out(g) for g in left], "merged": merged,
            "voids": [{"id": f"void-{k + 1}", "kind": "stair_void", "polygon": _ring_out(v), "area": _r(v.area)}
                      for k, v in enumerate(best["vds"])],
            "metrics": metrics, "rejects": rejects, "_key": best["key"]}
