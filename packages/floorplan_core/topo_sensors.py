"""
topo_sensors.py — Stage-1 sensor registry for a retrieved / generated plan.

Sensors are the central development object of the harness (build plan §2). Each
sensor has a fixed contract:

    kind:  "hard" | "soft"          hard = a compliance gate; soft = amenity score
    evaluate(ctx) -> {ok, failing_rooms, margin, detail}
        ok:            bool
        failing_rooms: [room_id, ...]
        margin:        float — signed distance to the pass boundary (0 = at it,
                       negative = failing by this much). The continuous signal the
                       Objective needs to tell whether a move got closer.

The registry is open: the interface never changes, the set of sensors grows. The
regulatory basis and thresholds live in `projects/project-44/docs/bads-sensor-model.md`
(Better Apartment Design Standards, Victoria). Topology checks read the room graph
and the derived room↔boundary layer; geometric checks (min size, room depth) read
the Stage-0 polygons. Category sets are reused from topo_signature so retrieval,
these sensors, and the generator judge by one rule set.

Public API:
    run_sensors(plan, room_edges, requirements=None, target_boundary=None,
                spec=None) -> {summary, checks}
"""

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon as SPoly, Point as SPoint
from shapely.ops import unary_union

from packages.floorplan_core.topo_signature import (
    _label,
    BEDROOMS,
    COMMON,
    PRIVATE,
    TRANSIT,
    DAYLIGHT_NEEDING,
    WINDOW_MIN_WIDTH_M,   # shared with the raycast that drops narrower contacts
    boundary_eps,
    contact_runs,
)
from packages.floorplan_core.room_norms import (
    MINIMUM_SIZES, SCALE,
    KITCHEN_LIVING_MAX_RATIO, OPEN_KITCHEN_AREA_MM2, OPEN_KITCHEN_WIDTH_MM, OPEN_KITCHEN_LONG_SIDE_COVER,
    OPEN_KITCHEN_LONG_SIDE_WALL_MM, OPEN_COMPONENT_ALLOWANCE_MM2,
    OPEN_EDGE_MIN_WALL_COMMON_MM, DOOR_MIN_WALL_MM, HALL_CLEAR_MM, HALL_NECK_LOST_M2,
)

# Habitable rooms (BADS): bedrooms + living/dining/kitchen. These need daylight
# (D26) and are subject to the depth limit (D25). Distinct from topo_signature's
# DAYLIGHT_NEEDING (which excludes kitchen/dining and drives boundary_capacity's
# frontage demand): a kitchen needs light, but via its open-plan component, not by
# demanding its own boundary frontage. See bads-sensor-model.md §3.
HABITABLE = BEDROOMS | COMMON

# ── thresholds (data; see bads-sensor-model.md) ───────────────────────────────
CEILING_MM = 2700               # assumed ceiling height (BADS depth is ×ceiling)
DEPTH_SINGLE_MM = 2.5 * CEILING_MM      # D25 single-aspect habitable room: 6750 mm
DEPTH_OPENPLAN_LDK_MM = 9000            # D25 open-plan living+dining+kitchen: 9 m
DEPTH_MIN_COVERAGE = 0.60      # D25 pass: share of the judged area within the depth limit of an intake (Camilo 2026-11-24; adjustable)
SHAPE_DEFAULT_WIDTH_MM = 900    # shape test: minimum width of a room with no MINIMUM_SIZES entry (Camilo 2026-11-26)
# Living has its own width rule (Camilo 2026-11-26, replaces the 0.9 m loose setting): at least one rectangle is
# LIVING_MAIN_WIDTH_MM wide; any other part (a wing) is LIVING_WING_WIDTH_MM wide and joins the rest along that much.
LIVING_MAIN_WIDTH_MM = 3000
LIVING_WING_WIDTH_MM = 2400
USABLE_WIDTH_MM = 900           # D24 usable floor: narrower parts are not usable area (door / corridor floor; working value, no BADS source checked)

# ── access rule table (data, not hardcoded) ───────────────────────────────────
ACCESS_RULES = {
    "bathroom": {"category": {"bathroom"}, "providers": TRANSIT, "quantifier": "at_least_one"},
    "bedroom": {"category": BEDROOMS, "providers": TRANSIT, "quantifier": "each"},
}


# ── geometry helpers ──────────────────────────────────────────────────────────

def _poly_area(poly):
    """Shoelace area of a simple polygon [[x, y], ...] (sign-agnostic)."""
    n = len(poly)
    return abs(sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]
                   for i in range(n))) / 2.0


def _bbox_min_side(poly):
    """Shorter side of the axis-aligned bounding box — a cheap proxy for a room's
    minimum internal dimension (D24 min_edge). Rooms here are grid-derived, so
    axis-aligned bbox is faithful; a rotated-rect would be the refinement."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(max(xs) - min(xs), max(ys) - min(ys))


def _usable_parts(poly, width):
    """The parts of a room a width×width square can reach: a morphological opening
    (erode by width/2, dilate back) with mitred joins, exact for the axis-aligned
    rooms the grid realiser makes. Arms and necks narrower than `width` drop out,
    which the bbox proxy cannot see (an L with a 0.6 m arm has a 1.5 m bbox).
    Returns the opened pieces, largest first ([] = no square fits anywhere)."""
    g = SPoly(poly)
    if not g.is_valid:
        g = g.buffer(0)
    if width <= 0:
        return [g]
    r = width / 2.0
    opened = g.buffer(-r, join_style=2).buffer(r, join_style=2).intersection(g)
    tiny = 1e-9 * max(g.area, 1e-12)
    parts = [p for p in getattr(opened, "geoms", [opened])
             if p.geom_type == "Polygon" and p.area > tiny]
    return sorted(parts, key=lambda p: p.area, reverse=True)


def _max_square_side(poly, hi):
    """Largest square side that fits in the room, by bisection on the opening
    (only called when the room's min_edge does not fit, for a continuous margin)."""
    lo = 0.0
    for _ in range(20):
        mid = (lo + hi) / 2.0
        if _usable_parts(poly, mid):
            lo = mid
        else:
            hi = mid
    return lo


def _inward_normal(geom, a, b):
    """Unit normal of segment a→b pointing into `geom` (tested a hair off the
    midpoint), or None for a degenerate segment / no side inside."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-12:
        return None
    nx, ny = -dy / L, dx / L
    mx, my = (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
    h = 1e-4 * L
    if geom.contains(SPoint(mx + nx * h, my + ny * h)):
        return (nx, ny)
    if geom.contains(SPoint(mx - nx * h, my - ny * h)):
        return (-nx, -ny)
    return None


def _perp_dist(p, a, b):
    """Perpendicular distance from point p to the infinite line through a, b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L == 0:
        return 0.0
    return abs(dx * (a[1] - p[1]) - dy * (a[0] - p[0])) / L


def _passable(e, has_connection_field):
    """Is this edge open for movement — door or open, not a wall? `separation`/
    `wall_type` is authoritative when present (SetConnection writes it); otherwise
    fall back to `connection` (1=door, 2=open). has_connection_field is a PLAN-WIDE
    flag: when no edge anywhere in the plan carries `connection` (older fixtures),
    every edge is treated as passable rather than stranding every room — the
    ponytail the old single-field check also had."""
    t = e.get("separation") or e.get("wall_type")
    if t in ("door", "open"):
        return True
    if t == "wall":
        return False
    if has_connection_field:
        return e.get("connection") in (1, 2)
    return True


# ── context ───────────────────────────────────────────────────────────────────

def _build_ctx(plan, room_edges, requirements, target_boundary=None, spec=None):
    rooms = plan.get("rooms") or []
    label_by_id = {r.get("id"): _label(r) for r in rooms}
    poly_by_id = {r.get("id"): r.get("polygon") for r in rooms
                  if r.get("polygon") and len(r.get("polygon")) >= 3}

    edges = plan.get("edges") or []
    has_connection_field = any("connection" in e for e in edges)

    door_adj = {}
    for e in edges:
        u, v = e.get("u"), e.get("v")
        if u is None or v is None:
            continue
        if not _passable(e, has_connection_field):
            continue
        door_adj.setdefault(u, set()).add(v)
        door_adj.setdefault(v, set()).add(u)

    # entry room = room nearest the entrance midpoint (topo_signature's method)
    entry = None
    ent = plan.get("entrance")
    if ent and len(ent) >= 4:
        ent_pt = SPoint((ent[0] + ent[2]) / 2.0, (ent[1] + ent[3]) / 2.0)
        best_d = float("inf")
        for r in rooms:
            poly = r.get("polygon")
            if not poly or len(poly) < 3:
                continue
            try:
                d = ent_pt.distance(SPoly(poly))
            except Exception:
                continue
            if d < best_d:
                entry, best_d = r.get("id"), d

    # boundary-units -> mm, for the geometric sensors. Follows boundary_capacity's
    # convention: coords are in normalised units, ×SCALE = mm (schema.SCALE).
    mm = (spec or {}).get("mm_per_unit")
    if not mm or mm <= 0:
        mm = SCALE

    ctx = {
        "plan": plan,
        "rooms": rooms,
        "label_by_id": label_by_id,
        "poly_by_id": poly_by_id,
        "door_adj": door_adj,
        "has_connection_field": has_connection_field,
        "entry": entry,
        "room_edges": room_edges or {},
        "requirements": requirements,
        "target_boundary": target_boundary,
        "spec": spec,
        "mm": mm,
        # optional plan key `internal_windows` (windows on internal walls, written by the
        # action-experiment edit tools): room pairs whose shared wall carries a window
        "internal_window_pairs": {frozenset(str(x) for x in w["pair"])
                                  for w in (plan.get("internal_windows") or [])
                                  if len(w.get("pair") or []) == 2},
    }
    ctx["components"] = _open_plan_components(ctx)
    return ctx


def _nm(ctx, rid):
    """One display convention for a room in every sensor detail: `r_2 (kitchen)`.
    failing_rooms stays a list of bare ids (data for moves / the overlay)."""
    return f"{rid} ({ctx['label_by_id'].get(rid, '?')})"


def _nms(ctx, rids):
    return ", ".join(_nm(ctx, r) for r in sorted(rids, key=str)) or "none"


def _ids_by_label(ctx, labels):
    return [rid for rid, lab in ctx["label_by_id"].items() if lab in labels]


def _external_edges(ctx, rid):
    return [e for e in ctx["room_edges"].get(str(rid), []) if e.get("edge_type") == "external"]


def _is_open_edge(ctx, e, u, v):
    """Is this a wall-less (open-plan) edge? Only when it says so: `separation`/
    `wall_type` "open", `open: True` or connection 2. A door is a wall with a hole
    in it, not open plan — even between living, dining and kitchen. (An earlier
    COMMON↔COMMON inference merged door-linked common rooms, which let a windowless
    kitchen borrow the living room's daylight and measured depth across the doors;
    dropped 2026-10-30 now that SetConnection writes explicit open edges.) See
    bads-sensor-model.md §3."""
    t = e.get("separation") or e.get("wall_type")
    if t in ("wall", "door", "open"):
        return t == "open"
    return e.get("open") is True or e.get("connection") == 2


def _open_plan_components(ctx):
    """Connected components of rooms joined by `open` (wall-less) edges. The unit
    the daylight (D26) and depth (D25) sensors judge: an open-plan living+kitchen
    is one habitable room sharing one window. Returns a list of sets of room ids."""
    rooms = list(ctx["label_by_id"].keys())
    parent = {r: r for r in rooms}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if u in parent and v in parent and _is_open_edge(ctx, e, u, v):
            union(u, v)

    comps = {}
    for r in rooms:
        comps.setdefault(find(r), set()).add(r)
    return list(comps.values())


# ── topology sensors (hard) ─────────────────────────────────────────────────────

def check_reachability(ctx):
    entry = ctx["entry"]
    all_ids = list(ctx["label_by_id"].keys())
    if entry is None or not all_ids:
        return {"ok": False, "failing_rooms": all_ids, "margin": -len(all_ids),
                "detail": "no entry room found"}
    seen = {entry}
    queue = [entry]
    while queue:
        cur = queue.pop()
        for nb in ctx["door_adj"].get(cur, ()):
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    unreachable = [rid for rid in all_ids if rid not in seen]

    # Second test: private rooms are leaves (entered, not expanded), except the
    # entry room itself. Every shared room (TRANSIT: living, dining, kitchen,
    # circulation) must still be reached. Balconies and other rooms are not held
    # to it: a balcony off a bedroom is normal (626 of 2000 RPlan plans, 2026-11-09).
    lab = ctx["label_by_id"]
    parent = {entry: None}
    queue2 = [entry]
    while queue2:
        cur = queue2.pop(0)
        if cur != entry and lab.get(cur) in PRIVATE:
            continue
        for nb in sorted(ctx["door_adj"].get(cur, ()), key=str):
            if nb not in parent:
                parent[nb] = cur
                queue2.append(nb)
    via_private = [rid for rid in all_ids
                   if rid in seen and rid not in parent and lab.get(rid) in TRANSIT]

    # Name the private room on the shortest route (BFS over the full graph,
    # first private room met after the entry).
    full_parent = {entry: None}
    q3 = [entry]
    while q3:
        cur = q3.pop(0)
        for nb in sorted(ctx["door_adj"].get(cur, ()), key=str):
            if nb not in full_parent:
                full_parent[nb] = cur
                q3.append(nb)

    def _private_on_route(rid):
        node, found = rid, None
        while node is not None:
            node = full_parent.get(node)
            if node is not None and node != entry and lab.get(node) in PRIVATE:
                found = node
        return found

    failing = list(unreachable) + [r for r in via_private if r not in unreachable]
    ok = not failing
    parts = []
    if unreachable:
        parts.append(f"unreachable from entry {_nm(ctx, entry)}: {_nms(ctx, unreachable)}")
    if via_private:
        items = []
        for rid in sorted(via_private, key=str):
            pv = _private_on_route(rid)
            items.append(f"{_nm(ctx, rid)} via {_nm(ctx, pv)}" if pv is not None else _nm(ctx, rid))
        parts.append("reachable only through a private room: " + ", ".join(items))
    detail = "all rooms reachable from entry" if ok else "; ".join(parts)
    return {"ok": ok, "failing_rooms": failing, "margin": -float(len(failing)),
            "detail": detail}


def _evaluate_access_rule(ctx, rule):
    subjects = _ids_by_label(ctx, rule["category"])
    providers = rule["providers"]
    has_provider = {
        rid: any(ctx["label_by_id"].get(nb) in providers for nb in ctx["door_adj"].get(rid, ()))
        for rid in subjects
    }
    if rule["quantifier"] == "each":
        failing = [rid for rid in subjects if not has_provider.get(rid)]
    elif rule["quantifier"] == "at_least_one":
        failing = subjects if subjects and not any(has_provider.values()) else []
    else:
        raise ValueError(f"unknown quantifier {rule['quantifier']!r}")
    return failing, not failing


DOOR_MIN_MM = DOOR_MIN_WALL_MM   # a shared wall shorter than derive_doors' minimum cannot take a door (1000 mm since 2026-11-25; was 900)


def _door_candidates(ctx, rid, providers):
    """Provider rooms that share a WALL with `rid` wide enough for a door — where
    SetConnection(rid, nb, door) could restore access. Reads the realised (wall)
    edges — excluding any edge already door or open, not just connection==1, so an
    `open` edge (separation/connection==2) is not re-offered as a door candidate —
    then checks the shared wall length on the polygons."""
    out = []
    pa = ctx["poly_by_id"].get(rid)
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if rid not in (u, v) or _passable(e, ctx["has_connection_field"]):
            continue
        nb = v if u == rid else u
        if ctx["label_by_id"].get(nb) not in providers:
            continue
        pb = ctx["poly_by_id"].get(nb)
        if pa and pb:
            shared_mm = SPoly(pa).intersection(SPoly(pb)).length * ctx["mm"]
            if shared_mm < DOOR_MIN_MM:
                continue
        out.append(nb)
    return sorted(set(out), key=str)


def check_access_typed(ctx):
    """Typed access: each subject room needs a DOOR to a provider (transit) room.
    Strict — it reads doors, not adjacency. For each failing room it also names
    the wall-adjacent providers a door could go through (door_candidates), the
    exact-effect repair for the SetConnection move."""
    all_failing, all_detail, candidates = [], [], []
    ok = True
    for name, rule in ACCESS_RULES.items():
        failing, rule_ok = _evaluate_access_rule(ctx, rule)
        if not rule_ok:
            ok = False
            all_failing.extend(failing)
            parts = []
            for rid in failing:
                cands = _door_candidates(ctx, rid, rule["providers"])
                candidates.extend([[rid, nb] for nb in cands])
                parts.append(f"{_nm(ctx, rid)} — no door to a transit room"
                             + (f"; door possible via {_nms(ctx, cands)}" if cands
                                else "; no wall-adjacent transit room"))
            all_detail.append(f"{name}: " + "; ".join(parts))
    detail = "all access rules satisfied" if ok else "; ".join(all_detail)
    return {"ok": ok, "failing_rooms": all_failing, "margin": -float(len(all_failing)),
            "detail": detail, "door_candidates": candidates}


def check_entrance_valid(ctx):
    entry = ctx["entry"]
    if entry is None:
        return {"ok": False, "failing_rooms": [], "margin": -1.0,
                "detail": "no entry room found"}
    entry_label = ctx["label_by_id"].get(entry)
    ok = entry_label in TRANSIT
    detail = f"entry room {_nm(ctx, entry)} is a transit room" if ok else \
        f"entrance opens into {_nm(ctx, entry)}, not a transit room"
    return {"ok": ok, "failing_rooms": [] if ok else [entry],
            "margin": 0.0 if ok else -1.0, "detail": detail}


# ── light intakes (shared by daylight D26 and room depth D25) ───────────────────

_LIVING_LABELS = {"living", "living_room", "dining"}


def _conn_passes(e):
    """Door or open connection on an edge (separation / wall_type authoritative,
    else connection 1 or 2, else open: True). A wall (0) does not pass light."""
    t = e.get("separation") or e.get("wall_type")
    if t in ("wall", "door", "open"):
        return t in ("door", "open")
    return e.get("connection") in (1, 2) or e.get("open") is True


def _window_pairs(ctx):
    """Room pairs (frozenset of str ids) that a light-passing opening joins: a door
    or open edge, or an internal window (plan key `internal_windows`, entries with a
    `pair`, as written by the action-experiment edit tools)."""
    if "_light_pairs" in ctx:
        return ctx["_light_pairs"]
    pairs = set()
    for e in ctx["plan"].get("edges") or []:
        if e.get("u") is not None and e.get("v") is not None and _conn_passes(e):
            pairs.add(frozenset((str(e["u"]), str(e["v"]))))
    ctx["_light_pairs"] = pairs
    return pairs


def _internal_window_pairs(ctx):
    return ctx.get("internal_window_pairs") or set()


def _own_segments(ctx):
    """Own window segments per room, metres: {rid: [((x1, y1), (x2, y2)), ...]}.
    Rule 1a: contact runs of the room polygon on target-boundary edges that
    room_edges lists as external for the room, each run >= WINDOW_MIN_WIDTH_M.
    Needs ctx['target_boundary']."""
    if "_own_segs" in ctx:
        return ctx["_own_segs"]
    k = ctx["mm"] / 1000.0
    tb = [tuple(p) for p in ctx["target_boundary"]]
    eps = boundary_eps(tb)
    n = len(tb)
    out = {}
    for rid, poly in ctx["poly_by_id"].items():
        ext = {e["target_edge_index"] % n for e in _external_edges(ctx, rid)
               if e.get("target_edge_index") is not None
               and e.get("width_m", 0) >= WINDOW_MIN_WIDTH_M}
        segs = []
        if ext:
            for i, ivs in contact_runs(poly, tb, eps).items():
                if i % n not in ext:
                    continue
                (px, py), (qx, qy) = tb[i], tb[(i + 1) % n]
                L = math.hypot(qx - px, qy - py)
                if L == 0:
                    continue
                ux, uy = (qx - px) / L, (qy - py) / L
                for lo, hi in ivs:
                    if (hi - lo) * k >= WINDOW_MIN_WIDTH_M - 1e-9:
                        segs.append((((px + lo * ux) * k, (py + lo * uy) * k),
                                     ((px + hi * ux) * k, (py + hi * uy) * k)))
        out[rid] = segs
    ctx["_own_segs"] = out
    return out


def _balcony_intakes(ctx):
    """Rule 1b: {R: [segment ((x1, y1), (x2, y2)) metres]} — the wall a habitable
    room R shares (> 0.05 m) with a balcony B, when B has an external contact
    >= WINDOW_MIN_WIDTH_M on an external-type edge AND R-B is joined by a door or
    open edge OR an internal window is on that pair. Needs no target_boundary."""
    if "_balcony_ink" in ctx:
        return ctx["_balcony_ink"]
    k = ctx["mm"] / 1000.0
    lab = ctx["label_by_id"]
    pairs = _window_pairs(ctx) | _internal_window_pairs(ctx)
    polys = {}
    for r, p in ctx["poly_by_id"].items():
        try:
            polys[r] = SPoly([(x * k, y * k) for x, y in p]).buffer(0)
        except Exception:
            continue
    bal = [b for b in polys if lab.get(b) == "balcony"
           and any(e.get("width_m", 0) >= WINDOW_MIN_WIDTH_M for e in _external_edges(ctx, b))]
    out = {}
    for R, rp in polys.items():
        if lab.get(R) not in HABITABLE:
            continue
        for B in bal:
            if frozenset((str(R), str(B))) not in pairs:
                continue
            sh = rp.boundary.intersection(polys[B].boundary)
            for g in getattr(sh, "geoms", [sh]):
                if g.geom_type == "LineString" and g.length > 0.05:
                    c = list(g.coords)
                    out.setdefault(R, []).append((c[0], c[-1]))
    ctx["_balcony_ink"] = out
    return out


# ── daylight (hard, D26) — per open-plan component ──────────────────────────────

def check_daylight(ctx):
    """D26: every habitable room has a light intake. Judged per open-plan component:
    a room passes when it, or a room in its open-plan component, has an intake.
    Intakes (decided 2026-11-16): (a) an external contact >= WINDOW_MIN_WIDTH_M
    (0.8 m) on an external-type edge; (b) the shared wall with a balcony that has
    such an external contact, when the room-balcony connection is a door or open
    edge, or the plan has an internal window on that pair (plan key
    `internal_windows`). Borrowed light through a *door* between other rooms does
    not count: such rooms are separate components. margin = the worst component's
    widest intake (external contact or balcony wall) minus the min width (m).
    2,000 RPlan source plans (curation c1, 2026-11-16): failing plans 130 with
    external contacts only, 74 with the balcony intake."""
    ink = _balcony_intakes(ctx)
    failing, details, worst = [], [], None
    for comp in ctx["components"]:
        habitable = [r for r in comp if ctx["label_by_id"].get(r) in HABITABLE]
        if not habitable:
            continue
        bw = max((ed.get("width_m", 0.0) for r in comp for ed in _external_edges(ctx, r)),
                 default=0.0)
        iw = max((math.hypot(s[0][0] - s[1][0], s[0][1] - s[1][1])
                  for r in comp for s in ink.get(r, [])), default=0.0)
        lit = bw >= WINDOW_MIN_WIDTH_M or iw > 0
        m = (max(bw, iw) if lit else bw) - WINDOW_MIN_WIDTH_M
        worst = m if worst is None else min(worst, m)
        if not lit:
            failing.extend(habitable)
            details.append(f"{_nms(ctx, comp)} — no external window ≥ {WINDOW_MIN_WIDTH_M} m "
                           f"and no balcony intake")
    ok = not failing
    detail = "every habitable room (or its open-plan component) has a light intake" \
        if ok else "; ".join(details)
    return {"ok": ok, "failing_rooms": failing,
            "margin": 0.0 if worst is None else worst, "detail": detail}


# ── room depth (hard, D25) — per room, or per open-plan component ───────────────

def _depth_units(ctx):
    """Judged units for D25: dict(rooms, judged, windows [segments], intakes_only).
    A habitable room with its own intake (external contact or balcony wall) is
    judged alone. Habitable rooms of an open-plan component with no own intake are
    judged on the merged component polygon with all the component's intakes. A
    component with no intake gives no unit (daylight owns it)."""
    segs = _own_segments(ctx)
    ink = _balcony_intakes(ctx)
    lab = ctx["label_by_id"]
    units = []
    for comp in ctx["components"]:
        hab = [r for r in comp if lab.get(r) in HABITABLE]
        if not hab:
            continue
        done = set()
        for r in hab:
            w = list(segs.get(r, [])) + list(ink.get(r, []))
            if w:
                units.append({"rooms": {r}, "judged": [r], "windows": w})
                done.add(r)
        waiting = [r for r in hab if r not in done]
        if waiting:
            w = [s for r in comp for s in list(segs.get(r, [])) + list(ink.get(r, []))]
            if w:
                units.append({"rooms": set(comp), "judged": waiting, "windows": w})
    return units


def _unit_depth(ctx, u):
    """(limit m, uncovered area m2, max distance m, total area m2) for a judged unit. Every point of
    the unit polygon must lie within the limit of its nearest intake segment
    (distance to the segment). max distance: vertices plus a 0.1 m grid."""
    k = ctx["mm"] / 1000.0
    labs = {ctx["label_by_id"].get(r) for r in u["rooms"]}
    ldk = "kitchen" in labs and bool(labs & _LIVING_LABELS) and len(u["rooms"]) > 1
    limit = (DEPTH_OPENPLAN_LDK_MM if ldk else DEPTH_SINGLE_MM) / 1000.0
    poly = unary_union([SPoly([(x * k, y * k) for x, y in ctx["poly_by_id"][r]]).buffer(0)
                        for r in u["rooms"] if r in ctx["poly_by_id"]])
    tg = [LineString(s) for s in u["windows"]]
    cover = unary_union([g.buffer(limit, 64) for g in tg])
    unc = poly.difference(cover).area
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(minx + 0.05, maxx, 0.1)
    ys = np.arange(miny + 0.05, maxy, 0.1)
    X, Y = np.meshgrid(xs, ys)
    X, Y = X.ravel(), Y.ravel()
    inside = shapely.contains_xy(poly, X, Y)
    pts = [np.column_stack([X[inside], Y[inside]])]
    for g in getattr(poly, "geoms", [poly]):
        pts.append(np.array(list(g.exterior.coords)))
    P = np.vstack(pts)
    sp = shapely.points(P)
    d = np.min([shapely.distance(g, sp) for g in tg], axis=0) if len(P) else np.array([0.0])
    return limit, unc, float(d.max()), poly.area


def check_room_depth(ctx):
    """D25: habitable room depth <= 2.5 x ceiling height (6.75 m at 2.7 m); 9 m
    only for an open-plan component that holds a kitchen and a living or dining
    room. Coverage = the share of the judged polygon within the limit of its NEAREST
    light intake, measured to the intake segment (not its midpoint). Pass (decided
    2026-11-24): coverage >= DEPTH_MIN_COVERAGE (0.60), so a marginal unlit corner does not
    fail the room; was (2026-11-16): uncovered area <= 0.01 m2. A single-aspect room lit
    on its short side passes up to limit / 0.60 deep (11.25 m at 6.75 m). Intakes: external
    contacts >= 0.8 m on external-type edges, and the shared wall with a lit
    balcony (see check_daylight; internal windows count). A habitable room with its
    own intake is judged alone; one without is judged with its open-plan component
    (merged polygon, the component's intakes). Rooms with no intake are skipped
    (daylight owns them); non-habitable rooms are not judged. Replaces the
    wall-by-wall rule, which failed L-shaped and multi-aspect rooms and measured
    from hallway arm walls. margin = (coverage - DEPTH_MIN_COVERAGE) x limit (mm), worst
    unit; the detail gives the uncovered area, the coverage and the farthest point.
    2,000 RPlan source plans (curation c1, 2026-11-16): failing plans 1001 with the
    wall-by-wall rule, 32 with this rule."""
    boundary = ctx["target_boundary"]
    if not boundary or len(boundary) < 3:
        return {"ok": True, "failing_rooms": [], "margin": 0.0,
                "detail": "no target_boundary supplied — skipped", "skipped": True}
    failing, details, worst = [], [], None
    for u in _depth_units(ctx):
        limit, unc, maxd, total = _unit_depth(ctx, u)
        cov = 1.0 - unc / total if total > 0 else 1.0
        m = (cov - DEPTH_MIN_COVERAGE) * limit * 1000.0
        worst = m if worst is None else min(worst, m)
        if cov < DEPTH_MIN_COVERAGE:
            failing.extend(u["judged"])
            details.append(f"{_nms(ctx, u['judged'])} — {unc:.2f} m² lies beyond "
                           f"{round(limit * 1000)}mm of its nearest intake: {cov:.0%} lit, "
                           f"needs {DEPTH_MIN_COVERAGE:.0%} (farthest point {round(maxd * 1000)}mm)")
    ok = not failing
    detail = "all habitable rooms within the depth limit" if ok else "; ".join(details)
    return {"ok": ok, "failing_rooms": failing,
            "margin": 0.0 if worst is None else worst, "detail": detail}


# ── boundary frontage capacity (hard) ───────────────────────────────────────────

def check_boundary_capacity(ctx):
    """Per-TARGET-edge min-frontage capacity: each daylight room's minimum edge
    (schema.MINIMUM_SIZES) is demanded of its primary external edge. Fails if any
    target edge's summed demand exceeds its own length. margin = the tightest
    (length − demand) across demanded edges, in mm."""
    boundary = ctx["target_boundary"]
    if not boundary or len(boundary) < 3:
        return {"ok": True, "failing_rooms": [], "margin": 0.0,
                "detail": "no target_boundary supplied — skipped", "skipped": True}
    demand, demand_rooms, no_min_edge = {}, {}, []
    for rid in _ids_by_label(ctx, DAYLIGHT_NEEDING):
        ext = _external_edges(ctx, rid)
        if not ext:
            continue
        primary = max(ext, key=lambda e: e.get("arc_frac", 0))
        tidx = primary.get("target_edge_index")
        if tidx is None:
            continue
        sizes = MINIMUM_SIZES.get(ctx["label_by_id"].get(rid))
        if sizes is None:
            no_min_edge.append(rid)
            continue
        demand[tidx] = demand.get(tidx, 0) + sizes["min_edge"]
        demand_rooms.setdefault(tidx, []).append(rid)

    if not demand:
        detail = "no external daylight demand against the target boundary"
        if no_min_edge:
            detail += f" (skipped, no MINIMUM_SIZES entry: {_nms(ctx, no_min_edge)})"
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "detail": detail}

    n = len(boundary)
    over_detail, rooms, worst = [], [], None
    for tidx, mm_demand in demand.items():
        a, b = boundary[tidx], boundary[(tidx + 1) % n]
        length_mm = math.hypot(b[0] - a[0], b[1] - a[1]) * SCALE
        slack = length_mm - mm_demand
        worst = slack if worst is None else min(worst, slack)
        if mm_demand > length_mm:
            over_detail.append(f"edge {tidx}: demand {mm_demand}mm > length "
                               f"{round(length_mm)}mm ({_nms(ctx, demand_rooms[tidx])})")
            rooms.extend(demand_rooms[tidx])
    ok = not over_detail
    detail = "all target edges have sufficient frontage capacity" if ok else \
        "over-subscribed: " + "; ".join(over_detail)
    if no_min_edge:
        detail += f" (skipped, no MINIMUM_SIZES entry: {_nms(ctx, no_min_edge)})"
    return {"ok": ok, "failing_rooms": rooms,
            "margin": 0.0 if worst is None else worst, "detail": detail}


# ── min room size (hard, D24) — geometric ───────────────────────────────────────

def _group_base(rid):
    return rid.split("/", 1)[0] if isinstance(rid, str) and "/" in rid else rid


def _open_kitchen_links(ctx, groups):
    """Open kitchens (2026-11-19). Over the plan's open edges (the daylight test,
    `_is_open_edge`) between a kitchen group and a living or dining group, sums the
    shared wall per (kitchen base, other base) and keeps the pairs with >= 1.2 m.
    Group label = the label of the group's primary (or sole) room.
    -> {kitchen_base: [{"other": base, "label": "living"|"dining", "wall_mm": float,
                        "segments": [(shapely LineString, other base)]}]}"""
    mm = ctx["mm"]
    tol = 0.1 / mm              # 0.1 mm touching tolerance for the shared-wall length
    glabel = {}
    for rid in ctx["poly_by_id"]:
        if isinstance(rid, str) and "/" in rid and not rid.endswith("/primary"):
            continue
        glabel[_group_base(rid)] = ctx["label_by_id"].get(rid)
    polys = {}

    def gpoly(b):
        if b not in polys:
            mem = groups.get(b) or [b]
            polys[b] = unary_union([SPoly(ctx["poly_by_id"][m]).buffer(0) for m in mem])
        return polys[b]

    acc = {}
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if u not in ctx["poly_by_id"] or v not in ctx["poly_by_id"]:
            continue
        if not _is_open_edge(ctx, e, u, v):
            continue
        bu, bv = _group_base(u), _group_base(v)
        if bu == bv:
            continue
        for k, o in ((bu, bv), (bv, bu)):
            if glabel.get(k) == "kitchen" and glabel.get(o) in ("living", "dining"):
                ku, ov = (u, v) if k == bu else (v, u)
                A = SPoly(ctx["poly_by_id"][ku]).buffer(0)
                B = SPoly(ctx["poly_by_id"][ov]).buffer(0)
                inter = A.boundary.intersection(B.buffer(tol))
                segs = [g for g in getattr(inter, "geoms", [inter])
                        if g.geom_type == "LineString" and not g.is_empty]
                rec = acc.setdefault((k, o), {"other": o, "label": glabel[o],
                                              "wall_mm": 0.0, "segments": []})
                rec["wall_mm"] += sum(g.length for g in segs) * mm
                rec["segments"].extend(segs)
    out = {}
    for (k, _o), rec in sorted(acc.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if rec["wall_mm"] >= OPEN_EDGE_MIN_WALL_COMMON_MM - 1.0:
            out.setdefault(k, []).append(rec)
    return out


def _open_kitchen_width_mm(ctx, kitchen_poly, links):
    """Core square for an open kitchen: 1200 mm when the open wall lies on a long
    side of the kitchen's bbox, covers >= 60% of that side and is >= 1.8 m; else 2400
    (the closed-kitchen width). A square bbox counts both axes as long."""
    mm = ctx["mm"]
    xs = [p[0] for p in kitchen_poly]
    ys = [p[1] for p in kitchen_poly]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    tol = 5.0 / mm
    sides = {"y0": 0.0, "y1": 0.0, "x0": 0.0, "x1": 0.0}
    for rec in links:
        for seg in rec["segments"]:
            ax, ay, bx, by = seg.bounds
            if by - ay <= tol:
                for key, val in (("y0", y0), ("y1", y1)):
                    if abs(ay - val) <= tol:
                        sides[key] += seg.length
            elif bx - ax <= tol:
                for key, val in (("x0", x0), ("x1", x1)):
                    if abs(ax - val) <= tol:
                        sides[key] += seg.length
    if abs(bw - bh) <= tol:
        long_sides, long_len = ("y0", "y1", "x0", "x1"), bw
    elif bw > bh:
        long_sides, long_len = ("y0", "y1"), bw
    else:
        long_sides, long_len = ("x0", "x1"), bh
    for s in long_sides:
        tot = sides[s]
        if (tot * mm >= OPEN_KITCHEN_LONG_SIDE_WALL_MM - 1.0
                and tot >= OPEN_KITCHEN_LONG_SIDE_COVER * long_len - 1e-9):
            return OPEN_KITCHEN_WIDTH_MM
    return MINIMUM_SIZES["kitchen"]["min_edge"]


def _shape_faults(poly, width_mm, mm, living=False):
    """Shape test of one room (2026-11-26, Camilo's rule): cut the room into rectangles
    (rect_decompose) and report (a) rectangles narrower than `width_mm` and (b) necks, two
    rectangles that join along less than `width_mm`. 1 mm of slack. Non-rectilinear or
    invalid polygons are not judged here (the core test covers them).
    -> list of strings (empty = pass), and the smallest width found in mm (None = none)."""
    from packages.floorplan_core.rect_decompose import decompose
    dec = decompose(poly)
    if dec["status"] not in ("ok", "rectangle"):
        return [], None
    parts = [SPoly(pt["polygon"]) for pt in dec["parts"]]
    n = len(parts)
    shared = {(i, j): parts[i].boundary.intersection(parts[j].boundary).length * mm
              for i in range(n) for j in range(i + 1, n)}
    sh = lambda i, j: shared[(min(i, j), max(i, j))]            # noqa: E731

    def _flange(i):
        """A part whose only neighbour backs it along (nearly) its whole long side is a step in a wall,
        not an arm: the room is wider than the part at that place. A part between two others is a link."""
        nb = [sh(i, j) for j in range(n) if j != i and sh(i, j) > 1.0]
        return len(nb) == 1 and nb[0] >= 0.9 * dec["parts"][i]["long"] * mm

    out, low = [], None
    if living:
        # the main part (LIVING_MAIN_WIDTH_MM) is the core test above (a 3.0 m square fits in the living room, or in
        # it joined to its open kitchen); every other part (a wing) and every join is LIVING_WING_WIDTH_MM at least
        width_mm = LIVING_WING_WIDTH_MM
    for i, pt in enumerate(dec["parts"]):
        w = pt["short"] * mm
        if w < width_mm - 1.0 and not _flange(i):
            out.append(f"part {w / 1000:.2f} m wide")
            low = w if low is None else min(low, w)
    for i in range(n):
        for j in range(i + 1, n):
            L = shared[(i, j)]
            if 1.0 < L < width_mm - 1.0 and not (_flange(i) or _flange(j)):
                out.append(f"neck {L / 1000:.2f} m")
                low = L if low is None else min(low, L)
    return out, low


def check_min_room_size(ctx):
    """D24: each room meets its minimum internal dimension and area (MINIMUM_SIZES).
    Two tests, two thresholds, neither on the bbox:
      core — a min_edge square fits somewhere in the room (BADS sets a minimum
             rectangle; its area is that rectangle's area);
      area — the room's USABLE area meets min_area. Usable = reachable by a
             USABLE_WIDTH_MM square (furniture / circulation), one threshold for
             every room — a 1.2 m arm off a bedroom is usable, a 0.6 m one is not.
             The usable piece that holds the core counts (the largest when no core
             fits). Parts narrower than USABLE_WIDTH_MM are reported as below min
             width; a usable footprint that splits into pieces (a neck narrower
             than USABLE_WIDTH_MM) is reported as pinched.
    Open kitchens (2026-11-19): a kitchen joined to a living or dining group by an
    open edge (the daylight test) with shared wall >= 1.2 m is judged by the open
    rules: area >= 3.5 m2 and a core square of 1.2 m (open wall on a long side,
    >= 60% of it and >= 1.8 m) or 2.4 m. When the partner is the living room, the
    living group + kitchen are also judged as one component (usable area >= living
    min + 5 m2, living min_edge square fits in the union); the living room gets no
    separate check, the result is reported on the living primary with the kitchen
    in failing_rooms. Open wall < 1.2 m: the kitchen is judged as closed.
    margin = the worst room's shortfall, min(edge − min_edge, area − min_area), in
    mm / mm²."""
    if not ctx["poly_by_id"]:
        return {"ok": True, "failing_rooms": [], "margin": 0.0,
                "detail": "no room polygons — skipped", "skipped": True}
    mm = ctx["mm"]
    failing, details, skipped, worst = [], [], [], None
    short = {}      # label -> [m2 short]: how far each failing room is from its minimum
    pinched, slivers = [], []

    def _short(label, req, edge_mm, usable_mm2):
        """Larger of the usable-area deficit and the part of the min-edge square that does not fit."""
        sq = req["min_edge"] ** 2 - min(edge_mm, req["min_edge"]) ** 2
        short.setdefault(label, []).append(round(max(req["area"] - usable_mm2, sq, 0.0) / 1e6, 3))
    # 1 mm of slack on each square: the solver places spans at exactly min_edge,
    # and float error must not read as a violation
    use_units = (USABLE_WIDTH_MM - 1.0) / mm
    # Node-expanded plans (2026-11-03): ids "r_2/primary", "r_2/circ0a" share
    # source room "r_2". The room minimum applies to the open-plan space: both
    # the core (min_edge square) and the area test run on the union of the
    # group, reported on the primary; hallway arms get the hallway width test
    # only; other members skip.
    groups = {}
    for rid in ctx["poly_by_id"]:
        if isinstance(rid, str) and "/" in rid:
            groups.setdefault(rid.split("/", 1)[0], []).append(rid)

    def _group_poly(base):
        mem = groups.get(base) or [base]
        g = unary_union([SPoly(ctx["poly_by_id"][m]) for m in mem]).buffer(0)
        if g.geom_type != "Polygon":
            g = max(g.geoms, key=lambda x: x.area)
        return [list(c) for c in g.exterior.coords[:-1]]

    def _measure(area_poly, req):
        area_mm2 = _poly_area(area_poly) * mm * mm
        core = _usable_parts(area_poly, max(req["min_edge"] - 1.0, 0.0) / mm)
        if core:
            edge_mm = max(_bbox_min_side(list(core[0].exterior.coords)) * mm,
                          req["min_edge"])
        else:
            edge_mm = _max_square_side(area_poly, _bbox_min_side(area_poly)) * mm
        use = _usable_parts(area_poly, use_units)
        home = next((p for p in use if core and p.intersects(core[0])),
                    use[0] if use else None)
        usable_mm2 = home.area * mm * mm if home is not None else 0.0
        dropped_mm2 = area_mm2 - sum(p.area for p in use) * mm * mm
        return area_mm2, edge_mm, usable_mm2, dropped_mm2, use

    # open kitchens and the living components they form
    links = _open_kitchen_links(ctx, groups)
    primary_of = {}
    for rid in ctx["poly_by_id"]:
        if isinstance(rid, str) and "/" in rid and not rid.endswith("/primary"):
            continue
        primary_of[_group_base(rid)] = rid
    open_kitchen = {}          # kitchen primary id -> links
    components = []            # (living primary id, kitchen primary id, kitchen base, other base)
    for kb, recs in links.items():
        if kb in primary_of:
            open_kitchen[primary_of[kb]] = recs
        for rec in recs:
            if rec["label"] == "living" and kb in primary_of and rec["other"] in primary_of:
                components.append((primary_of[rec["other"]], primary_of[kb], kb, rec["other"]))
    joined_living = {c[0] for c in components}
    kitchen_rules = {}

    for rid, poly in ctx["poly_by_id"].items():
        req = MINIMUM_SIZES.get(ctx["label_by_id"].get(rid))
        area_poly = poly
        if isinstance(rid, str) and "/" in rid:
            members = groups[rid.split("/", 1)[0]]
            if rid.endswith("/primary"):
                g = unary_union([SPoly(ctx["poly_by_id"][m]) for m in members]).buffer(0)
                if g.geom_type != "Polygon":
                    g = max(g.geoms, key=lambda x: x.area)
                area_poly = [list(c) for c in g.exterior.coords[:-1]]
            elif req and ctx["label_by_id"].get(rid) in ("hallway", "corridor"):
                req = {"min_edge": req["min_edge"], "area": 0.0}
            else:
                req = None
        if not req:
            skipped.append(rid)
            continue
        if rid in joined_living:
            continue                       # judged inside its component below
        if ctx["label_by_id"].get(rid) == "kitchen":
            if rid in open_kitchen:
                w = _open_kitchen_width_mm(ctx, area_poly, open_kitchen[rid])
                req = {"area": OPEN_KITCHEN_AREA_MM2, "min_edge": w}
                kitchen_rules[rid] = {"rule": "open", "min_edge_mm": w,
                                      "open_wall_mm": round(sum(r["wall_mm"] for r in open_kitchen[rid]))}
            else:
                kitchen_rules[rid] = {"rule": "closed"}
        area_mm2, edge_mm, usable_mm2, dropped_mm2, use = _measure(area_poly, req)
        if len(use) > 1:
            pinched.append(rid)
        if dropped_mm2 > 1e4:
            slivers.append(f"{_nm(ctx, rid)} {dropped_mm2 / 1e6:.2f}m²")
        m_edge = edge_mm - req["min_edge"]
        m_area = usable_mm2 - req["area"]
        # normalise the two margins to mm so one scalar is comparable: area margin
        # expressed as the edge it would add at the room's min width.
        m = min(m_edge, m_area / max(req["min_edge"], 1))
        worst = m if worst is None else min(worst, m)
        # 0.01 m² area tolerance (float error)
        if m_edge < -1.0 or m_area < -1e4:
            failing.append(rid)
            _short(ctx["label_by_id"].get(rid), req, edge_mm, usable_mm2)
            details.append(f"{_nm(ctx, rid)}: edge {round(edge_mm)}mm"
                           f"/{req['min_edge']}, usable area {usable_mm2 / 1e6:.2f}m²"
                           f"/{req['area'] / 1e6:.2f} (of {area_mm2 / 1e6:.2f})")

    # shape: rectangles of the room are at least the minimum width, and join along at least that
    # width (Camilo 2026-11-26). Judged on the room's own polygon (primary or plain room); hall
    # arms (hall_width) and other sub-nodes keep their own checks.
    shaped = []
    for rid, poly in ctx["poly_by_id"].items():
        if isinstance(rid, str) and "/" in rid and not rid.endswith("/primary"):
            continue
        lab = ctx["label_by_id"].get(rid)
        if lab in ("hallway", "corridor"):
            continue
        w = (kitchen_rules.get(rid) or {}).get("min_edge_mm") or \
            (MINIMUM_SIZES.get(lab) or {}).get("min_edge") or SHAPE_DEFAULT_WIDTH_MM
        faults, low = _shape_faults(poly, w, mm, living=(lab == "living"))
        if lab == "living":
            w = LIVING_WING_WIDTH_MM
        if faults:
            shaped.append(rid)
            if rid not in failing:
                failing.append(rid)
            worst = (low - w) if worst is None else min(worst, low - w)
            details.append(f"{_nm(ctx, rid)}: shape, {', '.join(sorted(set(faults)))} (minimum {w / 1000:.2f} m)")

    # living group + open kitchen, one component (reported on the living primary)
    lreq = MINIMUM_SIZES["living"]
    for lrid, krid, kb, ob in components:
        union = unary_union([SPoly(_group_poly(ob)).buffer(0), SPoly(_group_poly(kb)).buffer(0)]).buffer(0)
        if union.geom_type != "Polygon":
            union = max(union.geoms, key=lambda x: x.area)
        upoly = [list(c) for c in union.exterior.coords[:-1]]
        need = lreq["area"] + OPEN_COMPONENT_ALLOWANCE_MM2
        creq = {"area": need, "min_edge": lreq["min_edge"]}
        area_mm2, edge_mm, usable_mm2, dropped_mm2, use = _measure(upoly, creq)
        kitchen_rules.setdefault(krid, {})["component"] = lrid
        m_edge = edge_mm - creq["min_edge"]
        m_area = usable_mm2 - need
        m = min(m_edge, m_area / max(creq["min_edge"], 1))
        worst = m if worst is None else min(worst, m)
        if m_edge < -1.0 or m_area < -1e4:
            for r in (lrid, krid):
                if r not in failing:
                    failing.append(r)
            _short("living", creq, edge_mm, usable_mm2)
            details.append(f"{_nm(ctx, lrid)} + {_nm(ctx, krid)} (open component): edge "
                           f"{round(edge_mm)}mm/{creq['min_edge']}, usable area "
                           f"{usable_mm2 / 1e6:.2f}m²/{need / 1e6:.2f} (of {area_mm2 / 1e6:.2f})")
    ok = not failing
    detail = "all rooms meet minimum size" if ok else "undersized: " + "; ".join(details)
    if pinched:
        detail += f" · pinched: {_nms(ctx, pinched)}"
    if slivers:
        detail += f" · below min width: {', '.join(slivers)}"
    if skipped:
        detail += f" (no MINIMUM_SIZES entry, skipped: {_nms(ctx, skipped)})"
    return {"ok": ok, "failing_rooms": failing,
            "margin": 0.0 if worst is None else worst, "detail": detail,
            "pinched_rooms": pinched, "shape_rooms": shaped, "kitchen_rules": kitchen_rules,
            "shortfalls": {k: sorted(v, reverse=True) for k, v in sorted(short.items())}}


# ── node-in-room (soft, diagnostic) ─────────────────────────────────────────────

def check_node_in_room(ctx):
    """Soft diagnostic: how many rooms did not naturally contain their node after
    the Stage-0 solve (report.node_relocated). Ranks below placement and geometric
    compliance by design — the marker is relocated, the plan stands. margin =
    −(count). Skipped when the plan carries no Stage-0 report."""
    report = ctx["plan"].get("report")
    if not report:
        return {"ok": True, "failing_rooms": [], "margin": 0.0,
                "detail": "no Stage-0 report — skipped", "skipped": True}
    relocated = report.get("node_relocated") or []
    ok = not relocated
    detail = "every node sits inside its own room" if ok else \
        f"{len(relocated)} room(s) did not contain their node: {_nms(ctx, relocated)}"
    return {"ok": ok, "failing_rooms": list(relocated), "margin": -float(len(relocated)),
            "detail": detail}


# ── kitchen sensors (Camilo 2026-11-24) ─────────────────────────────────────────

def check_kitchen_ratio(ctx):
    """The kitchen's area is at most KITCHEN_LIVING_MAX_RATIO of the living room's. Closes the
    gap in min_room_size, where an open living room is judged jointly with its kitchen, so
    swapping their labels changes nothing. Living = every member of a room whose primary (or
    whole) node is living, hall arms included, as the corpus measure counts them. Kitchen =
    rooms labelled kitchen (a kitchen's hall arms are hallway and do not count). Skipped when
    either is missing. margin = limit - ratio."""
    heads = {}
    for rid in ctx["poly_by_id"]:
        if not (isinstance(rid, str) and "/" in rid) or rid.endswith("/primary"):
            heads[_group_base(rid)] = (rid, ctx["label_by_id"].get(rid))

    def area(rid):
        return SPoly(ctx["poly_by_id"][rid]).buffer(0).area * ctx["mm"] ** 2 / 1e6
    living = kitchen = 0.0
    kit_ids, liv_ids = [], []
    for rid in ctx["poly_by_id"]:
        head, lab = heads.get(_group_base(rid), (rid, ctx["label_by_id"].get(rid)))
        if lab == "living":
            living += area(rid)
            if head not in liv_ids:
                liv_ids.append(head)
        elif ctx["label_by_id"].get(rid) == "kitchen":
            kitchen += area(rid)
            kit_ids.append(rid)
    if living <= 0 or kitchen <= 0:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no kitchen or no living room — skipped"}
    ratio = kitchen / living
    ok = ratio <= KITCHEN_LIVING_MAX_RATIO + 1e-6
    return {"ok": ok, "failing_rooms": [] if ok else kit_ids + liv_ids,
            "margin": round(KITCHEN_LIVING_MAX_RATIO - ratio, 4), "ratio": round(ratio, 4),
            "detail": f"kitchen {kitchen:.1f} m² / living {living:.1f} m² = {ratio:.2f} "
                      f"(max {KITCHEN_LIVING_MAX_RATIO})"}


KITCHEN_ACCESS_SUBJECTS = {"bedroom", "master_bedroom", "study", "bathroom"}


def check_kitchen_access(ctx):
    """No bedroom, study or bathroom has a door (or open edge) onto a kitchen. Corpus: 0.2% of
    bedrooms, 0.8% of bathrooms. failing_rooms = the private rooms; `pairs` = [room, kitchen]."""
    lab = ctx["label_by_id"]
    pairs = [[rid, nb] for rid in lab if lab[rid] in KITCHEN_ACCESS_SUBJECTS
             for nb in sorted(ctx["door_adj"].get(rid, ()), key=str) if lab.get(nb) == "kitchen"]
    failing = list(dict.fromkeys(p[0] for p in pairs))
    detail = "no private room opens onto a kitchen" if not pairs else "; ".join(
        f"{_nm(ctx, r)} opens onto {_nm(ctx, k)}" for r, k in pairs)
    return {"ok": not pairs, "failing_rooms": failing, "margin": -float(len(failing)),
            "detail": detail, "pairs": pairs}


# ── balcony_access (Camilo 2026-11-25) ──────────────────────────────────────────

BALCONY_ACCESS_ROOMS = {"living", "dining", "hallway", "bedroom", "master_bedroom", "study"}
BALCONY_VIA_KITCHEN = {"living", "dining"}


def _kitchen_open_to_common(ctx, kid):
    """Is kitchen `kid` joined by an open edge (`_is_open_edge`) directly to a living or dining
    room? An open edge to a hallway alone does not count."""
    lab = ctx["label_by_id"]
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if kid not in (u, v):
            continue
        o = v if u == kid else u
        if lab.get(o) in BALCONY_VIA_KITCHEN and _is_open_edge(ctx, e, u, v):
            return True
    return False


def check_balcony_access(ctx):
    """A balcony has a door or open edge to living, dining, hallway, bedroom, master bedroom or
    study, or to a kitchen that is open to living or dining. A bathroom never counts, nor does a
    closed kitchen, nor a kitchen open to a hallway only. Skipped when the plan has no balcony.
    failing_rooms = the balconies without such access; margin = -(their count)."""
    lab = ctx["label_by_id"]
    bals = [r for r, l in lab.items() if l == "balcony"]
    if not bals:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no balcony — skipped"}
    failing = []
    for b in bals:
        nbs = ctx["door_adj"].get(b, ())
        if any(lab.get(n) in BALCONY_ACCESS_ROOMS for n in nbs):
            continue
        if any(lab.get(n) == "kitchen" and _kitchen_open_to_common(ctx, n) for n in nbs):
            continue
        failing.append(b)
    detail = "every balcony opens to a common room, a bedroom or an open kitchen" if not failing else \
        "; ".join(f"{_nm(ctx, b)} has no valid access (reaches only "
                  f"{_nms(ctx, ctx['door_adj'].get(b, ()))})" for b in failing)
    return {"ok": not failing, "failing_rooms": failing, "margin": -float(len(failing)),
            "detail": detail}


def kitchen_open_gaps(plan, mm=None):
    """Measure (no sensor; Camilo 2026-11-25, hard or note undecided): kitchens open to a hallway
    and walled from a living or dining room they touch by 1.2 m or more.
    -> [{"kitchen": id, "hallway": id, "partner": id, "label": "living"|"dining", "wall_mm": float,
         "connection": 0|1|2 | None}]. Used by the search and the sweep report only. `plan` = a
    realised plan (rooms with polygons, edges with connection); `mm` = mm per plan unit."""
    mm = mm or SCALE
    rooms = plan.get("rooms") or []
    lab = {r.get("id"): _label(r) for r in rooms}
    poly = {r.get("id"): SPoly(r["polygon"]).buffer(0) for r in rooms
            if r.get("polygon") and len(r["polygon"]) >= 3}
    ctx = {"label_by_id": lab}
    conn = {}
    for e in plan.get("edges") or []:
        conn[frozenset((e.get("u"), e.get("v")))] = e
    tol = 0.1 / mm
    out = []
    for k in sorted((r for r, l in lab.items() if l == "kitchen" and r in poly), key=str):
        hall = [h for h in sorted(poly, key=str) if lab.get(h) == "hallway"
                and frozenset((k, h)) in conn
                and _is_open_edge(ctx, conn[frozenset((k, h))], k, h)]
        if not hall:
            continue
        for o in sorted((r for r, l in lab.items() if l in BALCONY_VIA_KITCHEN and r in poly), key=str):
            e = conn.get(frozenset((k, o)))
            if e is not None and _is_open_edge(ctx, e, k, o):
                continue
            w = poly[k].boundary.intersection(poly[o].buffer(tol)).length * mm
            if w >= OPEN_EDGE_MIN_WALL_COMMON_MM - 1.0:
                out.append({"kitchen": k, "hallway": hall[0], "partner": o, "label": lab[o],
                            "wall_mm": round(w, 1), "connection": None if e is None else e.get("connection")})
    return out


# ── door_fits, hall_width, entrance_clear (Camilo 2026-11-25; change file door_hall_entrance.json) ──

def check_door_fits(ctx):
    """Every door edge (connection 1) has a shared wall that takes a door. Reads derive_doors' own
    result, `plan.report.doors_unplaced`, and does not recompute it: a pair listed there has no
    drawn door. The entrance entry is left out (entrance_clear reads the entrance); a balcony edge
    with connection 2 is not a door edge here. Skipped for a plan without the report (a retrieved
    plan). failing_rooms = both rooms of each pair; `pairs` = [[u, v, wall_mm]]; margin = -(pairs)."""
    rep = ctx["plan"].get("report") or {}
    if "doors_unplaced" not in rep:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no door report (retrieved plan) — skipped"}
    door_edges = {frozenset((str(e.get("u")), str(e.get("v"))))
                  for e in ctx["plan"].get("edges") or [] if e.get("connection") == 1}
    pairs = []
    for d in rep["doors_unplaced"]:
        u, v = d.get("u"), d.get("v")
        if u is None or v is None or "entrance" in (u, v):
            continue
        if frozenset((str(u), str(v))) in door_edges and _group_base(str(u)) != _group_base(str(v)):
            pairs.append([u, v, d.get("segment_mm")])
    failing = list(dict.fromkeys(r for p in pairs for r in p[:2]))
    detail = "every door edge has a wall of at least %d mm" % DOOR_MIN_WALL_MM if not pairs else "; ".join(
        f"{_nm(ctx, u)} - {_nm(ctx, v)} door on a wall of "
        + ("no shared wall" if w is None else f"{w:.0f} mm") + f" (needs {DOOR_MIN_WALL_MM})"
        for u, v, w in pairs)
    return {"ok": not pairs, "failing_rooms": failing, "margin": -float(len(pairs)),
            "detail": detail, "pairs": pairs}


def _hall_union(ctx, hid):
    """The hall part plus the rooms it is open to (connection 2) and the nodes of its own room (same
    id prefix): one geometry, tiny seams closed. -> (hall polygon, union polygon, partner ids)."""
    polys = ctx["poly_by_id"]
    eps = 0.01 / ctx["mm"]            # 0.01 mm: only float seams
    partners = {r for r in polys if r != hid and isinstance(r, str) and "/" in r
                and _group_base(r) == _group_base(hid) and isinstance(hid, str) and "/" in hid}
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if hid in (u, v) and _is_open_edge(ctx, e, u, v):
            o = v if u == hid else u
            if o in polys:
                partners.add(o)
    hall = SPoly(polys[hid]).buffer(0)
    geoms = [hall] + [SPoly(polys[r]).buffer(0) for r in sorted(partners, key=str)]
    uni = unary_union([g.buffer(eps, join_style=2) for g in geoms]).buffer(-eps, join_style=2)
    return hall, uni, sorted(partners, key=str)


def _hall_lost_m2(hall, uni, width_units, mm):
    """Area of the hall (m2) that a width x width square cannot reach inside the union."""
    r = width_units / 2.0
    opened = uni.buffer(-r, join_style=2).buffer(r, join_style=2)
    return hall.difference(opened).area * (mm / 1000.0) ** 2


def hall_clear_mm(ctx, hid, hi_mm=None):
    """Largest clear width (mm, to 5 mm) the hall part keeps in the union, by bisection; at most
    HALL_CLEAR_MM unless `hi_mm` is given."""
    hall, uni, _ = _hall_union(ctx, hid)
    lo, hi = 0.0, float(hi_mm or HALL_CLEAR_MM)
    mm = ctx["mm"]
    if _hall_lost_m2(hall, uni, hi / mm, mm) <= HALL_NECK_LOST_M2:
        return hi
    while hi - lo > 5.0:
        mid = (lo + hi) / 2.0
        if _hall_lost_m2(hall, uni, mid / mm, mm) <= HALL_NECK_LOST_M2:
            lo = mid
        else:
            hi = mid
    return lo


def check_hall_width(ctx):
    """Every hallway part is at least HALL_CLEAR_MM (1000 mm) clear. Measure: a morphological opening
    (mitred) of the union of the hall part, the nodes of its own room and the rooms open to it
    (connection 2); only the area lost inside the hall counts, and more than HALL_NECK_LOST_M2 fails.
    A hall whose long side is open to a living room is part of a wide space, so it is no neck.
    Generator demands (hallway min_edge 900) are unchanged. Skipped without a hallway.
    margin = -(area lost, m2, summed over the failing halls); `clear_mm` {hall: width}."""
    lab, polys, mm = ctx["label_by_id"], ctx["poly_by_id"], ctx["mm"]
    halls = sorted((r for r, l in lab.items() if l == "hallway" and r in polys), key=str)
    if not halls:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no hallway — skipped"}
    failing, lost_by, clear = [], {}, {}
    for h in halls:
        hall, uni, _ = _hall_union(ctx, h)
        lost = _hall_lost_m2(hall, uni, HALL_CLEAR_MM / mm, mm)
        if lost > HALL_NECK_LOST_M2:
            failing.append(h)
            lost_by[h] = round(lost, 3)
            clear[h] = round(hall_clear_mm(ctx, h))
    detail = f"every hallway part is {HALL_CLEAR_MM} mm clear" if not failing else "; ".join(
        f"{_nm(ctx, h)} is {clear[h]} mm clear, {lost_by[h]:.2f} m² of it narrower than "
        f"{HALL_CLEAR_MM} mm" for h in failing)
    return {"ok": not failing, "failing_rooms": failing,
            "margin": -round(sum(lost_by.values()), 3), "detail": detail,
            "clear_mm": clear, "lost_m2": lost_by}


def entrance_opening(plan, mm=None):
    """The opening the drawing uses for the entrance: the plan's entrance door (derive_doors), a
    segment on the unit boundary. -> {a, b, centre, width, width_mm, edge_index, at_m, edge_m} (plan
    units for points; at_m = distance of the centre from the first vertex of its boundary edge, m)
    or None when no entrance door was drawn."""
    d = next((x for x in plan.get("doors") or [] if x.get("kind") == "entrance"), None)
    if d is None:
        return None
    mm = mm or (plan.get("frame") or {}).get("mm_per_unit") or SCALE
    wa, wb = d["wall"]
    L = math.hypot(wb[0] - wa[0], wb[1] - wa[1]) or 1.0
    ux, uy = (wb[0] - wa[0]) / L, (wb[1] - wa[1]) / L
    cx, cy = d["centre"]
    h = d["width"] / 2.0
    bd = (plan.get("frame") or {}).get("boundary") or []
    idx = None
    for i in range(len(bd)):
        a, b = bd[i], bd[(i + 1) % len(bd)]
        if (math.hypot(a[0] - wa[0], a[1] - wa[1]) < 1e-9 and math.hypot(b[0] - wb[0], b[1] - wb[1]) < 1e-9):
            idx = i
            break
    return {"a": [cx - ux * h, cy - uy * h], "b": [cx + ux * h, cy + uy * h], "centre": [cx, cy],
            "width": d["width"], "width_mm": d["width_mm"], "edge_index": idx,
            "at_m": round(math.hypot(cx - wa[0], cy - wa[1]) * mm / 1000.0, 4),
            "edge_m": round(L * mm / 1000.0, 4)}


ENTRANCE_MIN_OVERLAP_MM = 5.0     # a room that touches the opening by less than this does not count


def entrance_rooms(plan, mm, opening=None):
    """{room base id: mm of the opening inside it} for the entrance opening, whole rooms (the nodes
    of one room, hall arms included, add up). Also {base: label of the longest node}."""
    op = opening or entrance_opening(plan, mm)
    if op is None:
        return {}, {}
    seg = LineString([op["a"], op["b"]])
    eps = 2.0 / mm                          # 2 mm: rooms tile the boundary to float noise
    tot, best = {}, {}
    for r in plan.get("rooms") or []:
        if not r.get("polygon") or len(r["polygon"]) < 3:
            continue
        ln = seg.intersection(SPoly(r["polygon"]).buffer(0).buffer(eps, join_style=2)).length * mm
        if ln < ENTRANCE_MIN_OVERLAP_MM:
            continue
        b = _group_base(r["id"])
        tot[b] = tot.get(b, 0.0) + ln
        if ln > best.get(b, (0, None))[0]:
            best[b] = (ln, _label(r))
    return {b: round(v, 1) for b, v in tot.items()}, {b: v[1] for b, v in best.items()}


def check_entrance_clear(ctx):
    """The entrance opening (the 0.9 m door the drawing uses, `entrance_opening`) lies wholly in one
    room; a room's hall arms count as that room. An entrance mainly in a kitchen is not a failure;
    `main_label` reports it. Skipped when no entrance door is drawn. failing_rooms = the rooms the
    opening touches when it spans more than one. margin = -(mm of the opening outside its main room)."""
    mm = ctx["mm"]
    op = entrance_opening(ctx["plan"], mm)
    if op is None:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no entrance door drawn — skipped"}
    tot, lab = entrance_rooms(ctx["plan"], mm, op)
    if not tot:
        return {"ok": False, "failing_rooms": [], "margin": -float(op["width_mm"]),
                "detail": "the entrance opening touches no room", "opening": {k: op[k] for k in
                ("edge_index", "at_m", "edge_m", "width_mm")}, "main_label": None}
    main = max(tot, key=lambda b: tot[b])
    outside = max(0.0, op["width_mm"] - tot[main])
    ok = outside <= 3.0
    parts = ", ".join(f"{b} ({lab.get(b)}) {v:.0f} mm" for b, v in sorted(tot.items(), key=lambda kv: -kv[1]))
    return {"ok": ok, "failing_rooms": [] if ok else sorted(tot, key=lambda b: -tot[b]),
            "margin": -round(outside, 1) if not ok else 0.0,
            "detail": (f"entrance opening {op['width_mm']:.0f} mm at {op['at_m']:.2f} m of {op['edge_m']:.2f} m "
                       f"on boundary edge {op['edge_index']}: " + parts
                       + ("" if ok else " (spans more than one room)")),
            "opening": {k: op[k] for k in ("edge_index", "at_m", "edge_m", "width_mm")},
            "rooms_mm": tot, "main_room": main, "main_label": lab.get(main)}


HALL_PRIVATE = ("bedroom", "master_bedroom", "bathroom")
HALL_MIN_PRIVATE_SIDES = 2


def hall_measures(plan, mm=None):
    """Measure (no sensor; Camilo 2026-11-25): every hallway part with its size and what it serves.
    -> [{"hall": id, "short_m": largest square that fits (m), "area_m2", "living_m2" (all living
    rooms), "ratio_to_living", "serves": [room bases with a door (connection 1) to it, own room and
    the entrance left out], "open_to": [living or dining node ids it is open to (connection 2)],
    "excess": [reasons]}]. Excess: short side over HALL_EXCESS_SHORT_M, or at most
    HALL_EXCESS_MAX_DOORS rooms served by door and open to living or dining. Used by the hall
    cleanup pass and the sweep report."""
    from packages.floorplan_core.room_norms import HALL_EXCESS_MAX_DOORS, HALL_EXCESS_SHORT_M
    mm = mm or SCALE
    k = (mm / 1000.0) ** 2
    rooms = plan.get("rooms") or []
    lab = {r.get("id"): _label(r) for r in rooms}
    poly = {r.get("id"): SPoly(r["polygon"]).buffer(0) for r in rooms
            if r.get("polygon") and len(r["polygon"]) >= 3}
    living = sum(poly[r].area for r in poly if lab.get(r) == "living") * k
    out = []
    # stray hall (Camilo 2026-11-26): a hall (all its arms together) is kept only when at least
    # HALL_MIN_PRIVATE_SIDES rooms of bedroom, master bedroom or bathroom border it
    private_nb = {}
    for e in plan.get("edges") or []:
        u, v = e.get("u"), e.get("v")
        for a, b in ((u, v), (v, u)):
            if lab.get(a) == "hallway" and lab.get(b) in HALL_PRIVATE and b in poly and a in poly:
                private_nb.setdefault(_group_base(str(a)), set()).add(b)
    for h in sorted((r for r, l in lab.items() if l == "hallway" and r in poly), key=str):
        g = poly[h]
        ring = [list(c) for c in g.exterior.coords[:-1]] if g.geom_type == "Polygon" else None
        side = (_max_square_side(ring, _bbox_min_side(ring)) * mm / 1000.0) if ring else 0.0
        serves, open_to = [], []
        for e in plan.get("edges") or []:
            u, v = e.get("u"), e.get("v")
            if h not in (u, v):
                continue
            o = v if u == h else u
            if o not in poly:
                continue
            if e.get("connection") == 1 and _group_base(str(o)) != _group_base(str(h)) \
                    and _group_base(str(o)) not in serves:
                serves.append(_group_base(str(o)))
            if e.get("connection") == 2 and lab.get(o) in ("living", "dining"):
                open_to.append(o)
        why = []
        private = sorted({_group_base(str(x)) for x in private_nb.get(_group_base(str(h)), ())})
        if len(private) < HALL_MIN_PRIVATE_SIDES:
            why.append(f"stray: borders {len(private)} private room(s), fewer than {HALL_MIN_PRIVATE_SIDES}")
        if side > HALL_EXCESS_SHORT_M + 1e-9:
            why.append(f"short side {side:.2f} m over {HALL_EXCESS_SHORT_M} m")
        if len(serves) <= HALL_EXCESS_MAX_DOORS and open_to:
            why.append(f"serves {len(serves)} room(s) by door and is open to {', '.join(map(str, open_to))}")
        out.append({"hall": h, "short_m": round(side, 3), "area_m2": round(g.area * k, 3),
                    "living_m2": round(living, 3), "ratio_to_living": None if not living else round(g.area * k / living, 3),
                    "serves": serves, "open_to": sorted(open_to, key=str), "excess": why})
    return out


# ── programme (Camilo 2026-11-25) ───────────────────────────────────────────────

def check_programme(ctx):
    """Every room of the retrieved plan is still there. The retrieved rooms are the Spec's whole and
    primary nodes (no tool adds or removes a node; hall arms, nooks and storage parts are parts of a
    room). A room is there when its node has a polygon with area. Counted per label as well, so a
    plan that keeps the ids but loses a kitchen fails. It does not compare with the requested
    programme. Skipped without a Spec. margin = -(rooms missing)."""
    nodes = [n for n in (ctx.get("spec") or {}).get("nodes") or []
             if (n.get("kind") or "whole") in ("whole", "primary")]
    if not nodes:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no spec nodes — skipped"}
    have = {str(r): SPoly(p).buffer(0).area * ctx["mm"] ** 2 for r, p in ctx["poly_by_id"].items()}
    missing = [n for n in nodes if have.get(str(n["id"]), 0.0) < 1e4]      # 0.01 m2
    want, got = {}, {}
    for n in nodes:
        lab = _label(n)
        want[lab] = want.get(lab, 0) + 1
    ids = {str(n["id"]) for n in nodes}
    for rid, lab in ctx["label_by_id"].items():
        if str(rid) in ids and have.get(str(rid), 0.0) >= 1e4:
            got[lab] = got.get(lab, 0) + 1
    lost = {k: (want[k], got.get(k, 0)) for k in sorted(want) if got.get(k, 0) < want[k]}
    ok = not missing and not lost
    detail = f"all {len(nodes)} rooms of the retrieved plan are realised" if ok else \
        "missing: " + ", ".join(f"{k} {g} of {w}" for k, (w, g) in lost.items())
    return {"ok": ok, "failing_rooms": [n["id"] for n in missing],
            "margin": -float(max(len(missing), sum(w - g for w, g in lost.values()))), "detail": detail}

# ── walk (2026-11-26) ───────────────────────────────────────────────────────────
# A disc of WALK_CLEAR_MM walks from the entrance door through the DRAWN walls and door
# openings. reachability reads the room graph; walk reads what is drawn.

WALK_CLEAR_MM = 800.0       # disc diameter: the clear width a person needs
WALK_WALL_MM = 100.0        # drawn wall thickness
WALK_MIN_AREA_M2 = 0.02     # a room is reached when the disc's free space covers this much of it


def walk_unreached(plan, mm, clear=WALK_CLEAR_MM, wall=WALK_WALL_MM, geometry=None):
    """Rooms (not balconies) that an 800 mm disc cannot reach from the entrance door through the
    drawn plan. Polygons are in plan units, `mm` = mm per unit. A shared edge with connection 2
    (open) is an opening along its whole length; a door is an opening over its width.
    -> list of room ids, or None when the plan has no entrance door / no free space (not judged)."""
    rooms = {}
    for r in plan.get("rooms") or []:
        poly = r.get("polygon") or []
        if len(poly) > 2:
            rooms[r.get("id")] = SPoly(poly).buffer(0)
    lab = {r.get("id"): _label(r) for r in plan.get("rooms") or []}
    if not rooms:
        return None
    walls = unary_union([p.exterior.buffer(wall / 2 / mm, cap_style=2, join_style=2) for p in rooms.values()
                         if p.geom_type == "Polygon"])
    eps = 2.0 / mm
    cuts, owners = [], []     # owners: (cut, ids of the rooms it opens into); a door too narrow to pass is a cut but no owner
    for ed in plan.get("edges") or []:
        u, v = ed.get("u"), ed.get("v")
        if ed.get("connection") == 2 and u in rooms and v in rooms and "balcony" not in (lab.get(u), lab.get(v)):
            s = rooms[u].exterior.intersection(rooms[v].exterior.buffer(eps))
            for g in getattr(s, "geoms", [s]):
                if g.geom_type == "LineString" and g.length * mm > 60:
                    cuts.append(g.buffer(wall * 0.75 / mm, cap_style=2))
                    owners.append((cuts[-1], {u, v}))
    ent = None
    for d in plan.get("doors") or []:
        try:
            (ax, ay), (bx, by) = d["segment"]
            n = math.hypot(bx - ax, by - ay) or 1.0
            ux, uy = (bx - ax) / n, (by - ay) / n
            cx, cy = d["centre"]
            h = d["width"] / 2
        except (KeyError, TypeError, ValueError):
            continue
        dline = LineString([(cx - ux * h, cy - uy * h), (cx + ux * h, cy + uy * h)])
        cuts.append(dline.buffer(wall * 0.75 / mm, cap_style=2))
        if d.get("kind") == "entrance":
            ent = SPoint(cx, cy)
            owners.append((cuts[-1], {rid for rid, rp in rooms.items() if rp.distance(SPoint(cx, cy)) <= eps * 2}))
            continue
        # clear opening (Camilo 2026-11-26): on each side of the wall the door span must keep a free run of
        # at least the disc width after the drawn walls (a wall stub or a corner next to the door narrows it)
        off = (wall + 40.0) / 2 / mm
        run = []
        for sgn in (1, -1):
            ln = LineString([(cx - ux * h - sgn * uy * off, cy - uy * h + sgn * ux * off),
                             (cx + ux * h - sgn * uy * off, cy + uy * h + sgn * ux * off)])
            fr = ln.difference(walls)
            run.append(max([g.length for g in getattr(fr, "geoms", [fr]) if g.geom_type == "LineString"] or [0.0]))
        if min(run) * mm < clear - 5.0:
            continue
        owners.append((cuts[-1], {rid for rid, rp in rooms.items() if rp.distance(SPoint(cx, cy)) <= eps * 2}))
    if ent is None:
        return None
    allr = unary_union([p.buffer(eps) for p in rooms.values()])
    free = allr.difference(walls.difference(unary_union(cuts)) if cuts else walls).buffer(0)
    core = free.buffer(-(clear / 2) / mm)
    if core.is_empty:
        return None
    comps = list(getattr(core, "geoms", [core]))
    start = min(comps, key=lambda g: g.distance(ent))
    if geometry is not None:      # drawing aid: walls, openings, free floor, the disc's reachable core
        geometry.update(walls=walls, cuts=unary_union(cuts) if cuts else None, free=free,
                        start=start, ent=ent, rooms=rooms)
    # reached (2026-11-26): the disc's core covers the room; a room with disc space the core did not reach is
    # not reached (a stub or neck blocks it); a room with no disc space at all (a narrow strip) counts as
    # reached when the disc comes within clear/2 of a door with a clear opening of the disc width, or of an
    # open edge. How wide the room is, is min_room_size's question.
    near = clear / 2 + 1.0

    ccomps = list(getattr(core, "geoms", [core]))

    def _reached(rid, p):
        m2 = lambda g: g.intersection(p).area * mm * mm / 1e6                  # noqa: E731
        got = m2(start)
        other = max([m2(c) for c in ccomps if c is not start] or [0.0])
        if got >= WALK_MIN_AREA_M2:
            return got >= other       # the biggest disc space of the room is the reached one (a stub at a door leaves it out)
        if other >= WALK_MIN_AREA_M2:
            return False              # disc space the disc did not reach
        return any(rid in ids and start.distance(c) * mm <= near for c, ids in owners)

    return [rid for rid, p in rooms.items() if lab.get(rid) != "balcony" and not _reached(rid, p)]


HALL_LABELS = ("hallway", "corridor", "entrance")


def _same_area_pair(ctx, u, v):
    """No wall and no door (Camilo 2026-11-26): hall-hall, hall-living, living-living, and two nodes
    of one room (ids sharing the part before "/", neither a hallway arm). Living-dining excluded."""
    lab = ctx["label_by_id"]
    lu, lv = lab.get(u), lab.get(v)
    ku = "hall" if lu in HALL_LABELS else ("living" if lu == "living" else None)
    kv = "hall" if lv in HALL_LABELS else ("living" if lv == "living" else None)
    if ku and kv:
        return True
    if ku == "hall" or kv == "hall":
        return False
    return "/" in f"{u}{v}" and str(u).split("/", 1)[0] == str(v).split("/", 1)[0]


def check_common_walls(ctx):
    """No wall and no door between hall-hall, hall-living, living-living or two nodes of one room: the area is open
    (Camilo 2026-11-26). An edge counts as open only when separation / wall_type says open, else
    connection 2.
    Dining is not covered (undecided). failing_rooms = both rooms of each wall; `pairs` = [u, v]."""
    pairs, bad = [], []
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if u is None or v is None or not _same_area_pair(ctx, u, v):
            continue
        t = e.get("separation") or e.get("wall_type")
        opened = (t == "open") if t in ("wall", "door", "open") else (e.get("connection") == 2 or e.get("open") is True)
        wall = not opened
        if wall:
            pairs.append([u, v])
            bad += [r for r in (u, v) if r not in bad]
    ok = not pairs
    return {"ok": ok, "failing_rooms": bad, "margin": -float(len(pairs)), "pairs": pairs,
            "detail": "no wall or door inside a living area" if ok else
            "wall or door inside one living area: " + "; ".join(f"{_nm(ctx, u)} | {_nm(ctx, v)}" for u, v in pairs)}


BALCONY_FRONT_MIN_M = 0.3          # a contact run shorter than this is a corner touch
BALCONY_SQUARE_RATIO = 1.05        # a balcony whose sides differ by less than this has no long side


def check_balcony_frontage(ctx):
    """A balcony fails when its only external contact is a short side: its longest side does not lie
    on an external edge (Camilo 2026-11-26). Judged on the realised polygon; an L or irregular
    balcony uses the longest side of its bounding rectangle. Contact = a run of at least
    BALCONY_FRONT_MIN_M on a target-boundary edge that room_edges lists as external for the room,
    on an edge parallel to the long side. A balcony with no external contact is not judged here
    (daylight and the programme judge it); a square one has no long side. Skipped without a target
    boundary or a balcony. failing_rooms = the balconies; margin = -(their count)."""
    lab = ctx["label_by_id"]
    bals = sorted((r for r, l in lab.items() if l == "balcony" and r in ctx["poly_by_id"]), key=str)
    tb = ctx.get("target_boundary")
    if not bals or not tb:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no balcony or no target boundary — skipped"}
    k = ctx["mm"] / 1000.0
    tb = [tuple(p) for p in tb]
    n = len(tb)
    eps = boundary_eps(tb)
    failing, notes = [], []
    for b in bals:
        poly = ctx["poly_by_id"][b]
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        w, h = (max(xs) - min(xs)) * k, (max(ys) - min(ys)) * k
        if min(w, h) <= 0 or max(w, h) / min(w, h) < BALCONY_SQUARE_RATIO:
            continue
        long_horizontal = w >= h
        ext = {e["target_edge_index"] % n for e in _external_edges(ctx, b)
               if e.get("target_edge_index") is not None}
        long_on, short_on = False, False
        for i, ivs in contact_runs(poly, tb, eps).items():
            if i % n not in ext:
                continue
            (px, py), (qx, qy) = tb[i], tb[(i + 1) % n]
            horizontal = abs(qx - px) >= abs(qy - py)
            if any((hi - lo) * k >= BALCONY_FRONT_MIN_M - 1e-9 for lo, hi in ivs):
                if horizontal == long_horizontal:
                    long_on = True
                else:
                    short_on = True
        if short_on and not long_on:
            failing.append(b)
            notes.append(f"{_nm(ctx, b)} ({max(w, h):.1f} x {min(w, h):.1f} m) touches the facade by a short side only")
    ok = not failing
    return {"ok": ok, "failing_rooms": failing, "margin": -float(len(failing)),
            "detail": "every balcony has its longest side on the facade or no facade contact" if ok else "; ".join(notes)}


def check_walk(ctx):
    """Every room except balconies can be reached from the entrance door by an 800 mm disc that
    passes drawn door openings and open edges and is stopped by drawn walls. Balconies are judged
    by balcony_access. Skipped when the plan has no entrance door. failing_rooms = rooms the disc
    cannot reach; margin = -(their count)."""
    unreached = walk_unreached(ctx["plan"], ctx["mm"])
    if unreached is None:
        return {"ok": True, "failing_rooms": [], "margin": 0.0, "skipped": True,
                "detail": "no entrance door or no free floor — skipped"}
    ok = not unreached
    detail = ("every room reachable on the drawn plan" if ok else
              f"not reachable through the drawn walls and doors: {_nms(ctx, unreached)}")
    return {"ok": ok, "failing_rooms": unreached, "margin": -float(len(unreached)), "detail": detail}



# ── registry: (name, fn, kind). Order = report order. ───────────────────────────
# Order = hierarchy of hardness (most binding first). boundary_capacity leads: it
# is the one constraint a move inside the unit cannot relax — the only release is to
# change a boundary edge's TYPE (e.g. inter-tenancy → exterior), which is a decision
# at the plate level, above the unit harness. Everything below it is repairable by a
# move that rearranges or re-dimensions rooms.
REGISTRY = [
    ("boundary_capacity", check_boundary_capacity, "hard"),
    ("programme",        check_programme,        "hard"),
    ("reachability",     check_reachability,     "hard"),
    ("walk",             check_walk,             "hard"),
    ("common_walls",     check_common_walls,     "hard"),
    ("access_typed",     check_access_typed,     "hard"),
    ("entrance_valid",   check_entrance_valid,   "hard"),
    ("daylight",         check_daylight,         "hard"),
    ("room_depth",       check_room_depth,       "hard"),
    ("min_room_size",    check_min_room_size,    "hard"),
    ("kitchen_ratio",    check_kitchen_ratio,    "hard"),
    ("kitchen_access",   check_kitchen_access,   "hard"),
    ("balcony_access",   check_balcony_access,   "hard"),
    ("balcony_frontage", check_balcony_frontage, "hard"),
    ("door_fits",        check_door_fits,        "hard"),
    ("hall_width",       check_hall_width,       "hard"),
    ("entrance_clear",   check_entrance_clear,   "hard"),
    ("node_in_room",     check_node_in_room,     "soft"),
]


# Sensors that read realised room polygons. At the topology stage (a retrieved
# plan, before /generate) the polygons are the SOURCE plan's, not geometry in the
# target boundary, so these say nothing about the design yet — layer="topology"
# skips them.
# kitchen_access reads doors only, but retrieved plans carry RPlan graph edges that record
# doors between rooms touching at a corner (see tools/curate_corpus.py), so it waits for the
# realised plan too.
GEOMETRIC_SENSORS = {"programme", "room_depth", "min_room_size", "kitchen_ratio", "kitchen_access", "balcony_access", "door_fits", "hall_width", "entrance_clear", "node_in_room", "walk", "common_walls", "balcony_frontage"}
# Pre-geometry feasibility questions, asked of the retrieved plan only. Once
# geometry exists the realised result is judged directly (D26 daylight, D24 size):
# boundary_capacity pins each daylight room's min width to ONE edge, so a room
# spread along a stepped facade read as over-subscribing it — layer="geometry"
# skips these.
TOPOLOGY_ONLY_SENSORS = {"boundary_capacity"}


def run_sensors(plan, room_edges, requirements=None, target_boundary=None, spec=None,
                layer=None):
    """Run the scored sensor registry. Returns {summary, checks}. Each check:
    {sensor, kind, ok, failing_rooms, rooms (legacy alias), margin, detail}.
    summary: {passed, total, gates_pass (all hard ok), soft_score (Σ soft margins)}.
    layer="topology" (a retrieved plan) skips GEOMETRIC_SENSORS; layer="geometry"
    (a generated plan) skips TOPOLOGY_ONLY_SENSORS; None runs everything."""
    ctx = _build_ctx(plan, room_edges, requirements, target_boundary, spec)
    checks = []
    for name, fn, kind in REGISTRY:
        if layer == "topology" and name in GEOMETRIC_SENSORS:
            continue
        if layer == "geometry" and name in TOPOLOGY_ONLY_SENSORS:
            continue
        res = fn(ctx)
        res["sensor"] = name
        res["kind"] = kind
        res.setdefault("failing_rooms", [])
        res["rooms"] = res["failing_rooms"]   # legacy alias for the frontend
        checks.append(res)
    passed = sum(1 for c in checks if c["ok"])
    gates_pass = all(c["ok"] for c in checks if c["kind"] == "hard")
    soft_score = sum(c["margin"] for c in checks if c["kind"] == "soft")
    return {"summary": {"passed": passed, "total": len(checks),
                        "gates_pass": gates_pass, "soft_score": round(soft_score, 4)},
            "checks": checks}
