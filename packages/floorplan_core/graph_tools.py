"""
graph_tools.py — tools an agent uses at the graph placement stage of the thin chain (2026-11-18).
Pure, no Flask.

The chain: Spec with walls -> relative realiser -> automatic cell assignment (unchanged) ->
doors, windows -> sensors. The tools edit the Spec only. The realiser and the cell assignment
rule are not touched; assign_cell adds overrides on top of that rule.

    apply(tool, spec, params) -> Result(spec, changes, warnings)
        Edits a deep copy. Raises GraphToolRejected(reason) for a no-op or an invalid edit.
        Every accepted result passes spec.spec_problems.
    observe(spec, plan, sensors) -> dict          metres and m2 (see "units" in the result)
    build_spec(base_inputs) -> dict               the Spec of the relative chain, as
                                                  server._generate_plan builds it
    run_steps(base_inputs, steps) -> {spec, plan, sensors, observation, log, ...}
    schemas() -> [tool schema]                    for an LLM agent

Tools (params in Spec units, i.e. boundary units; observation gives m_per_unit):
    move_node     {id, pos}              set nodes[].pos. Inside the boundary. Walls follow by t.
    set_t         {wall, t}              t of one wall by wall id. t strictly between 0 and 1 (T_MIN..T_MAX).
    set_line      {line, coord_m}        move every non-degenerate wall of a free line to one
                                         coordinate in metres (t per wall from the coordinate).
    swap_rooms    {a, b}                 the two rooms exchange labels (see _swap_rooms);
                                         positions and adjacencies stay per node.
    set_adjacency {u, v, present, axis?} add or remove an adjacency (and its walls).
    set_connection {u, v, type}          wall | door | open on an existing adjacency. The shared
                                         wall exists only after realisation, so run_steps checks it
                                         there (open kitchen/living/dining >= 1.2 m, other open
                                         other open >= 0.9 m, door >= 1.0 m; same source room exempt).
    assign_cell   {cell, to}             give one grid cell to a touching node (cell id from
                                         observe()["cells"], named by the lines around it).

Wall rules (relative_grid constants): a wall is degenerate when the node gap on its axis is
under DEGENERATE_FRAC (5%) of the boundary extent on that axis. A new wall joins an existing
line on its axis when its coordinate is within CLUSTER_FRAC (2%) of the line's coordinate.
The axis of a wall is never changed by an edit. After each edit a wall whose gap has fallen
under the threshold (and was not under it before) gives the warning `degenerate:<wall id>`.
"""
import copy
import math
import re
from dataclasses import dataclass, field

from shapely.geometry import LineString, Point as SPoint, Polygon as SPoly

from packages.floorplan_core.relative_grid import DEGENERATE_FRAC, TOL_FRAC
from packages.floorplan_core.spec import spec_problems

CLUSTER_FRAC = TOL_FRAC * 0.5      # 2% of extent: the relative grid's line cluster radius
# t of a wall for set_t and set_line (Camilo 2026-11-25; was the tab slider's -0.25..1.25). At 0 or
# 1 the wall sits on a node, so the range stops T_MARGIN short of both.
T_MARGIN = 0.02
T_MIN, T_MAX = T_MARGIN, 1.0 - T_MARGIN
ADJ_EPS = 1e-7                     # shared boundary length that counts as touching


class GraphToolRejected(Exception):
    """A no-op or invalid edit. `reason` says why."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Result:
    spec: dict
    changes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ── helpers ─────────────────────────────────────────────────────────────────

def _ai(axis):
    return 0 if axis == "x" else 1


def _extent(spec):
    b = spec["boundary"]
    return {"x": (min(p[0] for p in b), max(p[0] for p in b)),
            "y": (min(p[1] for p in b), max(p[1] for p in b))}


def _node(spec, nid):
    for n in spec.get("nodes") or []:
        if str(n["id"]) == str(nid):
            return n
    raise GraphToolRejected(f"unknown node id {nid!r}")


def _pos_map(spec):
    return {str(n["id"]): n["pos"] for n in spec.get("nodes") or [] if n.get("pos")}


def _num(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise GraphToolRejected(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _gap(spec, e, w, pos=None):
    pos = pos or _pos_map(spec)
    pu, pv = pos.get(str(e["u"])), pos.get(str(e["v"]))
    if pu is None or pv is None:
        return None
    a = _ai(w["axis"])
    return abs(pv[a] - pu[a])


def _is_gap_degenerate(spec, e, w, ext, pos=None):
    g = _gap(spec, e, w, pos)
    lo, hi = ext[w["axis"]]
    return g is not None and g < DEGENERATE_FRAC * max(hi - lo, 1e-9)


def wall_coordinate(spec, e, w, pos=None):
    """Where the wall sits now: pos_u + t (pos_v - pos_u) on its axis; the source `coord`
    (else None) for a wall with t null."""
    if w.get("t") is None:
        return w.get("coord")
    pos = pos or _pos_map(spec)
    pu, pv = pos.get(str(e["u"])), pos.get(str(e["v"]))
    if pu is None or pv is None:
        return w.get("coord")
    a = _ai(w["axis"])
    return pu[a] + float(w["t"]) * (pv[a] - pu[a])


def _all_walls(spec):
    return [(e, w) for e in spec.get("adjacencies") or [] for w in e.get("walls") or []]


def _find_wall(spec, wid):
    for e, w in _all_walls(spec):
        if w.get("id") == wid:
            return e, w
    raise GraphToolRejected(f"unknown wall id {wid!r}")


def line_positions(spec):
    """{(axis, line id): coordinate now}, by the relative realiser's rule
    (realise_relative.line_coordinates) for walls that carry `coord`; walls without
    `coord` use the mean of their current coordinates. Lines merged into a boundary line are
    listed at their source coordinate."""
    pos = _pos_map(spec)
    groups = {}
    for e, w in _all_walls(spec):
        groups.setdefault((w["axis"], w["line"]), []).append((e, w))
    out = {}
    for key, ws in groups.items():
        if all(w.get("coord") is not None for _e, w in ws):
            src = sum(float(w["coord"]) for _e, w in ws) / len(ws)
            movers = [(float(w["coord"]), wall_coordinate(spec, e, w, pos))
                      for e, w in ws if w.get("t") is not None]
            fixed = any(w.get("fixed") is True for _e, w in ws) or not movers
            out[key] = src if fixed else src + sum(v - c0 for c0, v in movers) / len(movers)
        else:
            cs = [wall_coordinate(spec, e, w, pos) for e, w in ws if w.get("t") is not None]
            cs = [c for c in cs if c is not None]
            if cs:
                out[key] = sum(cs) / len(cs)
    return out


def _degenerate_set(spec):
    ext = _extent(spec)
    pos = _pos_map(spec)
    return {w["id"] for e, w in _all_walls(spec)
            if w.get("id") and w.get("t") is not None and _is_gap_degenerate(spec, e, w, ext, pos)}


def _wall_coords(spec):
    pos = _pos_map(spec)
    return {w["id"]: wall_coordinate(spec, e, w, pos) for e, w in _all_walls(spec) if w.get("id")}


def _finish(before, after, changes, new_walls=()):
    """Checks the result, adds wall coordinate changes and degenerate warnings."""
    problems = spec_problems(after)
    if problems:
        raise GraphToolRejected("invalid spec: " + "; ".join(problems[:3]))
    c0, c1 = _wall_coords(before), _wall_coords(after)
    moved = [{"kind": "wall_coord", "wall": k, "from": c0[k], "to": c1[k]}
             for k in sorted(c1) if k in c0 and c0[k] is not None and c1[k] is not None
             and abs(c1[k] - c0[k]) > 1e-12]
    before_deg = _degenerate_set(before) - set(new_walls)
    warnings = [f"degenerate:{wid}" for wid in sorted(_degenerate_set(after) - before_deg)]
    return Result(after, changes + moved, warnings)


# ── tools ───────────────────────────────────────────────────────────────────

def _move_node(spec, p):
    nid = p.get("id")
    pos = p.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) != 2:
        raise GraphToolRejected("pos must be [x, y]")
    x, y = _num(pos[0], "pos[0]"), _num(pos[1], "pos[1]")
    out = copy.deepcopy(spec)
    n = _node(out, nid)
    old = list(n["pos"])
    if abs(old[0] - x) < 1e-12 and abs(old[1] - y) < 1e-12:
        raise GraphToolRejected("no-op: node is already at pos")
    poly = SPoly(out["boundary"])
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not poly.covers(SPoint(x, y)):
        raise GraphToolRejected(f"pos [{x:.6g}, {y:.6g}] is outside the boundary")
    n["pos"] = [x, y]
    return _finish(spec, out, [{"kind": "node_pos", "id": n["id"], "from": old, "to": [x, y]}])


def _set_t(spec, p):
    wid = p.get("wall")
    t = _num(p.get("t"), "t")
    out = copy.deepcopy(spec)
    _e, w = _find_wall(out, wid)
    if w.get("t") is None:
        raise GraphToolRejected(f"wall {wid} is degenerate (t is null)")
    lo, hi = t_bounds(w)
    if not (lo - T_TOL <= t <= hi + T_TOL):
        raise GraphToolRejected(f"t {t:.6g} outside [{lo:.4g}, {hi:.4g}]")
    if abs(float(w["t"]) - t) < 1e-12:
        raise GraphToolRejected("no-op: wall already has this t")
    old = float(w["t"])
    w["t"] = t
    return _finish(spec, out, [{"kind": "wall_t", "wall": wid, "from": old, "to": t}])


T_TOL = 1e-6


def t_bounds(w):
    """(lo, hi) of t for one wall: T_MIN..T_MAX, widened to the wall's current t when the retrieved
    plan put it outside. Such a wall can move back towards the range and never further out."""
    t = w.get("t")
    if t is None:
        return T_MIN, T_MAX
    return min(T_MIN, float(t)), max(T_MAX, float(t))


def _wall_t_range(spec, e, w, pos):
    """Coordinate range (Spec units) one wall can take with t in t_bounds; None when the
    node gap is zero."""
    a = _ai(w["axis"])
    pu, pv = pos[str(e["u"])][a], pos[str(e["v"])][a]
    if abs(pv - pu) < 1e-12:
        return None
    lo, hi = t_bounds(w)
    c0, c1 = pu + lo * (pv - pu), pu + hi * (pv - pu)
    return min(c0, c1), max(c0, c1)


def line_ranges(spec):
    """{line id: {axis, fixed, walls, coord, lo, hi}} in Spec units for lines that have a
    non-degenerate wall. lo..hi = intersection over the walls of their t_bounds range
    (lo > hi: empty). coord = coordinate of the first wall now."""
    pos = _pos_map(spec)
    out = {}
    for e, w in _all_walls(spec):
        if w.get("t") is None or not w.get("line"):
            continue
        rng = _wall_t_range(spec, e, w, pos)
        if rng is None:
            continue
        d = out.setdefault(w["line"], {"axis": w["axis"], "fixed": False, "walls": [],
                                       "coord": wall_coordinate(spec, e, w, pos),
                                       "lo": -math.inf, "hi": math.inf})
        d["fixed"] = d["fixed"] or bool(w.get("fixed"))
        d["walls"].append(w.get("id"))
        d["lo"], d["hi"] = max(d["lo"], rng[0]), min(d["hi"], rng[1])
    return out


def _set_line(spec, p):
    line = p.get("line")
    coord_m = _num(p.get("coord_m"), "coord_m")
    out = copy.deepcopy(spec)
    all_on_line = [(e, w) for e, w in _all_walls(out) if w.get("line") == line]
    free = next((l for l in out.get("extra_lines") or [] if str(l["id"]) == str(line)), None)
    if not all_on_line and free is not None:
        return _set_free_line(spec, out, free, coord_m)
    if not all_on_line:
        raise GraphToolRejected(f"unknown line {line!r}")
    if any(w.get("fixed") for _e, w in all_on_line):
        raise GraphToolRejected(f"line {line} is fixed")
    walls = [(e, w) for e, w in all_on_line if w.get("t") is not None]
    if not walls:
        raise GraphToolRejected(f"line {line} has no non-degenerate wall")
    coord = coord_m / (_mm_per_unit(out) / 1000.0)
    pos = _pos_map(out)
    new_t = {}
    for e, w in walls:
        a = _ai(w["axis"])
        pu, pv = pos[str(e["u"])][a], pos[str(e["v"])][a]
        if abs(pv - pu) < 1e-12:
            raise GraphToolRejected(f"wall {w['id']} has no node gap on its axis")
        t = (coord - pu) / (pv - pu)
        lo, hi = t_bounds(w)
        if not (lo - T_TOL <= t <= hi + T_TOL):
            raise GraphToolRejected(f"line {line} at {coord_m:.4g} m puts wall {w['id']} at t "
                                    f"{t:.4g}, outside [{lo:.4g}, {hi:.4g}]")
        new_t[w["id"]] = t
    changes = []
    for e, w in walls:
        old = float(w["t"])
        if abs(old - new_t[w["id"]]) >= 1e-9:
            changes.append({"kind": "wall_t", "wall": w["id"], "from": old, "to": new_t[w["id"]]})
            w["t"] = new_t[w["id"]]
    if not changes:
        raise GraphToolRejected("no-op: line is already at this coordinate")
    return _finish(spec, out, changes)


def free_line_ranges(spec):
    """{line id: {axis, coord, lo, hi}} of the free lines (spec["extra_lines"]), Spec units. lo..hi
    = between the neighbouring lines of the grid, less FREE_LINE_MARGIN_M, so cell names and
    ownership stay valid."""
    from packages.floorplan_core.realise_relative import line_coordinates
    m = FREE_LINE_MARGIN_M / (_mm_per_unit(spec) / 1000.0)
    ext = _extent(spec)
    lc = line_coordinates(spec)
    out = {}
    for l in spec.get("extra_lines") or []:
        a = l["axis"]
        cs = sorted(set(lc[a]) | set(ext[a]))
        c = float(l["coord"])
        below = max([v for v in cs if v < c - 1e-9] or [ext[a][0]])
        above = min([v for v in cs if v > c + 1e-9] or [ext[a][1]])
        out[str(l["id"])] = {"axis": a, "coord": c, "lo": below + m, "hi": above - m}
    return out


def _set_free_line(spec, out, free, coord_m):
    coord = coord_m / (_mm_per_unit(out) / 1000.0)
    rg = free_line_ranges(out)[str(free["id"])]
    if not (rg["lo"] - 1e-9 <= coord <= rg["hi"] + 1e-9):
        k = _mm_per_unit(out) / 1000.0
        raise GraphToolRejected(f"free line {free['id']} at {coord_m:.4g} m is outside "
                                f"{rg['lo'] * k:.3f} to {rg['hi'] * k:.3f} m (it stays {FREE_LINE_MARGIN_M} m "
                                f"from the neighbouring lines)")
    old = float(free["coord"])
    if abs(old - coord) < 1e-9:
        raise GraphToolRejected("no-op: line is already at this coordinate")
    free["coord"] = coord
    return _finish(spec, out, [{"kind": "free_line_coord", "line": free["id"], "from": old, "to": coord}])


def _room_members(spec, node):
    rid = node.get("room_id", node["id"])
    return [n for n in spec.get("nodes") or [] if n.get("room_id", n["id"]) == rid]


def _room_label_node(members):
    return next((n for n in members if (n.get("kind") or "whole") in ("whole", "primary")), None)


def _swap_rooms(spec, p):
    """Swap the labels of two rooms (decision 2026-11-19; replaces swap_nodes).
    a and b are any node ids; each resolves to its room (node room_id; a whole node is its own
    room). The room label is the label of its primary (or whole) node. Every member of kind
    whole, primary or nook takes the other room's label; hallway arms (circ) and storage (stor)
    keep theirs. Ids, positions, kind, room_id, adjacencies (walls, t, line, coord, fixed),
    boundary_demands and entry_room stay with the nodes. The label-derived demands (min_edge,
    min_area, aspect_max, max_short) are recomputed for the new label with spec.label_demands;
    a primary keeps its area share of the label minimum, a nook takes none, area_frac stays with
    the node. The relative realiser has no area solve, so the demands change only what the
    sensors judge.
    A private label (moves.PRIVATE_FOR_OPEN) landing on a room turns every open edge between a
    member of that room and a node outside it into a door; run_steps checks each such door
    against the 1.0 m door rule after realisation. Warning entry_private:<room> when the entry
    room becomes private. Rejected: unknown node, same room, same room label."""
    from packages.floorplan_core.moves import PRIVATE_FOR_OPEN
    from packages.floorplan_core.room_norms import MINIMUM_SIZES
    from packages.floorplan_core.spec import label_demands
    out = copy.deepcopy(spec)
    na, nb = _node(out, p.get("a")), _node(out, p.get("b"))
    ma, mb = _room_members(out, na), _room_members(out, nb)
    ra, rb = na.get("room_id", na["id"]), nb.get("room_id", nb["id"])
    if ra == rb:
        raise GraphToolRejected("a and b are in the same room")
    pa, pb = _room_label_node(ma), _room_label_node(mb)
    if pa is None or pb is None:
        raise GraphToolRejected("a room has no primary or whole node")
    la, lb = pa.get("label"), pb.get("label")
    if _node_label(pa) == _node_label(pb):
        raise GraphToolRejected("no-op: both rooms have the same label")
    dem = out.get("demands") or {}
    changes = []
    for members, old, new in ((ma, la, lb), (mb, lb, la)):
        old_area = (MINIMUM_SIZES.get(_node_label({"label": old})) or {}).get("area") or 0.0
        for n in members:
            kind = n.get("kind") or "whole"
            if kind not in ("whole", "primary", "nook"):
                continue
            key = str(n["id"]) if str(n["id"]) in dem else n["id"]
            d = dem.get(key)
            if d is not None:
                share = 1.0
                if kind == "primary" and old_area and d.get("min_area") is not None:
                    share = d["min_area"] / old_area
                nd = label_demands(_node_label({"label": new}))
                if kind == "primary":
                    nd["min_area"] *= share
                elif kind == "nook":
                    nd["min_edge"] = nd["min_area"] = 0.0
                d.pop("max_short", None)
                d.update(nd)
            changes.append({"kind": "node_label", "id": n["id"], "from": n.get("label"), "to": new})
            n["label"] = new
    private_rooms = [r for r, lab in ((ra, lb), (rb, la))
                     if _node_label({"label": lab}) in PRIVATE_FOR_OPEN]
    room_of = {str(n["id"]): n.get("room_id", n["id"]) for n in out.get("nodes") or []}
    # A bathroom never gives a balcony access (Camilo 2026-11-25): a door or open edge between a
    # swapped room and a bathroom/balcony partner becomes a wall.
    room_label = {}
    for n in out.get("nodes") or []:
        if (n.get("kind") or "whole") in ("whole", "primary"):
            room_label[n.get("room_id", n["id"])] = _node_label(n)
    for e in out.get("adjacencies") or []:
        if e.get("connection") not in (1, 2):
            continue
        ru, rv = room_of.get(str(e["u"])), room_of.get(str(e["v"]))
        if ru != rv and (ru in (ra, rb) or rv in (ra, rb)) \
                and {room_label.get(ru), room_label.get(rv)} == {"bathroom", "balcony"}:
            was = "open" if e["connection"] == 2 else "door"
            e["connection"] = 0
            e.pop("separation", None)
            changes.append({"kind": "connection", "u": e["u"], "v": e["v"], "from": was, "to": "wall"})
    for e in out.get("adjacencies") or []:
        if e.get("connection") != 2:
            continue
        ru, rv = room_of.get(str(e["u"])), room_of.get(str(e["v"]))
        if ru != rv and (ru in private_rooms or rv in private_rooms):
            e["connection"] = 1
            e.pop("separation", None)
            changes.append({"kind": "connection", "u": e["u"], "v": e["v"],
                            "from": "open", "to": "door"})
    res = _finish(spec, out, changes)
    entry = out.get("entry_room")
    if entry is not None:
        er = room_of.get(str(entry))
        if er in private_rooms:
            was = la if er == ra else lb
            if _node_label({"label": was}) not in PRIVATE_FOR_OPEN:
                res.warnings.append(f"entry_private:{er}")
    return res


def _pair_index(spec):
    hi = -1
    for _e, w in _all_walls(spec):
        m = re.match(r"^p(\d+)w\d+$", str(w.get("id") or ""))
        if m:
            hi = max(hi, int(m.group(1)))
    return hi + 1


def _new_line_id(spec, axis):
    hi = -1
    for _e, w in _all_walls(spec):
        m = re.match(rf"^{axis}(\d+)$", str(w.get("line") or ""))
        if w["axis"] == axis and m:
            hi = max(hi, int(m.group(1)))
    return f"{axis}{hi + 1}"


def _set_adjacency(spec, p):
    present = p.get("present")
    if not isinstance(present, bool):
        raise GraphToolRejected("present must be true or false")
    axis = p.get("axis")
    if axis is not None and axis not in ("x", "y"):
        raise GraphToolRejected(f"axis must be 'x' or 'y', got {axis!r}")
    out = copy.deepcopy(spec)
    nu, nv = _node(out, p.get("u")), _node(out, p.get("v"))
    u, v = nu["id"], nv["id"]
    if str(u) == str(v):
        raise GraphToolRejected("u and v are the same node")
    pair = frozenset((str(u), str(v)))
    existing = [e for e in out.get("adjacencies") or []
                if frozenset((str(e["u"]), str(e["v"]))) == pair]
    if present:
        if existing:
            raise GraphToolRejected(f"adjacency {u}-{v} exists; adding to it is not allowed")
        ext = _extent(out)
        a_axis = axis
        if a_axis is None:
            dx = abs(nv["pos"][0] - nu["pos"][0])
            dy = abs(nv["pos"][1] - nu["pos"][1])
            a_axis = "x" if dx > dy else "y"
        ai = _ai(a_axis)
        coord = nu["pos"][ai] + 0.5 * (nv["pos"][ai] - nu["pos"][ai])
        lo, hi = ext[a_axis]
        radius = CLUSTER_FRAC * max(hi - lo, 1e-9)
        cands = sorted((abs(c - coord), line) for (ax, line), c in line_positions(out).items()
                       if ax == a_axis and abs(c - coord) <= radius)
        line = cands[0][1] if cands else _new_line_id(out, a_axis)
        wid = f"p{_pair_index(out)}w0"
        wall = {"id": wid, "axis": a_axis, "t": 0.5, "line": line,
                "coord": float(coord), "fixed": False}
        out.setdefault("adjacencies", []).append(
            {"u": u, "v": v, "connection": 0, "walls": [wall]})
        ch = [{"kind": "adjacency_added", "u": u, "v": v, "wall": wid, "axis": a_axis,
               "line": line, "line_new": not cands, "coord": float(coord)}]
        return _finish(spec, out, ch, new_walls=[wid])
    if not existing:
        raise GraphToolRejected(f"no adjacency {u}-{v} to remove")
    entry = out.get("entry_room")
    if entry is not None:
        left = [e for e in out["adjacencies"] if e not in existing
                and str(entry) in (str(e["u"]), str(e["v"]))]
        if str(entry) in (str(u), str(v)) and not left:
            raise GraphToolRejected(f"entry room {entry} would have no adjacency")
    removed = [w.get("id") for e in existing for w in e.get("walls") or []]
    out["adjacencies"] = [e for e in out["adjacencies"] if e not in existing]
    return _finish(spec, out, [{"kind": "adjacency_removed", "u": u, "v": v, "walls": removed}])


_CONN_TYPES = {"wall": 0, "door": 1, "open": 2}
_COMMON_OPEN = {"kitchen", "living", "dining"}


def _node_label(n):
    from packages.floorplan_core.topo_signature import _label
    return _label({"label": n.get("label")})


def _set_connection(spec, p):
    """Set the connection of an existing adjacency to wall, door or open (2026-11-19).
    Rejected: type not wall|door|open, u = v, pair not in the Spec adjacencies, no-op,
    open when either room is private (moves.PRIVATE_FOR_OPEN). The shared wall length is
    checked after realisation by run_steps (`connection_wall_problem`)."""
    from packages.floorplan_core.moves import PRIVATE_FOR_OPEN
    ctype = p.get("type")
    if ctype not in _CONN_TYPES:
        raise GraphToolRejected(f"type must be wall, door or open, got {ctype!r}")
    out = copy.deepcopy(spec)
    nu, nv = _node(out, p.get("u")), _node(out, p.get("v"))
    u, v = nu["id"], nv["id"]
    if str(u) == str(v):
        raise GraphToolRejected("u and v are the same node")
    pair = frozenset((str(u), str(v)))
    edge = next((e for e in out.get("adjacencies") or []
                 if frozenset((str(e["u"]), str(e["v"]))) == pair), None)
    if edge is None:
        raise GraphToolRejected(f"no adjacency {u}-{v} in the Spec")
    old = {v_: k for k, v_ in _CONN_TYPES.items()}.get(edge.get("connection", 0), "wall")
    if old == ctype:
        raise GraphToolRejected(f"no-op: {u}-{v} is already {ctype}")
    if ctype == "open" and (_node_label(nu) in PRIVATE_FOR_OPEN or _node_label(nv) in PRIVATE_FOR_OPEN):
        raise GraphToolRejected("a private room cannot be opened")
    edge["connection"] = _CONN_TYPES[ctype]
    edge.pop("separation", None)
    return _finish(spec, out, [{"kind": "connection", "u": u, "v": v, "from": old, "to": ctype}])


def _assign_cell(spec, p):
    """Give one grid cell to another node (Camilo 2026-11-24). Stored in spec["cell_overrides"];
    the relative realiser applies it after the automatic assignment. Rejected: unknown cell or
    node, no-op, a cell that holds a node, a cell that shares no edge with a cell of the receiver,
    a donor whose cells would no longer be connected."""
    from packages.floorplan_core.realise_relative import cell_table
    out = copy.deepcopy(spec)
    to = str(_node(out, p.get("to"))["id"])
    cells = cell_table(out)
    cid = p.get("cell")
    if cid not in cells:
        raise GraphToolRejected(f"unknown cell {cid!r}")
    c = cells[cid]
    donor = c["owner"]
    if donor == to:
        raise GraphToolRejected(f"no-op: {cid} already belongs to {to}")
    if c["has_node"]:
        raise GraphToolRejected(f"{cid} holds a node")
    if to not in c["touches"]:
        raise GraphToolRejected(f"{cid} does not touch {to}")
    left = {(d["i"], d["j"]) for d in cells.values() if d["owner"] == donor} - {(c["i"], c["j"])}
    if left:
        todo, seen = [next(iter(left))], set()
        while todo:
            i, j = todo.pop()
            if (i, j) in seen:
                continue
            seen.add((i, j))
            todo += [q for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if q in left]
        if seen != left:
            raise GraphToolRejected(f"{donor} would be split")
    ovs = [o for o in out.get("cell_overrides") or [] if o["cell"] != cid]
    out["cell_overrides"] = ovs + [{"cell": cid, "to": to}]
    return _finish(spec, out, [{"kind": "cell", "cell": cid, "from": donor, "to": to}])


# ── move_node_to_cell, split_cell (T2-T4, 2026-11-26) ────────────────────────

FREE_LINE_MARGIN_M = 0.3      # a free line stays this far from its neighbouring lines (set_line)
SPLIT_MIN_SIDE_M = 0.9        # split_cell: distance of the new line from both sides of the cell


def _grid_owner(cells):
    """{(i, j): owner} from a cell table."""
    return {(c["i"], c["j"]): c["owner"] for c in cells.values()}


def _connected(owner, who, drop=()):
    """True when the cells of `who` (less `drop`) form one edge-connected set."""
    left = {k for k, o in owner.items() if o == who} - set(drop)
    if not left:
        return True
    todo, seen = [next(iter(left))], set()
    while todo:
        i, j = todo.pop()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        todo += [q for q in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if q in left]
    return seen == left


def _contacts(owner):
    """{frozenset(owner a, owner b)} of rooms with an edge-adjacent pair of cells."""
    out = set()
    for (i, j), o in owner.items():
        if o is None:
            continue
        for q in ((i + 1, j), (i, j + 1)):
            p = owner.get(q)
            if p is not None and p != o:
                out.add(frozenset((str(o), str(p))))
    return out


def _rebuild_after_cells(before, out, owner_of_box, changes):
    """Common tail of move_node_to_cell and split_cell. `out` carries the new node positions and
    extra_lines; `owner_of_box(cx, cy)` -> owner of the point under the new ownership.
    1. Every line that has a wall keeps its coordinate: each wall gets coord = the line's
       coordinate and its t is recomputed for the new node positions (t null when the node gap is
       degenerate). A line left without a wall becomes a free line (extra_lines).
    2. Adjacencies are rebuilt from contact: existing ones that still touch stay as they are, the
       others go, new contacts start as walls.
    3. Ownership is pinned: spec["cell_overrides"] names every cell."""
    from packages.floorplan_core.realise_relative import grid_cells, tagged_lines
    m_old = tagged_lines(before)
    tmp = copy.deepcopy(before)                      # the grid the lines had before: contacts from it
    tmp["extra_lines"] = copy.deepcopy(out.get("extra_lines") or [])
    owner = {}
    for c in grid_cells(tmp).values():
        x0, y0, x1, y1 = c["box"]
        owner[(c["i"], c["j"])] = owner_of_box((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    # adjacencies
    touch = _contacts(owner)
    keep, seen = [], set()
    for e in out.get("adjacencies") or []:
        pair = frozenset((str(e["u"]), str(e["v"])))
        if pair in touch:
            keep.append(e)
            seen.add(pair)
        else:
            changes.append({"kind": "adjacency_removed", "u": e["u"], "v": e["v"]})
    ids = {str(n["id"]): n["id"] for n in out["nodes"]}
    for pair in sorted(tuple(sorted(p)) for p in touch - seen):
        u, v = ids.get(pair[0]), ids.get(pair[1])
        if u is None or v is None:
            continue
        keep.append({"u": u, "v": v, "connection": 0, "walls": []})
        changes.append({"kind": "adjacency_added", "u": u, "v": v, "connection": "wall"})
    out["adjacencies"] = keep
    # lines
    pos = _pos_map(out)
    ext = _extent(out)
    have_walls = {(w["axis"], str(w["line"])) for _e, w in _all_walls(out)}
    free_ids = {(l["axis"], str(l["id"])) for l in out.get("extra_lines") or []}
    for axis, lines in m_old.items():
        for coord, lid in lines:
            if (axis, lid) in free_ids:
                continue
            if (axis, lid) not in have_walls:
                out.setdefault("extra_lines", []).append({"id": lid, "axis": axis, "coord": float(coord)})
                changes.append({"kind": "free_line", "line": lid, "axis": axis, "coord": float(coord)})
    keepl = {(a, lid): c for a, ls in m_old.items() for c, lid in ls}
    for e, w in _all_walls(out):
        key = (w["axis"], str(w["line"]))
        if key not in keepl or key in free_ids:
            continue
        coord = keepl[key]
        w["coord"] = float(coord)
        if w.get("t") is None:
            continue
        a = _ai(w["axis"])
        pu, pv = pos[str(e["u"])][a], pos[str(e["v"])][a]
        lo, hi = ext[w["axis"]]
        if abs(pv - pu) < DEGENERATE_FRAC * max(hi - lo, 1e-9):
            w["t"] = None
        else:
            w["t"] = (coord - pu) / (pv - pu)
    pins = []                                        # ownership pinned on the final grid
    for cid, c in grid_cells(out).items():
        x0, y0, x1, y1 = c["box"]
        o = owner_of_box((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        holds = any(x0 <= q[0] < x1 and y0 <= q[1] < y1 for q in pos.values())
        if o is not None and not holds:              # a cell with a node keeps its node's owner
            pins.append({"cell": cid, "to": o})
    out["cell_overrides"] = pins
    return owner


def _move_node_to_cell(spec, p):
    """Move a node to a grid cell that holds no node (T3, 2026-11-26). The node goes to the
    cell centre and its room owns that cell and nothing else; its other cells (the freed cells) go
    to an edge-adjacent room: `freed_to` (node id), else the smallest room under its minimum area,
    else the room with the longest shared edge. Lines keep their coordinates (a line left without a
    wall becomes a free line, spec["extra_lines"]); adjacencies are rebuilt from contact (kept when
    still touching, new contacts are walls); ownership is pinned. A cell the node's room already
    owns is allowed: the room keeps that cell and frees the rest. Rejected: unknown node or cell,
    the entry room, a room of several nodes, a cell that holds a node, a donor that would be split, a freed_to room that touches no freed cell."""
    from packages.floorplan_core.realise_relative import cell_table
    nid, cid, freed_to = p.get("node"), p.get("cell"), p.get("freed_to")
    out = copy.deepcopy(spec)
    node = _node(out, nid)
    me = str(node["id"])
    entry = out.get("entry_room")
    if entry is not None:
        en = _node(out, entry)
        if en.get("room_id", en["id"]) == node.get("room_id", node["id"]):
            raise GraphToolRejected(f"{me} is in the entry room; not movable")
    if len(_room_members(out, node)) > 1:
        raise GraphToolRejected(f"{me} is in a room of several nodes; not movable")
    cells = cell_table(out)
    if cid not in cells:
        raise GraphToolRejected(f"unknown cell {cid!r}")
    c = cells[cid]
    donor = c["owner"]
    if c["has_node"]:
        raise GraphToolRejected(f"{cid} holds a node")
    owner = _grid_owner(cells)
    tij = (c["i"], c["j"])
    if donor is not None and not _connected(owner, donor, drop=[tij]):
        raise GraphToolRejected(f"{donor} would be split")
    freed = {k for k, o in owner.items() if o == me}
    owner[tij] = me
    freed.discard(tij)
    for k in freed:
        owner[k] = None                                   # open until given away
    nbrs = lambda k: [q for q in ((k[0] + 1, k[1]), (k[0] - 1, k[1]), (k[0], k[1] + 1), (k[0], k[1] - 1))
                      if q in owner]
    by_ij = {(d["i"], d["j"]): d for d in cells.values()}

    def edge_len(a, b):
        da, db = by_ij[a], by_ij[b]
        return da["size"][1] if a[0] != b[0] else da["size"][0]

    def shared(who):                                        # shared edge of the freed cells with `who`
        return sum(edge_len(k, q) for k in freed for q in nbrs(k) if owner[q] == who)
    cands = sorted({owner[q] for k in freed for q in nbrs(k) if owner[q] not in (None, me)})
    if freed and not cands:
        raise GraphToolRejected("the freed cells touch no other room")
    if freed:
        if freed_to is not None:
            freed_to = str(_node(out, freed_to)["id"])
            if freed_to not in cands:
                raise GraphToolRejected(f"{freed_to} touches no freed cell of {me}")
            recv = freed_to
        else:
            m_per = _mm_per_unit(out) / 1000.0
            dem = out.get("demands") or {}
            failing = []
            for r in cands:
                md = (dem.get(r) or dem.get(next((n["id"] for n in out["nodes"] if str(n["id"]) == r), r)) or {}).get("min_area")
                a = sum(d["size"][0] * d["size"][1] for k, d in by_ij.items() if owner.get(k) == r) * m_per * m_per
                if md is not None and a < md / 1e6 - 1e-9:
                    failing.append((a, r))
            recv = min(failing)[1] if failing else max(cands, key=lambda r: (shared(r), r))
        todo = set(freed)
        grew = True
        while todo and grew:                               # grow from the receiver through the freed cells
            grew = False
            for k in sorted(todo):
                if any(owner[q] == recv for q in nbrs(k)):
                    owner[k] = recv
                    todo.discard(k)
                    grew = True
        for k in sorted(todo):                             # cells cut off from the receiver
            best = max((o for o in {owner[q] for q in nbrs(k)} if o not in (None, me)),
                       key=lambda o: (sum(edge_len(k, q) for q in nbrs(k) if owner[q] == o), o), default=me)
            owner[k] = best
    for k in [k for k, o in owner.items() if o is None]:
        owner[k] = me
    box = c["box"]
    new_pos = [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
    old = list(node["pos"])
    node["pos"] = new_pos
    changes = [{"kind": "node_pos", "id": node["id"], "from": old, "to": new_pos},
               {"kind": "cell", "cell": cid, "from": donor, "to": me}]
    id_of_ij = {(d["i"], d["j"]): k for k, d in cells.items()}
    was = _grid_owner(cells)
    for k, o in sorted(owner.items()):
        if k != tij and was.get(k) != o:
            changes.append({"kind": "cell", "cell": id_of_ij[k], "from": was.get(k), "to": o})
    owner_of = _owner_lookup(cells, owner)
    _rebuild_after_cells(spec, out, owner_of, changes)
    return _finish(spec, out, changes)


def _owner_lookup(cells, owner):
    boxes = [(c["box"], owner[(c["i"], c["j"])]) for c in cells.values()]

    def f(x, y):
        for (x0, y0, x1, y1), o in boxes:
            if x0 < x < x1 and y0 < y < y1:
                return o
        return None
    return f


def _split_cell(spec, p):
    """Cut the plan with a new free line through a cell (T4, 2026-11-26): axis "x" is a vertical
    line at x = at_m metres, "y" a horizontal one at y = at_m. The line must stay SPLIT_MIN_SIDE_M
    (0.9 m) from both sides of the cell and crosses the whole plan; every cell it crosses splits in
    two and each half keeps its owner. `to` (node id) gives the half of the named cell that holds no
    node to a room that touches it. Lines, nodes stay; ownership is pinned. Rejected: unknown cell,
    bad axis, a line closer than 0.9 m to a side, `to` on a cell without a node, `to` that touches
    no half or is the owner, an owner that would be split."""
    from packages.floorplan_core.realise_relative import cell_table
    axis, cid, to = p.get("axis"), p.get("cell"), p.get("to")
    if axis not in ("x", "y"):
        raise GraphToolRejected(f"axis must be 'x' or 'y', got {axis!r}")
    at_m = _num(p.get("at_m"), "at_m")
    out = copy.deepcopy(spec)
    cells = cell_table(out)
    if cid not in cells:
        raise GraphToolRejected(f"unknown cell {cid!r}")
    c = cells[cid]
    m_per = _mm_per_unit(out) / 1000.0
    ai = _ai(axis)
    lo, hi = c["box"][ai] * m_per, c["box"][ai + 2] * m_per
    if at_m < lo + SPLIT_MIN_SIDE_M - 1e-9 or at_m > hi - SPLIT_MIN_SIDE_M + 1e-9:
        raise GraphToolRejected(f"at_m {at_m:g} is closer than {SPLIT_MIN_SIDE_M} m to a side of {cid} "
                                f"({lo:.2f} to {hi:.2f} m on {axis})")
    coord = at_m / m_per
    owner_c = c["owner"]
    pos = _pos_map(out)
    holder = next((nid for nid, q in pos.items()
                   if c["box"][0] <= q[0] < c["box"][2] and c["box"][1] <= q[1] < c["box"][3]), None)
    if to is not None:
        to = str(_node(out, to)["id"])
        if holder is None:
            raise GraphToolRejected(f"{cid} holds no node: split it, then give a half with assign_cell")
        if to == owner_c:
            raise GraphToolRejected(f"no-op: {cid} already belongs to {to}")
    out.setdefault("extra_lines", []).append({"id": _new_free_line_id(out, axis), "axis": axis, "coord": coord})
    new_id = out["extra_lines"][-1]["id"]
    boxes = [(d["box"], d["owner"]) for d in cells.values()]

    def pre_owner(x, y):
        for (x0, y0, x1, y1), o in boxes:
            if x0 < x < x1 and y0 < y < y1:
                return o
        return None
    half = {}
    if to is not None:
        px = pos[holder][ai]
        c0, c1 = c["box"][ai], c["box"][ai + 2]
        node_low = px < coord
        free_half = (coord, c1) if node_low else (c0, coord)       # span of the half without the node

        def is_free_half(x, y):
            b = c["box"]
            v = (x, y)[ai]
            return b[0] < x < b[2] and b[1] < y < b[3] and free_half[0] < v < free_half[1]
        # receiver must touch the free half
        bx = list(c["box"])
        bx[ai], bx[ai + 2] = free_half
        touching = set()
        for (x0, y0, x1, y1), o in boxes:
            if o in (None, owner_c):
                continue
            ox = min(bx[2], x1) - max(bx[0], x0)
            oy = min(bx[3], y1) - max(bx[1], y0)
            if (abs(ox) < 1e-9 and oy > 1e-9) or (abs(oy) < 1e-9 and ox > 1e-9) or (ox > 1e-9 and oy > 1e-9):
                touching.add(o)
        if to not in touching:
            raise GraphToolRejected(f"{to} does not touch the half of {cid} without a node")
        # the owner keeps one connected region: its cells less the free half, with the node half kept
        node_half_box = list(c["box"])
        node_half_box[ai], node_half_box[ai + 2] = (c0, coord) if node_low else (coord, c1)
        left = [b for b, o in boxes if o == owner_c and b != c["box"]] + [tuple(node_half_box)]
        from shapely.geometry import box as _sbox
        from shapely.ops import unary_union
        if unary_union([_sbox(*b) for b in left]).geom_type != "Polygon":
            raise GraphToolRejected(f"{owner_c} would be split")

    def owner_of(x, y):
        if to is not None and is_free_half(x, y):
            return to
        return pre_owner(x, y)
    changes = [{"kind": "free_line", "line": new_id, "axis": axis, "coord": coord}]
    if to is not None:
        changes.append({"kind": "cell_half", "cell": cid, "from": owner_c, "to": to})
    _rebuild_after_cells(spec, out, owner_of, changes)
    return _finish(spec, out, changes)


def _new_free_line_id(spec, axis):
    hi = -1
    used = [str(w.get("line")) for _e, w in _all_walls(spec)] + [str(l["id"]) for l in spec.get("extra_lines") or []]
    for lid in used:
        m = re.match(rf"^{axis}(\d+)$", lid)
        if m:
            hi = max(hi, int(m.group(1)))
    return f"{axis}{hi + 1}"


def _entrance_edge(spec):
    """(edge index, a, b, length in m, lo_m, hi_m) of the facing_corridor boundary edge. lo_m and hi_m
    bound the door centre along the edge (distance from the first vertex): half the entrance door
    plus its jamb from each end (the rule derive_doors uses). None without such an edge."""
    from packages.floorplan_core.doors import DEFAULTS
    et = spec.get("edge_types") or []
    b = spec.get("boundary") or []
    i = next((k for k, t in enumerate(et) if t == "facing_corridor"), None)
    if i is None or len(b) < 3:
        return None
    a, c = b[i], b[(i + 1) % len(b)]
    m_per = _mm_per_unit(spec) / 1000.0
    L = math.hypot(c[0] - a[0], c[1] - a[1]) * m_per
    half = (DEFAULTS["entrance_door_mm"] / 2.0 + DEFAULTS["door_jamb_mm"]) / 1000.0
    return i, a, c, L, half, L - half


def entrance_at_m(spec):
    """Distance (m) of the entrance point from the first vertex of its facing_corridor edge, or None
    when the entrance is not on that edge (within 1 cm)."""
    ee = _entrance_edge(spec)
    ent = spec.get("entrance")
    if ee is None or not ent or len(ent) < 2:
        return None
    _, a, c, L, _, _ = ee
    m_per = _mm_per_unit(spec) / 1000.0
    px, py = (ent[0] + ent[-2]) / 2.0, (ent[1] + ent[-1]) / 2.0
    dx, dy = c[0] - a[0], c[1] - a[1]
    n2 = dx * dx + dy * dy
    if n2 == 0:
        return None
    t = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / n2))
    if math.hypot(px - (a[0] + t * dx), py - (a[1] + t * dy)) * m_per > 0.01:
        return None
    return t * L


def _slide_entrance(spec, p):
    """Move the entrance along its facing_corridor edge to `at_m` metres from the edge's first
    vertex (the door centre). The door and its jambs stay on the edge: at_m in [lo, hi] as `observe`
    gives under entrance. Rejected: no facing_corridor edge, entrance not on it, at_m outside the
    range, no change. After realisation run_steps rejects a slide that lands in a private room and
    sets entry_room to the room the door opens into."""
    at = _num(p.get("at_m"), "at_m")
    ee = _entrance_edge(spec)
    if ee is None:
        raise GraphToolRejected("the unit has no facing_corridor edge")
    i, a, c, L, lo, hi = ee
    cur = entrance_at_m(spec)
    if cur is None:
        raise GraphToolRejected("the entrance is not on the facing_corridor edge")
    if at < lo - 1e-9 or at > hi + 1e-9:
        raise GraphToolRejected(f"at_m {at:g} is outside {lo:.2f} to {hi:.2f} m: the door and its jambs "
                                f"must stay on the corridor edge (edge {i}, {L:.2f} m long)")
    if abs(at - cur) < 0.001:
        raise GraphToolRejected(f"no-op: the entrance is already at {cur:.3f} m")
    out = copy.deepcopy(spec)
    t = at / L
    x, y = a[0] + t * (c[0] - a[0]), a[1] + t * (c[1] - a[1])
    out["entrance"] = [x, y, x, y]
    return _finish(spec, out, [{"kind": "entrance", "edge": i, "from_at_m": round(cur, 4), "at_m": at}])


ABSORB_TARGETS = ("living", "dining")


def _rename_node(spec, old, new):
    """Rename a node id everywhere the Spec uses it (edit in place)."""
    old, new = str(old), str(new)
    for n in spec.get("nodes") or []:
        if str(n["id"]) == old:
            n["id"] = new
    for e in spec.get("adjacencies") or []:
        for k in ("u", "v"):
            if str(e.get(k)) == old:
                e[k] = new
    for key in ("demands", "boundary_demands"):
        d = spec.get(key) or {}
        for k in [k for k in d if str(k) == old]:
            d[new] = d.pop(k)
    if str(spec.get("entry_room")) == old:
        spec["entry_room"] = new
    spec["precedence"] = [[new if str(x) == old else x for x in pr] for pr in spec.get("precedence") or []]
    for o in spec.get("cell_overrides") or []:
        if str(o.get("to")) == old:
            o["to"] = new


def absorb_targets(spec, hall):
    """Nodes a hallway node is open (connection 2) to that are living or dining of kind whole,
    primary or nook, living first. -> [node id]."""
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    h = str(hall)
    out = []
    for e in spec.get("adjacencies") or []:
        if e.get("connection") != 2 or h not in (str(e["u"]), str(e["v"])):
            continue
        o = str(e["v"]) if str(e["u"]) == h else str(e["u"])
        n = nodes.get(o)
        if n is not None and _node_label(n) in ABSORB_TARGETS and (n.get("kind") or "whole") in ("whole", "primary", "nook"):
            out.append(o)
    return sorted(set(out), key=lambda o: (ABSORB_TARGETS.index(_node_label(nodes[o])), o))


def _absorb_hall(spec, p):
    """A hallway node open (connection 2) to a living or dining room joins that room (2026-11-25):
    its label becomes the room's label (living first), its kind nook, and its id moves into the
    room's group (`<room>/nook<k>`) so the group, the sensors and swap_rooms treat it as part of the
    room. Edges and their connections stay, the open edge too. A whole target node `r_1` becomes
    `r_1/primary` (kind primary) so that a group exists. Demands of the part: label demands with no
    minimum edge or area, as a nook. Rejected: unknown node, not a hallway, no open edge to a living
    or dining room. run_steps also rejects the step when access_typed passed and now fails."""
    from packages.floorplan_core.spec import label_demands
    hid = str(p.get("hall"))
    out = copy.deepcopy(spec)
    hall = _node(out, hid)
    if _node_label(hall) not in ("hallway", "corridor"):
        raise GraphToolRejected(f"{hid} is not a hallway node (label {hall.get('label')!r})")
    targets = absorb_targets(out, hid)
    if not targets:
        raise GraphToolRejected(f"{hid} is not open to a living or dining room")
    tid = targets[0]
    tgt = _node(out, tid)
    label = tgt.get("label")
    room = tgt.get("room_id", tgt["id"])
    changes = []
    if "/" not in tid:
        tgt["kind"] = "primary"
        base = tid
        _rename_node(out, tid, f"{tid}/primary")
        changes.append({"kind": "node_id", "from": tid, "to": f"{tid}/primary"})
        tid = f"{tid}/primary"
    else:
        base = tid.split("/", 1)[0]
    used = {str(n["id"]) for n in out["nodes"]}
    k = 0
    while f"{base}/nook{k}" in used:
        k += 1
    new = f"{base}/nook{k}"
    hall = _node(out, hid)
    old_label = hall.get("label")
    hall["label"], hall["kind"], hall["room_id"] = label, "nook", room
    dem = out.get("demands") or {}
    d = dem.get(hid) if hid in dem else dem.get(hall["id"])
    if d is not None:
        d.pop("max_short", None)
        nd = label_demands(_node_label({"label": label}))
        nd["min_edge"] = nd["min_area"] = 0.0
        d.update(nd)
    _rename_node(out, hid, new)
    changes.append({"kind": "node_label", "id": new, "from": old_label, "to": label})
    changes.append({"kind": "node_id", "from": hid, "to": new})
    return _finish(spec, out, changes)


def connection_wall_problem(spec, plan, params):
    """Post-realisation check of a set_connection step. -> reason string, or None when the
    realised shared wall is long enough. Open between kitchen/living/dining needs
    >= 1.2 m; any other open pair needs >= 0.9 m; a door needs >= DOOR_MIN_WALL_MM (1.0 m since
    2026-11-25, the number derive_doors uses); a wall has no minimum. Rooms
    that do not touch reject. Nodes of one source room (same id prefix before "/") are exempt."""
    from packages.floorplan_core.room_norms import (
        DOOR_MIN_WALL_MM, OPEN_EDGE_MIN_WALL_COMMON_MM, OPEN_EDGE_MIN_WALL_OTHER_MM)
    ctype = (params or {}).get("type")
    if ctype not in ("door", "open"):
        return None
    u, v = str(params.get("u")), str(params.get("v"))
    if u.split("/", 1)[0] == v.split("/", 1)[0]:
        return None
    polys = {str(r["id"]): r.get("polygon") for r in plan.get("rooms") or []}
    if not polys.get(u) or not polys.get(v):
        return "rooms not touching: a room is not realised"
    mm = _mm_per_unit(spec)
    tol = 0.1 / mm
    A, B = SPoly(polys[u]).buffer(0), SPoly(polys[v]).buffer(0)
    shared_mm = A.boundary.intersection(B.buffer(tol)).length * mm
    if shared_mm < ADJ_EPS * mm:
        return "rooms not touching after realisation"
    labels = {str(n["id"]): _node_label(n) for n in spec.get("nodes") or []}
    common = labels.get(u) in _COMMON_OPEN and labels.get(v) in _COMMON_OPEN
    need = (DOOR_MIN_WALL_MM if ctype == "door" else
            OPEN_EDGE_MIN_WALL_COMMON_MM if common else OPEN_EDGE_MIN_WALL_OTHER_MM)
    if shared_mm < need - 1.0:
        return (f"shared wall {shared_mm / 1000:.2f} m is under the {need / 1000:.1f} m "
                f"minimum for {ctype}")
    return None


TOOLS = {
    "move_node": {
        "fn": _move_node,
        "description": ("Move one node to a new position inside the boundary (Spec units). "
                        "Walls follow through their t: a wall between the node and a neighbour "
                        "sits at pos_u + t (pos_v - pos_u) on its axis. The cell assignment "
                        "follows from the new line coordinates and node position."),
        "params": {"id": {"type": "string", "required": True, "description": "node id"},
                   "pos": {"type": "array", "items": {"type": "number"},
                           "minItems": 2, "maxItems": 2, "required": True,
                           "description": "[x, y] in Spec units"}}},
    "set_t": {
        "fn": _set_t,
        "description": ("Set the split ratio t of one wall by wall id. The wall moves to "
                        "pos_u + t (pos_v - pos_u). Degenerate walls (t null) cannot be set. "
                        "t between 0.02 and 0.98: a wall never passes its nodes."),
        "params": {"wall": {"type": "string", "required": True, "description": "wall id, e.g. p0w1"},
                   "t": {"type": "number", "required": True, "description": "ratio, 0.02 to 0.98"}}},
    "set_line": {
        "fn": _set_line,
        "description": ("Move one line to a coordinate in metres. Every non-degenerate wall of the "
                        "line moves to coord_m (Spec coordinate times m_per_unit), each wall getting "
                        "its own t. The line keeps its axis. Rejected: unknown line, a fixed line, a "
                        "coordinate that puts a wall's t outside 0.02 to 0.98, no change. The "
                        "observation lists the range each free line can take."),
        "params": {"line": {"type": "string", "required": True, "description": "line id, e.g. x1"},
                   "coord_m": {"type": "number", "required": True,
                               "description": "new coordinate of the line in metres"}}},
    "swap_rooms": {
        "fn": _swap_rooms,
        "description": ("Swap the room types of two rooms. a and b are node ids of any node; each "
                        "stands for its whole room (a hallway or nook node counts as its room). The "
                        "rooms exchange labels on their main, nook and whole nodes; hallway arms and "
                        "storage keep theirs. Ids, positions, adjacencies, walls and boundary contacts "
                        "stay. Minimum sizes follow the new label. When a bedroom or bathroom label "
                        "lands on a room, its open edges to other rooms become doors; each such door "
                        "must have a shared wall of at least 1.0 m after realisation, else the step is "
                        "rejected. Rejected: same room, same label."),
        "params": {"a": {"type": "string", "required": True, "description": "node id of room A"},
                   "b": {"type": "string", "required": True, "description": "node id of room B"}}},
    "set_adjacency": {
        "fn": _set_adjacency,
        "description": ("Add or remove an adjacency between two nodes. Adding gives connection "
                        "'wall' and one wall at t 0.5, on the axis given or on the axis where the "
                        "two nodes are further apart (axis 'x' = a vertical wall). Removing "
                        "drops the adjacency and its walls. Existing adjacencies cannot be added "
                        "to; the entry room keeps at least one adjacency."),
        "params": {"u": {"type": "string", "required": True, "description": "node id"},
                   "v": {"type": "string", "required": True, "description": "node id"},
                   "present": {"type": "boolean", "required": True,
                               "description": "true adds, false removes"},
                   "axis": {"type": "string", "required": False, "enum": ["x", "y"],
                            "description": "wall axis for an added adjacency (default: auto)"}}},
    "set_connection": {
        "fn": _set_connection,
        "description": ("Set the connection of an existing adjacency to 'wall', 'door' or 'open'. "
                        "Rejected: a pair that is not an adjacency, no change, 'open' on a bedroom or "
                        "bathroom. After realisation the shared wall must be at least 1.2 m for an "
                        "open edge between kitchen, living and dining, at least 0.9 m for any "
                        "other open edge and at least 1.0 m for a door; otherwise the step is rejected."),
        "params": {"u": {"type": "string", "required": True, "description": "node id"},
                   "v": {"type": "string", "required": True, "description": "node id"},
                   "type": {"type": "string", "required": True, "enum": ["wall", "door", "open"],
                            "description": "new connection"}}},
    "assign_cell": {
        "fn": _assign_cell,
        "description": ("Give one grid cell to a node that touches it, so a room with area to spare "
                        "donates a cell to a room that is too small or too narrow. Lines, nodes and "
                        "adjacencies stay. The digest lists the cells next to each undersized room. "
                        "Rejected: a cell that holds a node, a cell that does not touch the receiver, "
                        "a donor that would be split."),
        "params": {"cell": {"type": "string", "required": True, "description": "cell id from the digest"},
                   "to": {"type": "string", "required": True, "description": "receiving node id"}}},
    "move_node_to_cell": {
        "fn": _move_node_to_cell,
        "description": ("Move a node to a grid cell that holds no node. The node goes to the cell "
                        "centre; its room owns that cell and nothing else, so its other cells (freed) "
                        "go to an edge-adjacent room: freed_to, else the smallest room under its "
                        "minimum area, else the room sharing the longest edge. Lines keep their "
                        "coordinates (a line left without a wall becomes a free line, which set_line "
                        "moves). Adjacencies are rebuilt from contact: kept when the rooms still "
                        "touch, new contacts are walls (set_connection afterwards). Use it for a room "
                        "that sits in the wrong place (a kitchen that cannot reach the balcony, a "
                        "bathroom in the entrance); the digest lists cells without a node. A cell the "
                        "room already owns is allowed (it keeps that cell and frees the rest). "
                        "Rejected: the entry room, a room of several nodes, a cell with a node, a "
                        "donor that would be split. walk and reachability must not newly fail."),
        "params": {"node": {"type": "string", "required": True, "description": "node id to move"},
                   "cell": {"type": "string", "required": True, "description": "target cell id, no node in it"},
                   "freed_to": {"type": "string", "description": "node id that takes the freed cells"}}},
    "split_cell": {
        "fn": _split_cell,
        "description": ("Cut the plan with a new free line through one cell: axis x = vertical line "
                        "at x = at_m metres, axis y = horizontal line at y = at_m. The line stays at "
                        "least 0.9 m from both sides of the cell and crosses the whole plan; every "
                        "cell it crosses splits in two and each half keeps its owner. to = a node that "
                        "touches the half without a node, which it takes (only for a cell that holds a "
                        "node). Use it to give a room a narrower strip. Rejected: a line closer than "
                        "0.9 m to a side, to on a cell without a node, to that does not touch the half, "
                        "an owner that would be split."),
        "params": {"cell": {"type": "string", "required": True, "description": "cell id"},
                   "axis": {"type": "string", "required": True, "enum": ["x", "y"],
                            "description": "x = vertical line, y = horizontal line"},
                   "at_m": {"type": "number", "required": True, "description": "coordinate in metres"},
                   "to": {"type": "string", "description": "node id that takes the half without a node"}}},
    "slide_entrance": {
        "fn": _slide_entrance,
        "description": ("Slide the entrance door along its facing_corridor edge. at_m = distance in "
                        "metres of the door centre from the first vertex of that edge; the door and "
                        "its jambs must stay on the edge (the observation gives the range under "
                        "entrance). Use it when the entrance opening spans two rooms (entrance_clear) "
                        "or opens into a room that is not a transit room (entrance_valid). Order of "
                        "rooms: hallway, then living or dining, then kitchen. Rejected after "
                        "realisation: the door lands in a private room. The entry room follows."),
        "params": {"at_m": {"type": "number", "required": True,
                            "description": "door centre, metres from the edge's first vertex"}}},
    "absorb_hall": {
        "fn": _absorb_hall,
        "description": ("A hallway node that is open (connection 2) to a living or dining room joins "
                        "that room: it takes its label and becomes part of its group, so the sensors "
                        "and swap_rooms treat it as part of the room. Connections and walls stay. Use "
                        "it on an oversized hall (short side over 2.0 m) or a hall that serves one "
                        "room. Rejected: not a hallway node, not open to a living or dining room, "
                        "access_typed passed before and fails after."),
        "params": {"hall": {"type": "string", "required": True, "description": "hallway node id"}}},
}


def apply(tool, spec, params):
    """Apply one tool to a deep copy of `spec`. -> Result(spec, changes, warnings).
    Raises GraphToolRejected for an unknown tool, a no-op or an invalid edit."""
    if tool not in TOOLS:
        raise GraphToolRejected(f"unknown tool {tool!r}")
    if not isinstance(params, dict):
        raise GraphToolRejected("params must be an object")
    return TOOLS[tool]["fn"](spec, params)


def schemas():
    """Tool schemas for an LLM agent: [{name, description, params}], params as a JSON-schema
    object {type, properties, required}."""
    out = []
    for name, t in TOOLS.items():
        props = {k: {kk: vv for kk, vv in v.items() if kk != "required"}
                 for k, v in t["params"].items()}
        out.append({"name": name, "description": t["description"],
                    "params": {"type": "object", "properties": props,
                               "required": [k for k, v in t["params"].items() if v.get("required")]}})
    return out


# ── observation ─────────────────────────────────────────────────────────────

def _mm_per_unit(spec):
    mm = spec.get("mm_per_unit")
    if not mm or mm <= 0:
        from packages.floorplan_core.generate import SCALE
        mm = SCALE
    return float(mm)


def _poly_area(poly):
    n = len(poly)
    return abs(sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]
                   for i in range(n))) / 2.0


def _bbox_min_side(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(max(xs) - min(xs), max(ys) - min(ys))


def _room_text(detail, rid):
    """The part of a sensor detail that names the room (`r_2 (kitchen)`), else the detail."""
    if not detail:
        return ""
    parts = re.split(r"; | · ", detail)
    hit = [s for s in parts if f"{rid} (" in s]
    return "; ".join(hit) if hit else detail[:240]


def _cells_m(spec, m_per):
    from packages.floorplan_core.realise_relative import cell_table
    return {k: {"owner": c["owner"], "has_node": c["has_node"], "touches": c["touches"],
                "size_m": [round(v * m_per, 3) for v in c["size"]],
                "area_m2": round(c["size"][0] * c["size"][1] * m_per * m_per, 3)}
            for k, c in cell_table(spec).items()}


def _entrance_obs(spec, plan, m_per):
    """Where the entrance is and where it may slide (slide_entrance): the facing_corridor edge,
    the door centre `at_m` from the edge's first vertex, the range, the rooms the drawn opening
    touches and the stretches of the edge each room holds (position of the stretch's middle that
    keeps the opening inside it). None without a facing_corridor edge."""
    ee = _entrance_edge(spec)
    if ee is None:
        return None
    i, a, c, L, lo, hi = ee
    from packages.floorplan_core.topo_sensors import entrance_opening, entrance_rooms
    mm = m_per * 1000.0
    op = entrance_opening(plan, mm)
    out = {"edge_index": i, "edge_m": round(L, 3), "at_m": None if entrance_at_m(spec) is None
           else round(entrance_at_m(spec), 3), "range_m": [round(lo, 3), round(hi, 3)],
           "opening_rooms_mm": None,
           "stretches": entrance_stretches(spec, plan) if entrance_at_m(spec) is not None else []}
    if op is not None:
        tot, _ = entrance_rooms(plan, mm, op)
        out["opening_rooms_mm"] = tot
    return out


def entrance_stretches(spec, plan):
    """The stretches of the facing_corridor edge inside one room (hall arms count as their room):
    [{room, label, from_m, to_m, length_m, at_m}] with at_m = the stretch middle clamped to the slide
    range, best first by room rank (hallway 0, living or dining 1, kitchen 2; private rooms and
    others are left out), then by distance from the current position. Stretches shorter than
    ENTRANCE_SLIDE_MIN_ROOM_MM are left out."""
    from packages.floorplan_core.room_norms import ENTRANCE_SLIDE_MIN_ROOM_MM
    from packages.floorplan_core.topo_signature import _label
    ee = _entrance_edge(spec)
    if ee is None:
        return []
    i, a, c, L, lo, hi = ee
    mm = _mm_per_unit(spec)
    m_per = mm / 1000.0
    edge = LineString([a, c])
    eps = 2.0 / mm
    iv = {}                                   # base -> list of (s0, s1, label)
    for r in plan.get("rooms") or []:
        if not r.get("polygon") or len(r["polygon"]) < 3:
            continue
        x = edge.intersection(SPoly(r["polygon"]).buffer(0).buffer(eps, join_style=2))
        for g in getattr(x, "geoms", [x]):
            if g.geom_type != "LineString" or g.length * m_per < 0.005:
                continue
            ps = sorted(edge.project(SPoint(q)) * m_per / (edge.length * m_per) * L for q in g.coords)
            iv.setdefault(str(r["id"]).split("/", 1)[0], []).append((ps[0], ps[-1], _label(r), str(r["id"])))
    rank = {"hallway": 0, "corridor": 0, "entrance": 0, "foyer": 0, "living": 1, "dining": 1, "kitchen": 2}
    cur = entrance_at_m(spec)
    rows = []
    for base, parts in iv.items():
        parts.sort()
        merged = []
        for s0, s1, lab, rid in parts:
            if merged and s0 <= merged[-1][1] + 0.01:
                if s1 - s0 > merged[-1][3]:
                    merged[-1][2], merged[-1][4] = lab, rid
                    merged[-1][3] = s1 - s0
                merged[-1][1] = max(merged[-1][1], s1)
            else:
                merged.append([s0, s1, lab, s1 - s0, rid])
        for s0, s1, lab, _, rid in merged:
            if s1 - s0 < ENTRANCE_SLIDE_MIN_ROOM_MM / 1000.0 - 1e-9 or lab not in rank:
                continue
            at = round(min(max((s0 + s1) / 2.0, lo), hi), 2)      # to the cm; the stretch carries a 2 mm tolerance
            rows.append({"room": base, "label": lab, "from_m": round(s0, 3), "to_m": round(s1, 3),
                         "length_m": round(s1 - s0, 3), "at_m": round(at, 3), "_k": (
                             rank[lab], 0.0 if cur is None else abs(at - cur), s0)})
    rows.sort(key=lambda r: r["_k"])
    for r in rows:
        r.pop("_k")
    return rows


def observe(spec, plan, sensors):
    """What an agent reads after a step. Metres and m2; `_m` / `_m2` suffixes. Fields without
    a suffix (pos, coord) are in Spec units (the units the tools take); units.m_per_unit
    converts."""
    from packages.floorplan_core.spec import MINIMUM_SIZES as NORMS
    mm = _mm_per_unit(spec)
    m_per = mm / 1000.0
    ext = _extent(spec)
    pos = _pos_map(spec)
    polys = {str(r["id"]): r["polygon"] for r in plan.get("rooms") or []
             if r.get("polygon") and len(r["polygon"]) >= 3}
    checks = (sensors or {}).get("checks") or []
    fails = {}
    for c in checks:
        if c.get("ok"):
            continue
        for rid in c.get("failing_rooms") or []:
            fails.setdefault(str(rid), []).append(
                {"sensor": c["sensor"], "margin": c.get("margin"),
                 "text": _room_text(c.get("detail"), rid)})
    # open kitchens are judged on their own minimum (2026-11-25): the width the sensor used, 3.5 m2
    open_kitchen = {str(k): v["min_edge_mm"] / 1e3 for c in checks if c["sensor"] == "min_room_size"
                    for k, v in (c.get("kitchen_rules") or {}).items() if v.get("rule") == "open"}
    groups = {}
    for nid in polys:
        if "/" in nid:
            groups.setdefault(nid.split("/", 1)[0], []).append(nid)
    demands = spec.get("demands") or {}
    rooms = {}
    for n in spec.get("nodes") or []:
        nid = str(n["id"])
        label = n.get("label")
        d = demands.get(n["id"], demands.get(nid, {})) or {}
        norm = (NORMS.get(label) or {}).get("area")
        norm_m2 = None if norm is None else norm / 1e6
        poly = polys.get(nid)
        area = None if poly is None else _poly_area(poly) * m_per ** 2
        group_area = None
        if poly is not None and "/" in nid and nid.endswith("/primary"):
            from shapely.ops import unary_union
            g = unary_union([SPoly(polys[m]) for m in groups[nid.split("/", 1)[0]]]).buffer(0)
            group_area = g.area * m_per ** 2
        basis = group_area if group_area is not None else area
        min_area_m2 = None if d.get("min_area") is None else d["min_area"] / 1e6
        min_edge_m = None if d.get("min_edge") is None else d["min_edge"] / 1e3
        if group_area is not None and label in NORMS:
            # the sensor judges the open-plan group on the label's full minimum, not the node's share
            min_area_m2 = NORMS[label]["area"] / 1e6
            min_edge_m = NORMS[label]["min_edge"] / 1e3
        if nid in open_kitchen:
            from packages.floorplan_core.room_norms import OPEN_KITCHEN_AREA_MM2
            min_edge_m, min_area_m2 = open_kitchen[nid], OPEN_KITCHEN_AREA_MM2 / 1e6
        rooms[nid] = {
            "label": label,
            "kind": n.get("kind"),
            "pos": list(pos.get(nid) or []),
            "pos_m": [round(v * m_per, 4) for v in pos.get(nid) or []],
            "realised": poly is not None,
            "area_m2": None if area is None else round(area, 4),
            "group_area_m2": None if group_area is None else round(group_area, 4),
            "min_side_m": None if poly is None else round(_bbox_min_side(poly) * m_per, 4),
            "bbox_m": None if poly is None else [
                round((max(q[0] for q in poly) - min(q[0] for q in poly)) * m_per, 4),
                round((max(q[1] for q in poly) - min(q[1] for q in poly)) * m_per, 4)],
            "min_area_m2": None if min_area_m2 is None else round(min_area_m2, 4),
            "min_edge_m": None if min_edge_m is None else round(min_edge_m, 4),
            "norm_area_m2": norm_m2,
            "size_ratio": (None if (basis is None or not norm_m2) else round(basis / norm_m2, 4)),
            "failing": fails.get(nid, []),
        }
    walls = []
    gaps = {}
    for e, w in _all_walls(spec):
        g = _gap(spec, e, w, pos)
        cur = wall_coordinate(spec, e, w, pos)
        walls.append({
            "id": w.get("id"), "pair": [e["u"], e["v"]], "axis": w["axis"], "t": w.get("t"),
            "line": w["line"], "coord": cur,
            "coord_m": None if cur is None else round(cur * m_per, 4),
            "source_coord": w.get("coord"), "fixed": w.get("fixed"),
            "degenerate": w.get("t") is None,
            "gap_m": None if g is None else round(g * m_per, 4),
            "near_degenerate": bool(w.get("t") is not None and
                                    _is_gap_degenerate(spec, e, w, ext, pos)),
        })
    rep = plan.get("report") or {}
    recon = rep.get("edge_reconciliation") or {}
    by_id = {k: SPoly(v) for k, v in polys.items()}
    not_real = []
    for e in spec.get("adjacencies") or []:
        u, v = str(e["u"]), str(e["v"])
        if u not in by_id or v not in by_id:
            not_real.append({"u": e["u"], "v": e["v"], "reason": "room not realised"})
        elif by_id[u].boundary.intersection(by_id[v].boundary).length <= ADJ_EPS:
            not_real.append({"u": e["u"], "v": e["v"], "reason": "rooms do not touch"})
    summary = (sensors or {}).get("summary") or {}
    return {
        "units": {"m_per_unit": m_per, "mm_per_unit": mm,
                  "tool_params": "Spec units; multiply by m_per_unit for metres",
                  "extent_m": {a: [round(ext[a][0] * m_per, 4), round(ext[a][1] * m_per, 4)]
                               for a in ("x", "y")}},
        "rooms": rooms,
        "walls": walls,
        "lines": {k: {"axis": d["axis"], "fixed": d["fixed"], "walls": sorted(map(str, d["walls"])),
                      "coord_m": None if d["coord"] is None else round(d["coord"] * m_per, 4),
                      "range_m": [round(d["lo"] * m_per, 4), round(d["hi"] * m_per, 4)],
                      "range_empty": d["lo"] > d["hi"]}
                  for k, d in sorted(line_ranges(spec).items())} | {
            k: {"axis": d["axis"], "fixed": False, "walls": [], "free": True,
                "coord_m": round(d["coord"] * m_per, 4),
                "range_m": [round(d["lo"] * m_per, 4), round(d["hi"] * m_per, 4)],
                "range_empty": d["lo"] > d["hi"]}
            for k, d in sorted(free_line_ranges(spec).items())},
        "cells": _cells_m(spec, m_per),
        "entrance": _entrance_obs(spec, plan, m_per),
        "sensors": {"passed": summary.get("passed"), "total": summary.get("total"),
                    "gates_pass": summary.get("gates_pass"),
                    "failing": [{"sensor": c["sensor"], "kind": c.get("kind"),
                                 "failing_rooms": c.get("failing_rooms") or [],
                                 "margin": c.get("margin"), "detail": c.get("detail")}
                                for c in checks if not c.get("ok")]},
        "realiser": {"dropped": list(rep.get("dropped") or []),
                     "split_regions": list(rep.get("split_regions") or []),
                     "dropped_connections": rep.get("dropped_connections", recon.get("dropped_connections", [])),
                     "unmet": rep.get("unmet", []),
                     "adjacency_not_realised": not_real},
    }


# ── the Spec of the thin chain, and the runner ──────────────────────────────

def _expand(fp, expand_nodes):
    if expand_nodes and not fp.get("node_graph_expanded"):
        from packages.floorplan_core.node_graph import build_node_graph, expand_plan
        return expand_plan(fp, build_node_graph(fp)), True
    return fp, False


def build_spec(base_inputs):
    """The Spec of the relative chain, as server._generate_plan builds it for realiser "relative":
    expand to nodes (default true), topology layer, describe, fit, walls attached
    (prepare_relative: t_override, moved node_pos), then swap and connections.
    base_inputs: the /generate body (fp, boundary, entrance_point, typed_edges, requirements,
    mm_per_unit, expand_nodes, node_pos, t_override, swap, connections, precedence).
    -> {spec, options, boundary, resolved_types, requirements, fp, warnings}."""
    from packages.floorplan_core.generate import SCALE, reassign
    from packages.floorplan_core.moves import SetConnectionMove, _TYPE_TO_CONNECTION
    from packages.floorplan_core.spec import build_options, describe, fit
    from packages.floorplan_core.spec_walls import prepare_relative
    from packages.floorplan_core.topo_signature import (
        default_edge_types, map_rooms_to_target, topological_fitness)
    fp = base_inputs["fp"]
    boundary = base_inputs["boundary"]
    entrance_point = base_inputs["entrance_point"]
    typed_edges = base_inputs.get("typed_edges")
    requirements = base_inputs.get("requirements")
    expand = base_inputs.get("expand_nodes")
    expand = True if expand is None else bool(expand)
    fp, expanded_now = _expand(fp, expand)
    moved_pos = None if expanded_now else base_inputs.get("node_pos")
    mm_per_unit = base_inputs.get("mm_per_unit") or float(SCALE)
    resolved_types = default_edge_types(boundary, entrance_point)
    for e in typed_edges or []:
        i = e.get("edge_index")
        if i is not None and 0 <= i < len(boundary) and e.get("type"):
            resolved_types[i] = e["type"]
    topo = topological_fitness(fp, target_boundary=boundary, target_edge_types=resolved_types,
                               entrance_point=entrance_point, requirements=requirements)
    drawn_entrance = ([entrance_point[0], entrance_point[1], entrance_point[0], entrance_point[1]]
                      if entrance_point else fp.get("entrance"))
    spec = fit(describe(fp), boundary, edge_types=resolved_types, entrance=drawn_entrance,
               mm_per_unit=mm_per_unit, node_pos=topo.get("node_pos", {}), topo=topo)
    source_rooms = map_rooms_to_target(fp, boundary, entrance_point, topo.get("mirror", False))
    spec = prepare_relative(spec, source_rooms, boundary, base_inputs.get("t_override"), moved_pos)
    options = build_options(core_placement=False, core_block=base_inputs.get("core_block", True),
                            area_lift=base_inputs.get("area_lift", True),
                            source_rooms=source_rooms,
                            source_grid=base_inputs.get("source_grid") or False,
                            realiser="relative")
    swap = base_inputs.get("swap")
    if swap and len(swap) == 2:
        if fp.get("node_graph_expanded"):
            from packages.floorplan_core.node_graph import anchor_node
            swap = [anchor_node(fp, s) for s in swap]
        spec = reassign(spec, swap[0], swap[1])
    applied = []
    for edit in base_inputs.get("connections") or []:
        etype = edit.get("type")
        if etype not in _TYPE_TO_CONNECTION:
            raise ValueError(f"invalid connection type {etype!r} (must be wall|door|open)")
        me = {"move": "SetConnection", "u": edit.get("u"), "v": edit.get("v"), "type": etype}
        spec = SetConnectionMove().apply(spec, me)
        applied.append(me)
    warnings = []
    if base_inputs.get("precedence"):
        warnings.append("precedence ignored by relative realiser")
    return {"spec": spec, "options": options, "boundary": boundary,
            "resolved_types": resolved_types, "requirements": requirements, "fp": fp,
            "connections_applied": applied, "warnings": warnings}


def realise_and_score(spec, options, boundary, resolved_types, requirements):
    """generate (relative realiser), room_edges on the generated geometry, sensors
    (layer geometry): the tail of server._generate_plan. -> (plan, room_edges, sensors)."""
    from packages.floorplan_core.generate import generate
    from packages.floorplan_core.topo_sensors import run_sensors
    from packages.floorplan_core.topo_signature import exact_room_edges
    plan = generate(spec, options)
    room_edges = exact_room_edges(plan, boundary, resolved_types)
    sensors = run_sensors(plan, room_edges, requirements=requirements,
                          target_boundary=boundary, spec=spec, layer="geometry")
    return plan, room_edges, sensors


def size_shortfalls(sensors):
    """{label: [m2 short, worst first]} of the rooms failing min_room_size ({} when none)."""
    return next((c.get("shortfalls") or {} for c in (sensors or {}).get("checks") or []
                 if c["sensor"] == "min_room_size"), {})


def total_shortfall(short):
    return round(sum(sum(v) for v in (short or {}).values()), 4)


SHORTFALL_EPS = 0.05    # m2; under this a size change is noise


def size_worse(before, after):
    """Reasons a state is worse on room sizes than an earlier one (size_shortfalls dicts): the total
    grew, or a label that already failed is further short. By label and not by room id, so a
    label swap that gives a failing bedroom a smaller place counts (2026-11-25)."""
    before, after = before or {}, after or {}
    out = []
    tb, ta = total_shortfall(before), total_shortfall(after)
    if ta > tb + SHORTFALL_EPS:
        out.append(f"total size shortfall {tb:.2f} -> {ta:.2f} m2")
    for lab, old in sorted(before.items()):
        new = after.get(lab) or []
        if any(i < len(new) and new[i] > o + SHORTFALL_EPS for i, o in enumerate(old)):
            out.append(f"{lab} further short: {old} -> {new} m2")
    return out


def displaced_nodes(spec, plan):
    """(dropped, outside): node ids with no room polygon, and node ids that lie outside their own
    polygon (on its edge counts as inside)."""
    polys = {str(r["id"]): r["polygon"] for r in plan.get("rooms") or []
             if r.get("polygon") and len(r["polygon"]) >= 3}
    dropped, outside = set(), set()
    for n in spec.get("nodes") or []:
        nid = str(n["id"])
        if nid not in polys:
            dropped.add(nid)
        elif SPoly(polys[nid]).buffer(0).distance(SPoint(*n["pos"])) > 1e-6:
            outside.add(nid)
    return dropped, outside


def _displacement_problem(before, after):
    """Step guard (2026-11-25): a step may not drop a node's room or push a node out of its own
    room. Nodes already displaced before the step do not count. -> reason | None."""
    gone = sorted(after[0] - before[0])
    if gone:
        return f"the step drops {', '.join(gone)} (no cell left)"
    out = sorted(after[1] - before[1] - before[0])
    if out:
        return f"the step pushes {', '.join(out)} out of its own room"
    return None


KITCHEN_COMPANION_LABELS = ("living", "dining", "hallway")


def kitchen_companions(spec, plan, params):
    """Kitchen opening (Camilo 2026-11-25). After a set_connection open between a kitchen and a
    common room (living, dining, hallway), open the kitchen to every other common room it touches
    by 1.2 m or more, over the Spec's existing adjacencies. Edits `spec` in place (the caller
    passes the step's result Spec) and returns {changes, warnings}. changes carry
    "companion": true. A companion that is not valid is skipped with a warning
    `kitchen_companion_skipped:<u>-<v>:<reason>`; the user's step is never rejected here.
    Deterministic: adjacencies in Spec order. The wall lengths come from `plan`, the realisation of
    the step; one companion does not change the wall length of another."""
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    u, v = str(params.get("u")), str(params.get("v"))
    if u not in nodes or v not in nodes:
        return {"changes": [], "warnings": []}
    lu, lv = _node_label(nodes[u]), _node_label(nodes[v])
    if "kitchen" not in (lu, lv):
        return {"changes": [], "warnings": []}
    k, o = (u, v) if lu == "kitchen" else (v, u)
    if _node_label(nodes[o]) not in KITCHEN_COMPANION_LABELS:
        return {"changes": [], "warnings": []}
    changes, warnings = [], []
    kroom = k.split("/", 1)[0]
    for e in spec.get("adjacencies") or []:
        a, b = str(e["u"]), str(e["v"])
        if k not in (a, b):
            continue
        other = b if a == k else a
        if other == o or other not in nodes or other.split("/", 1)[0] == kroom:
            continue
        if _node_label(nodes[other]) not in KITCHEN_COMPANION_LABELS or e.get("connection") == 2:
            continue
        why = connection_wall_problem(spec, plan, {"u": k, "v": other, "type": "open"})
        if why:
            warnings.append(f"kitchen_companion_skipped:{k}-{other}:{why}")
            continue
        was = "door" if e.get("connection") == 1 else "wall"
        e["connection"] = 2
        e.pop("separation", None)
        changes.append({"kind": "connection", "u": e["u"], "v": e["v"], "from": was, "to": "open",
                        "companion": True})
    return {"changes": changes, "warnings": warnings}


def entrance_problem(plan):
    """Post-realisation check of a slide_entrance step. -> reason string, or None. The door may not
    open mainly into a private room (bedroom, bathroom, study, storage)."""
    from packages.floorplan_core.topo_sensors import entrance_rooms
    from packages.floorplan_core.topo_signature import PRIVATE
    mm = (plan.get("frame") or {}).get("mm_per_unit") or 18000.0
    tot, lab = entrance_rooms(plan, mm)
    if not tot:
        return "the entrance door touches no room"
    main = max(tot, key=lambda b: tot[b])
    if lab.get(main) in PRIVATE:
        return f"the entrance would open into {main} ({lab.get(main)}), a private room"
    return None


def entry_node_at(plan):
    """Id of the room polygon nearest the entrance opening centre (the entry room, as the
    sensors find it), or None."""
    from packages.floorplan_core.topo_sensors import entrance_opening
    op = entrance_opening(plan)
    if op is None:
        return None
    pt = SPoint(*op["centre"])
    best, bd = None, float("inf")
    for r in plan.get("rooms") or []:
        if r.get("polygon") and len(r["polygon"]) >= 3:
            d = pt.distance(SPoly(r["polygon"]).buffer(0))
            if d < bd - 1e-12:
                best, bd = r["id"], d
    return best


def _passes(sensors, name):
    return next((c["ok"] for c in (sensors or {}).get("checks") or [] if c["sensor"] == name), None)


ACCESS_GUARD_SENSORS = ("walk", "reachability")


def access_regression(before, after):
    """The access guard (2026-11-26), the one place the search and the agent tools share (both go
    through run_steps). -> reason string when `walk` or `reachability` fails after a step for a room
    that was not failing before it, else None. Rooms that already failed are not held against the step."""
    for name in ACCESS_GUARD_SENSORS:
        old = next((c for c in (before or {}).get("checks") or [] if c["sensor"] == name), None)
        new = next((c for c in (after or {}).get("checks") or [] if c["sensor"] == name), None)
        if new is None or new["ok"]:
            continue
        was = set(map(str, (old or {}).get("failing_rooms") or []))
        cut = [r for r in new.get("failing_rooms") or [] if str(r) not in was]
        if cut:
            return f"{name} passed for {', '.join(map(str, cut))} before the step and fails after it"
    return None


def _summary(sensors):
    s = sensors["summary"]
    return {"passed": s["passed"], "total": s["total"], "gates_pass": s["gates_pass"],
            "shortfalls": size_shortfalls(sensors),
            "failing": [{"sensor": c["sensor"], "failing_rooms": c.get("failing_rooms") or []}
                        for c in sensors["checks"] if not c["ok"]]}


def run_steps(base_inputs, steps, access_guard=True):
    """Build the Spec, apply `steps` ([{tool, params}]) in order, realise after each.
    A rejected step stops the run and is logged with its reason. The returned state is the
    last accepted one. `access_guard` (default on: the search and the rule) rejects a step that
    strands a room; the agent pass turns it off and judges the state at the end of a sequence
    (placement_agent.Session).
    -> {spec, plan, sensors, room_edges, observation, log, initial, stopped_at, options,
        resolved_types, warnings, connections_applied}"""
    base = build_spec(base_inputs)
    spec, options = base["spec"], base["options"]
    ctx = (base["boundary"], base["resolved_types"], base["requirements"])
    plan, room_edges, sensors = realise_and_score(spec, options, *ctx)
    initial = _summary(sensors)
    disp = displaced_nodes(spec, plan)
    log, stopped = [], None
    for i, step in enumerate(steps or []):
        tool = (step or {}).get("tool") if isinstance(step, dict) else None
        params = (step or {}).get("params") if isinstance(step, dict) else None
        params = {} if params is None else params
        try:
            res = apply(tool, spec, params)
        except GraphToolRejected as exc:
            log.append({"step": i, "tool": tool, "params": params, "rejected": exc.reason,
                        "changes": [], "warnings": []})
            stopped = i
            break
        new_plan, new_edges, new_sensors = realise_and_score(res.spec, options, *ctx)
        if tool in ("set_connection", "swap_rooms"):
            if tool == "set_connection":
                checks = [params]
            else:
                checks = [{"u": c["u"], "v": c["v"], "type": "door"}
                          for c in res.changes if c["kind"] == "connection" and c["to"] == "door"]
            why = next((w for w in (connection_wall_problem(res.spec, new_plan, c)
                                    for c in checks) if w), None)
            if why:
                log.append({"step": i, "tool": tool, "params": params, "rejected": why,
                            "changes": [], "warnings": []})
                stopped = i
                break
            if tool == "set_connection" and params.get("type") == "open":
                comp = kitchen_companions(res.spec, new_plan, params)
                if comp["changes"]:
                    res.changes.extend(comp["changes"])
                    new_plan, new_edges, new_sensors = realise_and_score(res.spec, options, *ctx)
                res.warnings.extend(comp["warnings"])
        if tool == "slide_entrance":
            why = entrance_problem(new_plan)
            if why:
                log.append({"step": i, "tool": tool, "params": params, "rejected": why,
                            "changes": [], "warnings": []})
                stopped = i
                break
            entry = entry_node_at(new_plan)
            if entry is not None and str(entry) in {str(n["id"]) for n in res.spec.get("nodes") or []}:
                res.spec["entry_room"] = entry
        if tool == "absorb_hall" and _passes(sensors, "access_typed") and _passes(new_sensors, "access_typed") is False:
            log.append({"step": i, "tool": tool, "params": params, "rejected":
                        "access_typed passed before the step and fails after it", "changes": [], "warnings": []})
            stopped = i
            break
        why = access_regression(sensors, new_sensors) if access_guard else None
        if why:
            log.append({"step": i, "tool": tool, "params": params, "rejected": why,
                        "changes": [], "warnings": []})
            stopped = i
            break
        new_disp = displaced_nodes(res.spec, new_plan)
        why = _displacement_problem(disp, new_disp)
        if why:
            log.append({"step": i, "tool": tool, "params": params, "rejected": why,
                        "changes": [], "warnings": []})
            stopped = i
            break
        disp = new_disp
        spec, plan, room_edges, sensors = res.spec, new_plan, new_edges, new_sensors
        log.append({"step": i, "tool": tool, "params": params, "rejected": None,
                    "changes": res.changes, "warnings": res.warnings,
                    "sensors": _summary(sensors)})
    return {"spec": spec, "plan": plan, "sensors": sensors, "room_edges": room_edges,
            "observation": observe(spec, plan, sensors), "log": log, "initial": initial,
            "stopped_at": stopped, "options": options,
            "resolved_types": base["resolved_types"], "warnings": base["warnings"],
            "connections_applied": base["connections_applied"]}
