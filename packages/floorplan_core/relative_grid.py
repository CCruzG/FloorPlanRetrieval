"""Relative grid (test view, 2026-11-17). Pure functions, no Flask, no generator import.

Concept. The source grid cuts at the walls of the retrieved plan's rooms
(`generate._grid_lines`, options["source_grid"]). A relative grid instead records, for
each adjacent room pair (u, v), its shared walls (a list: a wall is a maximal
axis-aligned overlap of the two polygons' edges), each with its axis and a split ratio t
between the two nodes. When the nodes move, the wall sits at x_u + t * (x_v - x_u).

    vertical wall   (axis "x"): t = (x_wall - x_u) / (x_v - x_u)
    horizontal wall (axis "y"): t = (y_wall - y_u) / (y_v - y_u)

A wall is degenerate when |x_v - x_u| (or |y_v - y_u|) is below DEGENERATE_FRAC of the
boundary extent on that axis. A degenerate wall gives no estimate (t is None).

Grid lines are clustered from the source rooms' wall coordinates the way `_grid_lines`
does (tol = 0.04 * extent, cluster radius tol / 2, boundary-vertex coordinates pinned).
Each line lists the walls lying on it. A line on a boundary vertex coordinate, or with
no non-degenerate wall, is fixed.

Two placement modes (`place_lines`):
  "line": new line coordinate = source coordinate + mean over its non-degenerate walls of
          the wall's displacement. The displacement of wall w is (1 - t) * du + t * dv, with du, dv
          the node moves on the pair's axis. Equals the mean of the interpolations,
          shifted by the (line - mean pair wall) offset left by clustering.
  "pair": each wall segment sits at its own interpolated coordinate.
Unchanged node positions reproduce the source coordinates exactly in both modes.

Order. If a line passes a neighbouring line on the same axis, both are flagged and a
warning is returned. Nothing is blocked. The JS port (apps/web/src/grid-test.js,
`placeLines`) follows this file; differences are listed in ARCHITECTURE.md.
"""
from __future__ import annotations

DEGENERATE_FRAC = 0.05   # |dx| below this share of the boundary extent: no estimate
TOL_FRAC = 0.04          # line clustering tolerance, as generate.py (tol_x / tol_y)
WALL_TOL_FRAC = 0.02     # two room edges closer than this share of the extent share a wall
SNAP_FRAC = 0.005        # a wall this close to a boundary line is aligned with it (merged, fixed)

_AXES = ("x", "y")


def _cluster(values, tol):
    """Sorted line positions: runs within `tol` collapse to their mean."""
    if not values:
        return []
    vs = sorted(values)
    groups = [[vs[0]]]
    for v in vs[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / len(g) for g in groups]


def _ai(axis):
    return 0 if axis == "x" else 1


def _extent(boundary):
    xs = [p[0] for p in boundary]
    ys = [p[1] for p in boundary]
    return {"x": (min(xs), max(xs)), "y": (min(ys), max(ys))}


def _axis_edges(poly, axis, eps):
    """Edges of `poly` constant on `axis` ('x': vertical). -> [(coord, lo, hi)]"""
    a, o = _ai(axis), 1 - _ai(axis)
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        if abs(p[a] - q[a]) <= eps and abs(p[o] - q[o]) > eps:
            out.append(((p[a] + q[a]) / 2.0, min(p[o], q[o]), max(p[o], q[o])))
    return out


def _shared_walls(pu, pv, wtol):
    """All shared axis-aligned walls of two polygons -> [(axis, coord, lo, hi)].
    A wall is a maximal overlap of an edge of each polygon, longer than `wtol`. Pieces on
    the same coordinate (within `wtol`) whose spans overlap or touch merge into one wall;
    the wall coordinate is the mean of the two rooms' edge coordinates (mean over pieces)."""
    out = []
    for axis in _AXES:
        pieces = []
        for cu, lu, hu in _axis_edges(pu, axis, 1e-9):
            for cv, lv, hv in _axis_edges(pv, axis, 1e-9):
                if abs(cu - cv) > wtol:
                    continue
                lo, hi = max(lu, lv), min(hu, hv)
                if hi - lo <= wtol:
                    continue
                pieces.append(((cu + cv) / 2.0, lo, hi))
        pieces.sort()
        groups = []                                  # same-coordinate groups
        for pc in pieces:
            if groups and pc[0] - groups[-1][0][0] <= wtol:
                groups[-1].append(pc)
            else:
                groups.append([pc])
        for g in groups:
            g.sort(key=lambda c: c[1])
            runs = []                                # merged spans: [lo, hi, [coords]]
            for c, lo, hi in g:
                if runs and lo <= runs[-1][1] + 1e-9:
                    runs[-1][1] = max(runs[-1][1], hi)
                    runs[-1][2].append(c)
                else:
                    runs.append([lo, hi, [c]])
            for lo, hi, cs in runs:
                out.append((axis, sum(cs) / len(cs), lo, hi))
    return out


def build_relative_grid(plan_nodes, source_rooms, edges, boundary, cuts_from="pairs"):
    """The relative grid of a retrieved plan in the target frame.

    plan_nodes   : [{id, pos:[x, y], label?}] node positions in the target frame.
    source_rooms : {str(id): [[x, y], ...]} room polygons in the target frame
                   (topo_signature.map_rooms_to_target).
    edges        : [{u, v, connection?}] room adjacencies (connection 0 wall, 1 door, 2 open).
    boundary     : [[x, y, ...], ...] target boundary.
    Returns {nodes, lines, pairs, boundary, extent}:
      nodes : [{id, pos, label}]
      pairs : [{id, u, v, connection, walls:[{id, axis, coord, a0, a1, t, degenerate, line}]}]
              wall ids are "<pair id>w<k>". coord is the source wall coordinate; [a0, a1]
              its extent on the other axis. Pairs with no wall are left out.
      lines : [{id, axis, coordinate, fixed, walls:[wall id]}] sorted by axis, coordinate.
    """
    bpts = [[float(p[0]), float(p[1])] for p in boundary]
    ext = _extent(bpts)
    nodes = [{"id": str(n["id"]), "pos": [float(n["pos"][0]), float(n["pos"][1])],
              "label": n.get("label"),
              **{k: n[k] for k in ("room_id", "kind") if n.get(k) is not None}}
             for n in plan_nodes]
    npos = {n["id"]: n["pos"] for n in nodes}
    polys = {str(k): v for k, v in (source_rooms or {}).items() if v and len(v) >= 3}
    wtol = WALL_TOL_FRAC * max(ext["x"][1] - ext["x"][0], ext["y"][1] - ext["y"][0], 1e-9)

    pairs = []
    for e in edges or []:
        u, v = str(e.get("u")), str(e.get("v"))
        if u not in polys or v not in polys or u not in npos or v not in npos:
            continue
        found = _shared_walls(polys[u], polys[v], wtol)
        if not found:
            continue
        pid = f"p{len(pairs)}"
        walls = []
        for k, (axis, coord, a0, a1) in enumerate(found):
            ai = _ai(axis)
            lo, hi = ext[axis]
            gap = npos[v][ai] - npos[u][ai]
            degenerate = abs(gap) < DEGENERATE_FRAC * max(hi - lo, 1e-9)
            t = None if degenerate else (coord - npos[u][ai]) / gap
            walls.append({"id": f"{pid}w{k}", "axis": axis, "coord": coord, "a0": a0, "a1": a1,
                          "t": t, "degenerate": degenerate, "line": None})
        pairs.append({"id": pid, "u": u, "v": v, "connection": e.get("connection"),
                      "walls": walls})

    lines = []
    for axis in _AXES:
        lo, hi = ext[axis]
        ai = _ai(axis)
        tol = TOL_FRAC * max(hi - lo, 1e-9)
        pins = _cluster([p[ai] for p in bpts] + [lo, hi], tol * 0.5)
        # 2026-11-17 (Camilo): only the input boundary and the walls shared by two
        # rooms make lines; the retrieved plan's own outline (room edges no other room
        # shares) is not used. cuts="rooms" restores the earlier all-room-bounds rule.
        if cuts_from == "rooms":
            walls = [c for pg in polys.values() for c in (min(p[ai] for p in pg), max(p[ai] for p in pg))]
        else:
            walls = [w["coord"] for p in pairs for w in p["walls"] if w["axis"] == axis]
        # 2026-11-17: a wall merges into a boundary line only when it is aligned with it
        # (within SNAP_FRAC, ~5 cm on a 10 m unit). The generator's 4% tolerance swallowed
        # real walls ~0.4 m off a boundary jog (001b rank 1: living-bathroom at 0.621 vs
        # the jog at 0.600) and froze them on the fixed line.
        snap = SNAP_FRAC * max(hi - lo, 1e-9)
        cuts = _cluster([c for c in walls if lo + snap < c < hi - snap], tol * 0.5)
        cuts = [c for c in cuts if all(abs(c - f) > snap for f in pins)]
        coords = sorted([(f, True) for f in pins] + [(c, False) for c in cuts])
        for k, (c, pinned) in enumerate(coords):
            lines.append({"id": f"{axis}{k}", "axis": axis, "coordinate": c,
                          "fixed": pinned, "walls": []})
    for p in pairs:
        for w in p["walls"]:
            cand = [ln for ln in lines if ln["axis"] == w["axis"]]
            ln = min(cand, key=lambda l: abs(l["coordinate"] - w["coord"]))
            w["line"] = ln["id"]
            ln["walls"].append(w["id"])
    by_wall = {w["id"]: w for p in pairs for w in p["walls"]}
    for ln in lines:
        if not any(not by_wall[i]["degenerate"] for i in ln["walls"]):
            ln["fixed"] = True
    return {"nodes": nodes, "lines": lines, "pairs": pairs,
            "boundary": bpts, "extent": {"x": list(ext["x"]), "y": list(ext["y"])}}


def _displacement(pair, wall, node_pos, base, t_override=None):
    """Move of the wall coordinate when the nodes move: (1 - t) du + t dv.
    With an override t' for this wall the wall sits at u + t' (v - u) on its axis (current
    node positions), so its move is that coordinate minus the source wall coordinate."""
    ai = _ai(wall["axis"])
    if t_override and wall["id"] in t_override:
        tn = float(t_override[wall["id"]])
        u, v = node_pos[pair["u"]][ai], node_pos[pair["v"]][ai]
        return (u + tn * (v - u)) - wall["coord"]
    du = node_pos[pair["u"]][ai] - base[pair["u"]][ai]
    dv = node_pos[pair["v"]][ai] - base[pair["v"]][ai]
    return (1.0 - wall["t"]) * du + wall["t"] * dv


def place_lines(rg, node_pos, mode="line", t_override=None):
    """Line and wall-segment positions for moved nodes.

    node_pos : {id: [x, y]} current node positions (ids missing keep the source position).
    mode     : "line" or "pair".
    t_override : {wall id: t'} replaces the wall's t (2026-11-17). Wall coordinate = u + t' (v - u)
               on its axis, with the current node positions. In "line" mode the line moves by the
               mean over its walls using these values; "pair" mode uses the wall's own value. Ids
               of degenerate walls are ignored; a fixed line ignores overrides.
    Returns {mode, lines, segments, warnings}:
      lines    : [{id, axis, coordinate, fixed, walls, violation}]
                 in "pair" mode coordinate is the mean of the line's non-degenerate wall positions.
      segments : [{wall, pair, line, axis, coordinate, a0, a1, degenerate, violation}]
                 one per wall. In "line" mode a segment sits on its line.
      warnings : ["x-line x2 passes x-line x3", ...]
    """
    if mode not in ("line", "pair"):
        raise ValueError("mode must be 'line' or 'pair'")
    base = {n["id"]: n["pos"] for n in rg["nodes"]}
    cur = dict(base)
    for k, v in (node_pos or {}).items():
        if str(k) in base:
            cur[str(k)] = [float(v[0]), float(v[1])]
    owner = {w["id"]: p for p in rg["pairs"] for w in p["walls"]}
    walls = {w["id"]: w for p in rg["pairs"] for w in p["walls"]}

    lines = []
    seg_pos = {}
    for ln in rg["lines"]:
        movers = [walls[i] for i in ln["walls"] if not walls[i]["degenerate"]]
        disp = {w["id"]: _displacement(owner[w["id"]], w, cur, base, t_override) for w in movers}
        mean_d = sum(disp.values()) / len(disp) if (movers and not ln["fixed"]) else 0.0
        coord = ln["coordinate"] + mean_d
        for wid in ln["walls"]:
            w = walls[wid]
            if mode == "line":
                seg_pos[wid] = coord
            elif ln["fixed"] or w["degenerate"]:
                seg_pos[wid] = w["coord"]
            else:
                seg_pos[wid] = w["coord"] + disp[wid]
        lines.append({"id": ln["id"], "axis": ln["axis"], "coordinate": coord,
                      "fixed": ln["fixed"], "walls": list(ln["walls"]), "violation": False})

    segments = [{"wall": w["id"], "pair": p["id"], "line": w["line"], "axis": w["axis"],
                 "coordinate": seg_pos[w["id"]], "a0": w["a0"], "a1": w["a1"],
                 "degenerate": w["degenerate"], "violation": False}
                for p in rg["pairs"] for w in p["walls"]]

    warnings = []
    src = {ln["id"]: ln["coordinate"] for ln in rg["lines"]}
    for axis in _AXES:
        al = sorted((l for l in lines if l["axis"] == axis), key=lambda l: src[l["id"]])
        if mode == "line":
            for a, b in zip(al, al[1:]):
                if a["coordinate"] > b["coordinate"]:
                    a["violation"] = b["violation"] = True
                    warnings.append(f"{axis}-line {a['id']} passes {axis}-line {b['id']}")
        else:
            segs = [s for s in segments if s["axis"] == axis]
            lmap = {l["id"]: l for l in al}
            for i, s in enumerate(segs):
                for r in segs[i + 1:]:
                    if s["line"] == r["line"]:
                        continue
                    if min(s["a1"], r["a1"]) - max(s["a0"], r["a0"]) <= 0:
                        continue            # no shared span on the other axis
                    lo, hi = (s, r) if src[s["line"]] < src[r["line"]] else (r, s)
                    if lo["coordinate"] > hi["coordinate"]:
                        for x in (lo, hi):
                            x["violation"] = True
                            lmap[x["line"]]["violation"] = True
                        w = f"{axis}-line {lo['line']} passes {axis}-line {hi['line']}"
                        if w not in warnings:
                            warnings.append(w)
    return {"mode": mode, "lines": lines, "segments": segments, "warnings": warnings}


# ── Phase A2 (2026-11-17): generate from moved lines ────────────────────────────

_MAP_EPS = 1e-9


def _axis_anchors(rg, placed, axis):
    """Sorted [(old, new)] anchors on `axis`: every line (source -> placed coordinate) plus
    the extent ends (fixed). Anchors on the same old coordinate merge; if they disagree
    on the new coordinate the result is unusable and `ok` is False."""
    new_of = {l["id"]: l["coordinate"] for l in placed["lines"]}
    lo, hi = rg["extent"][axis]
    pts = [(ln["coordinate"], new_of.get(ln["id"], ln["coordinate"]))
           for ln in rg["lines"] if ln["axis"] == axis]
    pts += [(lo, lo), (hi, hi)]
    pts.sort()
    out, ok = [], True
    for o, n in pts:
        if out and abs(o - out[-1][0]) <= _MAP_EPS:
            if abs(n - out[-1][1]) > _MAP_EPS:
                ok = False
            continue
        out.append((o, n))
    return out, ok


def _axis_map(rg, placed, axis):
    """-> (f, error). f maps an old coordinate to the new one (piecewise linear, monotone,
    clamped shifts beyond the ends). error is None, or a string when anchors invert."""
    anchors, ok = _axis_anchors(rg, placed, axis)
    if not ok:
        return None, f"{axis}: two lines on the same source coordinate moved apart"
    for (o0, n0), (o1, n1) in zip(anchors, anchors[1:]):
        if n1 - n0 <= _MAP_EPS:
            return None, f"{axis}: lines at source {o0:.4f} and {o1:.4f} invert or collapse (placed {n0:.4f}, {n1:.4f})"
    olds = [a[0] for a in anchors]

    def f(x):
        if x <= olds[0]:
            return x + (anchors[0][1] - anchors[0][0])
        if x >= olds[-1]:
            return x + (anchors[-1][1] - anchors[-1][0])
        for (o0, n0), (o1, n1) in zip(anchors, anchors[1:]):
            if x <= o1:
                if n0 == o0 and n1 == o1:
                    return x
                if abs((n1 - n0) - (o1 - o0)) <= 1e-15:
                    return x + (n0 - o0)
                return n0 + (x - o0) * (n1 - n0) / (o1 - o0)
        return x
    return f, None


def remap_source_rooms(rg, placed, source_rooms):
    """Move the source room polygons to follow the placed lines.

    Per axis a monotone piecewise-linear map takes each line's source coordinate to its
    placed coordinate (extent ends stay). Every polygon vertex goes through it.
    Returns (source_rooms_new, report). On inverted anchors source_rooms_new is None and
    report["error"] is set. report: {ok, error, moved: {axis: [{line, from, to}]}}.
    """
    report = {"ok": True, "error": None, "moved": {"x": [], "y": []}}
    maps = {}
    errs = []
    for axis in _AXES:
        f, err = _axis_map(rg, placed, axis)
        if err:
            errs.append(err)
        maps[axis] = f
    src_c = {l["id"]: l["coordinate"] for l in rg["lines"]}
    for l in placed["lines"]:
        if abs(l["coordinate"] - src_c[l["id"]]) > _MAP_EPS:
            report["moved"][l["axis"]].append({"line": l["id"], "from": src_c[l["id"]], "to": l["coordinate"]})
    if errs:
        report["ok"] = False
        report["error"] = "; ".join(errs)
        return None, report
    out = {}
    for k, poly in (source_rooms or {}).items():
        out[k] = [[maps["x"](float(p[0])), maps["y"](float(p[1]))] + list(p[2:]) for p in poly]
    return out, report


def _room_edges_on(plan, axis, eps=1e-9):
    """All axis-aligned room edges of a generated plan -> [(coord, lo, hi)]."""
    out = []
    for r in plan.get("rooms", []):
        poly = r.get("polygon") or []
        if len(poly) >= 3:
            out.extend(_axis_edges(poly, axis, eps))
    return out


def line_landing(rg, placed, plan, tol_mm=50.0, mm_per_unit=1.0):
    """How close the generated walls come to the placed free lines.

    For each free (non-fixed) line with a non-degenerate wall, and for each such wall: the
    wall sits at its placed coordinate (the segment's, so "pair" mode works) over its
    source extent carried through the other axis' line map. Candidates are the generated
    room edges on the axis whose span overlaps that extent. The wall's miss is the distance
    from the placed coordinate to the nearest candidate. The line's miss is the largest
    wall miss (a line lands only if each of its walls lands).
    Returns [{line, axis, coordinate, miss_mm, met, walls: [{wall, coordinate, miss_mm, nearest}]}].
    miss_mm is None when no candidate edge overlaps (met False).
    """
    other = {"x": "y", "y": "x"}
    maps = {a: _axis_map(rg, placed, a)[0] for a in _AXES}
    seg = {s["wall"]: s for s in placed.get("segments", [])}
    walls = {w["id"]: w for p in rg["pairs"] for w in p["walls"]}
    edges = {a: _room_edges_on(plan, a) for a in _AXES}
    out = []
    pl = {l["id"]: l for l in placed["lines"]}
    for ln in rg["lines"]:
        if ln["fixed"]:
            continue
        rows = []
        for wid in ln["walls"]:
            w = walls[wid]
            if w["degenerate"]:
                continue
            target = seg[wid]["coordinate"] if wid in seg else pl[ln["id"]]["coordinate"]
            f = maps[other[w["axis"]]]
            a0, a1 = (f(w["a0"]), f(w["a1"])) if f else (w["a0"], w["a1"])
            best = None
            for c, lo, hi in edges[w["axis"]]:
                if min(hi, a1) - max(lo, a0) <= _MAP_EPS:
                    continue
                d = abs(c - target)
                if best is None or d < best[0]:
                    best = (d, c)
            rows.append({"wall": wid, "coordinate": target,
                         "miss_mm": None if best is None else best[0] * mm_per_unit,
                         "nearest": None if best is None else best[1]})
        if not rows:
            continue
        misses = [r["miss_mm"] for r in rows]
        miss = None if any(m is None for m in misses) else max(misses)
        out.append({"line": ln["id"], "axis": ln["axis"], "coordinate": pl[ln["id"]]["coordinate"],
                    "miss_mm": miss, "met": miss is not None and miss <= tol_mm, "walls": rows})
    return out
