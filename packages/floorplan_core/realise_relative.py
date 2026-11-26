"""
realise_relative.py — the relative realiser (2026-11-17). Pure, no solve.

    realise(spec, options) -> plan      same plan shape and report keys as generate._realise

Selected by options["realiser"] == "relative" (generate.generate). The default realiser
stays generate._realise. Steps, all procedural:
  a. Lines per axis. A line group (adjacencies[].walls[].line) sits at the mean over its
     non-degenerate walls of pos_u + t (pos_v - pos_u). With `coord` on the walls the rule is
     the grid test tab's (see line_coordinates): a group with only degenerate walls stays at
     its source coordinate; a group whose source coordinate is within relative_grid.SNAP_FRAC
     of a boundary coordinate merges into the boundary line. The boundary vertex coordinates
     are fixed lines.
  b. Cells between consecutive coordinates, kept when the cell centre is inside the boundary.
  c. Assignment, a port of apps/web/src/grid-test.js computeCells: each node seeds the cell
     that contains it (ties to the lower node id); every other cell goes to the nearest node by
     centre distance (ties to the lower id). Ids are ordered as strings.
     Then the cells given by the tool assign_cell (spec["cell_overrides"], apply_overrides).
  d. Room = union of its cells, clipped to the boundary, largest piece kept.
     report.split_regions: nodes with extra pieces. report.dropped: nodes with no cell.
  e. Edges: adjacency from the polygons (shared boundary longer than 1e-7), then
     rectangular_arrange.reconcile_edges (the generator's rule: connections carried where the
     rooms still touch, walls re-derived, the rest reported as dropped connections).
  f. Doors, windows (the generator's derive_doors / derive_windows, same options).
  g. report.unmet: boundary_demands the plan does not meet. Not repaired.
Not done, by design (they need a judgement, sensors flag them): area solve, minimum spans,
area lift, precedence, boundary-contact repair, arm carve.
"""
import math

from shapely.geometry import Point as SPoint, Polygon as SPoly, box as sbox
from shapely.ops import unary_union

from packages.floorplan_core.doors import derive_doors, door_symbols
from packages.floorplan_core.rectangular_arrange import _largest_ring, reconcile_edges
from packages.floorplan_core.relative_grid import SNAP_FRAC
from packages.floorplan_core.topo_signature import (
    WINDOW_MIN_WIDTH_M, exact_room_edges,
)
from packages.floorplan_core.windows import derive_windows

CELL_EPS = 1e-9         # coordinates closer than this are one (grid-test.js dedupeSorted)
ADJ_EPS = 1e-7          # shared boundary length that counts as a wall


def _dedupe_sorted(vs):
    out = []
    for v in sorted(vs):
        if not out or v - out[-1] > CELL_EPS:
            out.append(v)
    return out


def _point_in_poly(poly, x, y):
    c = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            c = not c
        j = i
    return c


def line_coordinates(spec, boundary=None):
    """tagged_lines without the line ids. -> {"x": [coordinate], "y": [coordinate]}, sorted."""
    return {a: sorted(c for c, _ in v) for a, v in tagged_lines(spec, boundary).items()}


def tagged_lines(spec, boundary=None):
    """Step a. -> {"x": [(coordinate, line id)], "y": ...}: free lines only, sorted, with the boundary-merged lines
    removed. spec["extra_lines"] ([{id, axis, coord}], Spec units) adds lines that carry no wall
    (T2, 2026-11-26): the tools move_node_to_cell and split_cell write them; without the key
    nothing changes.

    Rule, as the grid test tab (relative_grid.place_lines, grid-test.js placeLines):
      group with `coord` on every wall (Spec from attach_walls):
        source = mean of the walls' `coord`. Within SNAP_FRAC of a boundary coordinate: merged
        into the boundary line (dropped), whatever its walls do now.
        Fixed line (any wall `fixed`, or only degenerate walls): stays at source.
        Else: source + mean over its non-degenerate walls of (pos_u + t (pos_v - pos_u) - coord).
      group without `coord` on every wall (older Spec): the mean over its non-degenerate walls of
        pos_u + t (pos_v - pos_u); only degenerate walls: dropped; within SNAP_FRAC of a
        boundary coordinate after the move: dropped."""
    boundary = boundary if boundary is not None else spec["boundary"]
    pos = {str(n["id"]): n["pos"] for n in spec.get("nodes", []) if n.get("pos")}
    ext = {"x": (min(p[0] for p in boundary), max(p[0] for p in boundary)),
           "y": (min(p[1] for p in boundary), max(p[1] for p in boundary))}
    groups = {}     # (axis, line) -> [(coord|None, interp|None, fixed|None)]
    for e in spec.get("adjacencies") or []:
        pu, pv = pos.get(str(e.get("u"))), pos.get(str(e.get("v")))
        if pu is None or pv is None:
            continue
        for w in e.get("walls") or []:
            g = groups.setdefault((w["axis"], w["line"]), [])
            coord = w.get("coord")
            coord = None if coord is None else float(coord)
            fixed = w.get("fixed")
            if w.get("t") is None:
                g.append((coord, None, fixed))
                continue
            ai = 0 if w["axis"] == "x" else 1
            g.append((coord, pu[ai] + float(w["t"]) * (pv[ai] - pu[ai]), fixed))
    out = {"x": [], "y": []}
    for (axis, line), ws in groups.items():
        if not ws:
            continue
        ai = 0 if axis == "x" else 1
        snap = SNAP_FRAC * max(ext[axis][1] - ext[axis][0], 1e-9)
        near = lambda c: any(abs(c - p[ai]) <= snap for p in boundary)
        movers = [(c0, v) for c0, v, _f in ws if v is not None]
        if all(c0 is not None for c0, _v, _f in ws):
            src = sum(c0 for c0, _v, _f in ws) / len(ws)
            if near(src):
                continue                               # merged into a boundary line
            fixed = any(f is True for _c, _v, f in ws) or not movers
            c = src if fixed else src + sum(v - c0 for c0, v in movers) / len(movers)
        else:
            if not movers:
                continue                               # only degenerate walls: dropped
            c = sum(v for _c0, v in movers) / len(movers)
            if near(c):
                continue
        out[axis].append((c, str(line)))
    for l in spec.get("extra_lines") or []:             # free lines: no wall, a fixed coordinate
        out[l["axis"]].append((float(l["coord"]), str(l["id"])))
    return {a: sorted(v) for a, v in out.items()}


def assign_cells(boundary, xs, ys, node_pos):
    """Steps b and c. xs, ys: sorted coordinates (boundary ones included).
    node_pos: {id: [x, y]}. -> (owner {(i, j): id}, ids). Port of computeCells."""
    ids = sorted(node_pos, key=str)
    nx, ny = len(xs) - 1, len(ys) - 1
    cx = [(xs[i] + xs[i + 1]) / 2.0 for i in range(nx)]
    cy = [(ys[j] + ys[j + 1]) / 2.0 for j in range(ny)]
    owner = {}                                         # (i, j) -> index into ids, or -1
    for i in range(nx):
        for j in range(ny):
            if _point_in_poly(boundary, cx[i], cy[j]):
                owner[(i, j)] = -1

    def cell_of(x, y):
        ci = next((i for i in range(nx) if xs[i] <= x < xs[i + 1]), -1)
        cj = next((j for j in range(ny) if ys[j] <= y < ys[j + 1]), -1)
        return None if ci < 0 or cj < 0 else (ci, cj)

    for k, nid in enumerate(ids):                      # seed: the cell containing the node
        p = node_pos[nid]
        c = cell_of(p[0], p[1])
        if c is not None and owner.get(c) == -1:
            owner[c] = k
    for i in range(nx):                                # fill: nearest node, ties to lower id
        for j in range(ny):
            if owner.get((i, j)) != -1:
                continue
            best, bd = -1, math.inf
            for k, nid in enumerate(ids):
                p = node_pos[nid]
                d = (p[0] - cx[i]) ** 2 + (p[1] - cy[j]) ** 2
                if d < bd:
                    bd, best = d, k
            owner[(i, j)] = best
    return {c: (ids[k] if k >= 0 else None) for c, k in owner.items()}, ids


def grid_tags(spec, boundary=None):
    """Line name of every grid coordinate -> {axis: {name: coordinate}}. A free line has its line
    id; a boundary coordinate is "<axis>b<k>", k its rank on the axis."""
    boundary = boundary if boundary is not None else spec["boundary"]
    out = {}
    for ai, (axis, lines) in enumerate(tagged_lines(spec, boundary).items()):
        out[axis] = {name: c for c, name in lines}
        for k, c in enumerate(_dedupe_sorted([float(p[ai]) for p in boundary])):
            out[axis][f"{axis}b{k}"] = c
    return out


def cell_id(tags, x0, x1, y0, y1):
    """Name of a cell by the four lines around it: "<x lo>:<x hi>,<y lo>:<y hi>". Where lines
    coincide the boundary name is used, then the lower line id."""
    def name(axis, c):
        hits = [n for n, v in tags[axis].items() if abs(v - c) <= CELL_EPS]
        return min(hits, key=lambda n: (not n.startswith(axis + "b"), n))
    return f"{name('x', x0)}:{name('x', x1)},{name('y', y0)}:{name('y', y1)}"


def apply_overrides(owner, xs, ys, node_pos, spec):
    """Cells given to a node by the tool assign_cell (spec["cell_overrides"], [{cell, to}], in
    order), on top of the automatic assignment. The named lines bound the cell, so it follows
    them; a line that has moved in between splits it, and both parts go to the node. A cell that
    holds a node keeps its owner. -> (owner, [overrides not applied])."""
    ovs = spec.get("cell_overrides") or []
    if not ovs:
        return owner, []
    tags = grid_tags(spec)
    nx, ny = len(xs) - 1, len(ys) - 1
    seeds = set()
    for p in node_pos.values():
        for i in range(nx):
            for j in range(ny):
                if xs[i] <= p[0] < xs[i + 1] and ys[j] <= p[1] < ys[j + 1]:
                    seeds.add((i, j))
    owner, missed = dict(owner), []
    for o in ovs:
        try:
            (x0, x1), (y0, y1) = [[tags[a][n] for n in part.split(":")]
                                  for a, part in zip("xy", o["cell"].split(","))]
        except KeyError:
            missed.append(dict(o))
            continue
        hit = False
        for (i, j) in owner:
            cx, cy = (xs[i] + xs[i + 1]) / 2.0, (ys[j] + ys[j + 1]) / 2.0
            if x0 < cx < x1 and y0 < cy < y1 and (i, j) not in seeds and o["to"] in node_pos:
                owner[(i, j)] = o["to"]
                hit = True
        if not hit:
            missed.append(dict(o))
    return owner, missed


def cell_table(spec):
    """The grid cells of a Spec, after the overrides -> {cell id: {i, j, owner, has_node,
    size (w, h), box, touches: [owners of the edge-adjacent cells]}}. Spec units."""
    boundary = [[float(p[0]), float(p[1])] for p in spec["boundary"]]
    free = line_coordinates(spec, boundary)
    xs = _dedupe_sorted(free["x"] + [p[0] for p in boundary])
    ys = _dedupe_sorted(free["y"] + [p[1] for p in boundary])
    node_pos = {str(n["id"]): [float(n["pos"][0]), float(n["pos"][1])]
                for n in spec.get("nodes", []) if n.get("pos")}
    owner, _ = assign_cells(boundary, xs, ys, node_pos)
    owner, _ = apply_overrides(owner, xs, ys, node_pos, spec)
    tags = grid_tags(spec, boundary)
    out = {}
    for (i, j), own in sorted(owner.items()):
        near = {owner.get((i + a, j + b)) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        out[cell_id(tags, xs[i], xs[i + 1], ys[j], ys[j + 1])] = {
            "i": i, "j": j, "owner": own,
            "has_node": any(xs[i] <= p[0] < xs[i + 1] and ys[j] <= p[1] < ys[j + 1]
                            for p in node_pos.values()),
            "size": (xs[i + 1] - xs[i], ys[j + 1] - ys[j]),
            "box": (xs[i], ys[j], xs[i + 1], ys[j + 1]),
            "touches": sorted(n for n in near if n is not None and n != own)}
    return out


def grid_cells(spec):
    """The grid cells of a Spec with no owner -> {cell id: {i, j, box}}. Spec units."""
    boundary = [[float(p[0]), float(p[1])] for p in spec["boundary"]]
    free = line_coordinates(spec, boundary)
    xs = _dedupe_sorted(free["x"] + [p[0] for p in boundary])
    ys = _dedupe_sorted(free["y"] + [p[1] for p in boundary])
    tags = grid_tags(spec, boundary)
    out = {}
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            if _point_in_poly(boundary, (xs[i] + xs[i + 1]) / 2.0, (ys[j] + ys[j + 1]) / 2.0):
                out[cell_id(tags, xs[i], xs[i + 1], ys[j], ys[j + 1])] = {
                    "i": i, "j": j, "box": (xs[i], ys[j], xs[i + 1], ys[j + 1])}
    return out


def _strip(e):
    return {k: v for k, v in e.items() if k != "walls"}


def realise(spec, options=None):
    boundary = [[float(p[0]), float(p[1])] for p in spec["boundary"]]
    options = options or {}
    nodes = [n for n in spec.get("nodes", []) if n.get("pos")]
    mm = spec.get("mm_per_unit")
    if not nodes or len(boundary) < 3:
        return {"rooms": [], "edges": spec.get("adjacencies", []),
                "entrance": spec.get("entrance"), "node_pos": {},
                "doors": [], "windows": [], "feasible": False,
                "report": {"reason": "no nodes or degenerate boundary", "debug_steps": []}}

    # a, b: lines and cells
    free = line_coordinates(spec, boundary)
    xs = _dedupe_sorted(free["x"] + [p[0] for p in boundary])
    ys = _dedupe_sorted(free["y"] + [p[1] for p in boundary])
    node_pos = {str(n["id"]): [float(n["pos"][0]), float(n["pos"][1])] for n in nodes}
    id_of = {str(n["id"]): n["id"] for n in nodes}
    label_of = {str(n["id"]): n["label"] for n in nodes}
    owner, _ids = assign_cells(boundary, xs, ys, node_pos)
    owner, missed_overrides = apply_overrides(owner, xs, ys, node_pos, spec)

    # d: polygons
    bpoly = SPoly(boundary)
    if not bpoly.is_valid:
        bpoly = bpoly.buffer(0)
    bbox_area = (xs[-1] - xs[0]) * (ys[-1] - ys[0])
    clip_needed = bpoly.area < bbox_area - 1e-6 * bbox_area
    cells_of = {}
    for (i, j), nid in owner.items():
        if nid is not None:
            cells_of.setdefault(nid, []).append((i, j))
    out_rooms, dropped, split_regions, covered = [], [], [], 0.0
    for n in nodes:
        nid = str(n["id"])
        cells = cells_of.get(nid)
        if not cells:
            dropped.append(n["id"])
            continue
        merged = unary_union([sbox(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i, j in sorted(cells)])
        geom = merged.intersection(bpoly) if clip_needed else merged
        if geom.is_empty or geom.area < 1e-9 * (bbox_area or 1.0):
            dropped.append(n["id"])
            continue
        if geom.geom_type != "Polygon":
            split_regions.append(n["id"])
        ring = _largest_ring(geom)
        poly = SPoly(ring).simplify(0)
        ring = [(x, y) for x, y in poly.exterior.coords[:-1]]
        covered += geom.area
        out_rooms.append({"id": n["id"], "type": label_of[nid], "polygon": ring,
                          "_area": poly.area})
    out_rooms.sort(key=lambda r: r.pop("_area"), reverse=True)

    # node markers: kept where they are; relocated to an interior point when outside the room
    node_xy = {str(n["id"]): list(node_pos[str(n["id"])]) for n in nodes}
    node_relocated = []
    by_id = {str(r["id"]): SPoly(r["polygon"]) for r in out_rooms}
    for nid, g in by_id.items():
        if not g.buffer(1e-9).contains(SPoint(*node_xy[nid])):
            rp = g.representative_point()
            node_xy[nid] = [rp.x, rp.y]
            node_relocated.append(id_of[nid])
    node_pos_out = {nid: [round(v[0], 6), round(v[1], 6)] for nid, v in node_xy.items()}

    # e: edges
    realised = set()
    keys = sorted(by_id)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ga, gb = by_id[keys[a]], by_id[keys[b]]
            if ga.boundary.intersection(gb.boundary).length > ADJ_EPS:
                realised.add(frozenset((id_of[keys[a]], id_of[keys[b]])))
    recon_edges, recon_report = reconcile_edges(
        realised, [_strip(e) for e in spec.get("adjacencies") or []], out_rooms)

    # f: doors and windows, as generate does
    doors, doors_unplaced = derive_doors(out_rooms, recon_edges, boundary, spec.get("entrance"),
                                         mm, options)
    windows, windows_unplaced, glazing = derive_windows(
        out_rooms, boundary, spec.get("edge_types"), mm, doors, options)
    wide = {w["room"] for w in windows if w["run_mm"] >= WINDOW_MIN_WIDTH_M * 1000.0 - 1e-6}
    windows_below_d26 = sorted({w["room"] for w in windows} - wide)

    plan = {"rooms": out_rooms, "edges": recon_edges, "entrance": spec.get("entrance"),
            "node_pos": node_pos_out, "doors": doors,
            "door_syms": door_symbols(out_rooms, doors, mm), "windows": windows}

    # g: boundary demands, reported not repaired
    room_edges = exact_room_edges(plan, boundary, spec.get("edge_types"))
    satisfied, unmet = [], []
    for rid, idxs in (spec.get("boundary_demands") or {}).items():
        have = {c.get("target_edge_index") for c in room_edges.get(str(rid), [])}
        for e in idxs:
            (satisfied if e in have else unmet).append([str(rid), e])
    entry = spec.get("entry_room")
    ent = spec.get("entrance")
    entrance_met = False
    if entry is not None and str(entry) in by_id and ent and len(ent) >= 2:
        entrance_met = by_id[str(entry)].distance(SPoint(ent[0], ent[1])) <= 1e-6 * max(bbox_area, 1e-12) ** 0.5
    coverage = covered / (bpoly.area or 1.0)
    all_inside = not node_relocated and not dropped
    feasible = not dropped and not split_regions and all_inside
    cells_report = [[i, j, owner[(i, j)]] for (i, j) in sorted(owner)]
    return {
        "rooms": out_rooms,
        "edges": recon_edges,
        "entrance": spec.get("entrance"),
        "node_pos": node_pos_out,
        "doors": doors,
        "door_syms": plan["door_syms"],
        "windows": windows,
        "frame": {"boundary": [list(p) for p in boundary],
                  "edge_types": list(spec.get("edge_types") or []), "mm_per_unit": mm},
        "feasible": feasible,
        "report": {
            "realiser": "relative",
            **({"cell_overrides_missed": missed_overrides} if missed_overrides else {}),
            "doors_unplaced": doors_unplaced,
            "windows_unplaced": windows_unplaced,
            "windows_below_d26": windows_below_d26,
            "glazing": glazing,
            "grid": [len(xs) - 1, len(ys) - 1],
            "grid_lines": {"xs": xs, "ys": ys, "free_x": free["x"], "free_y": free["y"],
                           "cells": cells_report, "cores": {}},
            "coverage": round(coverage, 4),
            "min_sizes_met": None,                       # no solve; the sensors judge sizes
            "dropped": dropped,
            "dropped_rooms": dropped,
            "split_regions": split_regions,
            "clip_splits": len(split_regions),
            "clipped_out_rooms": [],
            "all_nodes_inside": all_inside,
            "node_relocated": node_relocated,
            "node_conflicts": [],
            "realised_adjacencies": len(realised),
            "edge_reconciliation": recon_report,
            "dropped_connections": recon_report["dropped_connections"],
            "unmet": unmet,
            "boundary_contacts": {"satisfied": satisfied, "unmet": unmet, "transfers": [],
                                  "entrance": {"entry_room": str(entry), "met": entrance_met,
                                               "applied": False}},
            "precedence_ignored": [list(p) for p in spec.get("precedence") or []],
            "room_edges": room_edges,
            "debug_steps": [{"step": "relative", "ncol": len(xs) - 1, "nrow": len(ys) - 1,
                             "rooms": len(out_rooms), "coverage": round(coverage, 4)}],
        },
    }
