"""spec_walls.py — attach the relative grid's walls to a Spec (2026-11-17). Pure.

    attach_walls(spec, source_rooms, boundary) -> Spec

Each adjacency that has a shared wall in the source rooms gets
`walls: [{id, axis, t, line}]`:
    axis   "x" (vertical wall) | "y" (horizontal wall)
    t      split ratio between the two nodes on that axis; None for a degenerate wall
    line   line-group id, unique per axis ("x3", "y1"): walls with one id share one grid line
    id     the relative-grid wall id ("p0w1"), kept so a t override can address a wall
    coord  the wall's source coordinate on its axis (relative-grid wall coord)
    fixed  True when the wall's line is fixed in the relative grid (on a boundary
           coordinate, or no non-degenerate wall on it)
The walls come from relative_grid.build_relative_grid over the Spec's nodes (their `pos`
are the positions the t values are measured against). The input Spec is not changed.
"""
import copy

from packages.floorplan_core.relative_grid import build_relative_grid


def attach_walls(spec, source_rooms, boundary):
    out = copy.deepcopy(spec)
    rg = build_relative_grid(out["nodes"], source_rooms, out.get("adjacencies") or [], boundary)
    fixed_of = {ln["id"]: bool(ln.get("fixed")) for ln in rg["lines"]}
    by_pair = {}
    for p in rg["pairs"]:
        by_pair.setdefault(frozenset((p["u"], p["v"])), []).append(p)
    used = {}
    for e in out.get("adjacencies") or []:
        key = frozenset((str(e.get("u")), str(e.get("v"))))
        pairs = by_pair.get(key)
        if not pairs:
            continue
        i = used.get(key, 0)           # a duplicated adjacency takes the next pair
        if i >= len(pairs):
            i = len(pairs) - 1
        used[key] = i + 1
        e["walls"] = [{"id": w["id"], "axis": w["axis"],
                       "t": None if w["degenerate"] else float(w["t"]),
                       "line": w["line"], "coord": float(w["coord"]),
                       "fixed": fixed_of.get(w["line"], False)} for w in pairs[i]["walls"]]
    return out


def prepare_relative(spec, source_rooms, boundary, t_override=None, node_pos=None):
    """The Spec for the relative realiser: walls attached (t measured at the Spec's node
    positions), then `t_override` {wall id: t} (None values and degenerate walls skipped),
    then `node_pos` {node id: [x, y]} (ids not in the Spec are ignored). Returns a new Spec."""
    out = attach_walls(spec, source_rooms, boundary)
    ov = {str(k): float(v) for k, v in (t_override or {}).items() if v is not None}
    for e in out.get("adjacencies") or []:
        for w in e.get("walls") or []:
            if w.get("id") in ov and w.get("t") is not None:
                w["t"] = ov[w["id"]]
    moved = {str(k): v for k, v in (node_pos or {}).items()}
    for n in out["nodes"]:
        if str(n["id"]) in moved:
            n["pos"] = [float(moved[str(n["id"])][0]), float(moved[str(n["id"])][1])]
    return out
