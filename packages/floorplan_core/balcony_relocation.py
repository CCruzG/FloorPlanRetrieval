"""Balcony relocation (Camilo 2026-11-27). Pure: no I/O, no model.

When balcony_frontage fails (a balcony touches the facade by a short side only), the balcony is
moved to the facade front of another room: every room on the facade is a host candidate except
bathrooms, halls, storage and balconies, and a room with two (or more) facade faces is tried on
each face. The old balcony area goes to the rooms around it (nearest-node assignment once the
balcony node leaves). A candidate is kept when balcony_frontage passes, the host keeps its own
minimum, and no check that passed before fails. If no host works, the balcony is not placed: it
joins the room it opens to (as a nook), the programme check then fails and flags the unit, and the
unit is still drawn.

The move is a sequence of graph tools (recorded and replayable):
  move_node (balcony to the middle of the host's facade run, half a depth in), set_adjacency
  balcony-host (wall parallel to the facade), set_adjacency false for the balcony's other links,
  set_connection balcony-host door, set_t (the new wall `DEPTH_M` in from the facade).

`relocate(base_inputs, steps, state)` -> (steps, state, info).
"""
from shapely.geometry import LineString, Polygon, box

from . import graph_tools as G
from .room_norms import MINIMUM_SIZES

DEPTHS_M = (1.5, 1.2)          # balcony depth tried, deepest first (balcony min edge 1.2 m)
MIN_RUN_M = 2.5                # a facade run shorter than this cannot hold a 4 m2 balcony at 1.5 m
NOT_HOSTS = {"bathroom", "balcony", "hallway", "corridor", "storage"}


def _check(state, name):
    return next((c for c in state["sensors"]["checks"] if c["sensor"] == name), None)


def _passing(state):
    return {c["sensor"] for c in state["sensors"]["checks"] if c["ok"]}


def _mins(label):
    m = MINIMUM_SIZES.get(label) or {}
    return (m.get("min_edge") or 0) / 1000.0, (m.get("area") or 0) / 1e6


def _faces(state, rid, k):
    """External facade runs of a realised room: [(edge index, run LineString in metres, horizontal)]."""
    sp = state["spec"]
    bnd = [(x * k, y * k) for x, y in sp["boundary"]]
    et = sp.get("edge_types") or []
    room = next((r for r in state["plan"]["rooms"] if str(r["id"]) == rid), None)
    if not room or not room.get("polygon") or len(et) != len(bnd):
        return []
    P = Polygon([(x * k, y * k) for x, y in room["polygon"]]).buffer(0)
    out = []
    for i, t in enumerate(et):
        if t != "external":
            continue
        a, b = bnd[i], bnd[(i + 1) % len(bnd)]
        seg = LineString([a, b])
        if seg.length < 1e-6:
            continue
        run = P.boundary.intersection(seg.buffer(0.02))
        if run.is_empty or run.length < MIN_RUN_M:
            continue
        out.append((i, run, abs(b[1] - a[1]) < 1e-6, P))
    return out


def _host_keeps_minimum(P, run, horizontal, inward, depth, label):
    x0, y0, x1, y1 = run.bounds
    if horizontal:
        f = y0
        strip = box(x0, min(f, f + inward * depth), x1, max(f, f + inward * depth))
    else:
        f = x0
        strip = box(min(f, f + inward * depth), y0, max(f, f + inward * depth), y1)
    bal = strip.intersection(P)
    rest = P.difference(strip)
    if rest.is_empty or bal.area < 4.0 - 1e-6:
        return False
    rb = rest.envelope.bounds
    min_edge, min_area = _mins(label)
    return min(rb[2] - rb[0], rb[3] - rb[1]) >= min_edge - 1e-6 and rest.area >= min_area - 1e-6


def _sequence(state, bal, host, run, horizontal, inward, depth, k):
    """relocate_balcony params for `bal` on `host`'s facade run, or None when the host node sits in
    the strip or the wall split is out of range."""
    nodes = {str(n["id"]): n for n in state["spec"]["nodes"]}
    hn = nodes.get(host)
    if hn is None:
        return None
    x0, y0, x1, y1 = run.bounds
    mid = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    face = _face_coord(state, run, horizontal, k)
    if horizontal:
        ai, axis = 1, "y"
        pos = (mid[0], face + inward * depth / 2.0)
    else:
        ai, axis = 0, "x"
        pos = (face + inward * depth / 2.0, mid[1])
    target = face + inward * depth                     # the new wall, metres
    host_c = hn["pos"][ai] * k
    if (host_c - target) * inward <= 0.05:            # the host node sits in the strip
        return None
    bal_c = pos[ai]
    t = (target - bal_c) / (host_c - bal_c)            # wall coord = bal + t (host - bal), after the move
    if not (0.03 <= t <= 0.97):
        return None
    return {"balcony": bal, "host": host, "axis": axis, "t": round(t, 6), "pos": [pos[0] / k, pos[1] / k]}


def _face_coord(state, run, horizontal, k):
    """The facade coordinate (m) of a run: the boundary edge it lies on, not the run's bounds."""
    bnd = [(x * k, y * k) for x, y in state["spec"]["boundary"]]
    c = run.centroid
    best = None
    for i in range(len(bnd)):
        a, b = bnd[i], bnd[(i + 1) % len(bnd)]
        if horizontal and abs(a[1] - b[1]) < 1e-6:
            d = abs(c.y - a[1])
            v = a[1]
        elif not horizontal and abs(a[0] - b[0]) < 1e-6:
            d = abs(c.x - a[0])
            v = a[0]
        else:
            continue
        if best is None or d < best[0]:
            best = (d, v)
    return best[1] if best else (run.bounds[1] if horizontal else run.bounds[0])


def _wall_between(state, a, b):
    for adj in state["spec"].get("adjacencies") or []:
        if {str(adj["u"]), str(adj["v"])} == {a, b} and adj.get("walls"):
            return adj, adj["walls"][0]
    return None, None


def _opens_to(state, bal):
    """The room the balcony opens to: a door or open link first, else any link."""
    adjs = [a for a in state["spec"].get("adjacencies") or [] if bal in (str(a["u"]), str(a["v"]))]
    adjs.sort(key=lambda a: (a.get("connection") not in (1, 2), str(a["u"]), str(a["v"])))
    for a in adjs:
        return str(a["v"]) if str(a["u"]) == bal else str(a["u"])
    return None


def relocate(base_inputs, steps, state):
    """-> (steps, state, info). info: tried (per host, face, depth), kept {balcony, host, edge, depth},
    dropped {balcony, into}."""
    info = {"tried": [], "kept": None, "dropped": None}
    fr = _check(state, "balcony_frontage")
    if fr is None or fr["ok"]:
        return steps, state, info
    k = G._mm_per_unit(state["spec"]) / 1000.0
    labels = {str(r["id"]): r.get("type") for r in state["plan"]["rooms"]}
    for bal in [str(b) for b in fr.get("failing_rooms") or []]:
        before = _passing(state)
        best = None
        for host, lab in sorted(labels.items()):
            if lab in NOT_HOSTS or host == bal:
                continue
            for i, run, horizontal, P in _faces(state, host, k):
                c = P.centroid
                face_c = _face_coord(state, run, horizontal, k)
                inward = 1.0 if ((c.y if horizontal else c.x) > face_c) else -1.0
                for depth in DEPTHS_M:
                    if not _host_keeps_minimum(P, run, horizontal, inward, depth, lab):
                        info["tried"].append({"host": host, "edge": i, "depth": depth, "result": "host under minimum"})
                        continue
                    prm = _sequence(state, bal, host, run, horizontal, inward, depth, k)
                    if prm is None:
                        info["tried"].append({"host": host, "edge": i, "depth": depth, "result": "geometry"})
                        continue
                    step = {"tool": "relocate_balcony", "params": prm}
                    st2 = G.run_steps(base_inputs, steps + [step])
                    if st2["stopped_at"] is not None:
                        rej = next((l["rejected"] for l in st2["log"] if l.get("rejected")), "rejected")
                        info["tried"].append({"host": host, "edge": i, "depth": depth, "result": rej})
                        continue
                    f2 = _check(st2, "balcony_frontage")
                    broke = (before - {"balcony_frontage"}) - _passing(st2)
                    ok = f2 is not None and bal not in [str(x) for x in f2.get("failing_rooms") or []] and not broke
                    info["tried"].append({"host": host, "edge": i, "depth": depth,
                                          "result": "ok" if ok else f"breaks {sorted(broke)}" if broke else "frontage still fails",
                                          "passed": st2["sensors"]["summary"]["passed"]})
                    if ok:
                        key = (st2["sensors"]["summary"]["passed"], depth)
                        if best is None or key > best[0]:
                            best = (key, step, st2, host, i, depth)
                    break   # the deepest depth the geometry allows on this face
        if best is not None:
            steps, state = steps + [best[1]], best[2]
            info["kept"] = {"balcony": bal, "host": best[3], "edge": best[4], "depth": best[5]}
            continue
        into = _opens_to(state, bal)
        if into is None:
            continue
        step = {"tool": "drop_balcony", "params": {"balcony": bal, "into": into}}
        st2 = G.run_steps(base_inputs, steps + [step])
        if st2["stopped_at"] is None:
            steps, state = steps + [step], st2
            info["dropped"] = {"balcony": bal, "into": into}
        else:
            info["dropped"] = {"balcony": bal, "into": into, "rejected": next(
                (l["rejected"] for l in st2["log"] if l.get("rejected")), "rejected")}
    return steps, state, info
