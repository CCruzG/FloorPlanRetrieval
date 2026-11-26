"""Placement search (2026-11-20): a stage between the rule and the model. Pure: no I/O, no
globals, no model. It tries short sequences of graph tools in code and returns the candidates.

`search(base_inputs, rule_steps, max_depth=2, max_candidates=400, time_budget_s=5.0)
-> {candidates, best, evaluated, wall_s, exhausted, start, rejected}`. Each candidate:
{steps (after rule_steps), sensors, score, passes, improves (score beats the start state's),
notes, depth}. A run cut by time can differ from another; a run that ends by exhaustion or by
max_candidates is deterministic.

Start state: replay of `rule_steps`. At each depth, moves are derived from the current state:
  a. swap_rooms for each pair of rooms (whole or primary node ids) where at least one room has
     a failing check or is under the margin. Same-label pairs and hallway or storage nodes are
     skipped.
  b. set_line to the digest target (placement_digest.line_target) for each candidate line of
     each room that fails min_room_size or is under the margin and short on its smaller axis.
  c. set_connection open on an existing adjacency between a room that fails daylight and an
     open-plan partner (kitchen, living, dining), where the tool allows it (not a private room).
  d. door moves (2026-11-24): for each private room that opens onto a kitchen (kitchen_access), a
     door to an adjacent hallway or living room plus wall for the kitchen door; one move of two
     steps. They come first: they answer one failing check exactly.
  f. balcony_access (2026-11-25): for a balcony failing it, a door to a touching living, dining,
     hallway or bedroom node plus wall for its bathroom door; or open a kitchen it has a door to,
     to living or dining. First in the order.
  g. kitchen opening (2026-11-25): KIT open to a hallway and walled from living or dining (>= 1.2 m,
     `topo_sensors.kitchen_open_gaps`): open KIT to that node. Guarded: accepted only when no check
     that passes breaks and the size shortfall is not worse.
  e. assign_cell (2026-11-24): for each room failing min_room_size or kitchen_ratio, each cell a
     neighbour can give it, smallest first.
After each move the rule runs (`rule_pass(base_inputs, steps=current)`) and its accepted steps
are kept. States are deduplicated by (labels, wall t, connections). Expansion order: the
frontier of each depth is sorted best score first, without the size shortfall (with it, a swap that
passes one step later fell behind the candidate cap: test-plate-002 u1, 2026-11-25); ties keep
generation order.

Score, best first: (gates_pass, sensors passed, smaller size shortfall in m2 (2026-11-25), fewer rooms under the margin, kitchen joined by
an open edge to a living or dining primary, smaller circulation area, fewer steps). A candidate
passes when gates_pass is true and no room is under the margin (placement_agent._tight_rooms,
plan and spec given). Stops on time, candidate count or exhaustion, and after the first depth that holds a
passing candidate.
"""
import time

from . import graph_tools as G
from .placement_agent import _tight_rooms
from .placement_digest import CELL_SENSORS, EPS, _candidates, circulation_m2, donor_cells, line_target
from .room_norms import DOOR_MIN_WALL_MM, HALL_CLEAR_MM
from .placement_rule import rule_pass

OPEN_PARTNERS = {"kitchen", "living", "dining"}
SKIP_SWAP = {"hallway", "storage"}
JOIN_PARTNERS = {"living", "dining"}
# line_target adds TARGET_M (0.11 m) to the minimum edge; the hall needs only 10 mm over the clear width
G_TARGET_FIX = 0.10
GEOMETRY_ONLY = {"door_fits", "hall_width", "entrance_clear"}


def _label(n):
    return G._node_label(n)


def _room_nodes(spec):
    """-> {room_id: label node} for rooms with a whole or primary node."""
    out = {}
    for n in spec.get("nodes") or []:
        if (n.get("kind") or "whole") in ("whole", "primary"):
            out[str(n.get("room_id", n["id"]))] = n
    return out


def _room_of(spec):
    return {str(n["id"]): str(n.get("room_id", n["id"])) for n in spec.get("nodes") or []}


def _failing(state):
    """-> {check: set of room_ids} for failing checks, and the tight room ids."""
    spec, obs = state["spec"], state["observation"]
    room_of = _room_of(spec)
    fail = {}
    for c in state["sensors"]["checks"]:
        if not c["ok"]:
            fail[c["sensor"]] = {room_of.get(str(r), str(r).split("/", 1)[0])
                                 for r in c.get("failing_rooms") or []}
    tight = _tight_rooms(obs, plan=state["plan"], spec=spec)
    return fail, {room_of.get(r, r) for r in tight}, tight


def _joined(spec):
    """True when a kitchen node has an open edge (connection 2) to a living or dining node of
    kind whole or primary."""
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    for e in spec.get("adjacencies") or []:
        if e.get("connection") != 2:
            continue
        a, b = nodes.get(str(e["u"])), nodes.get(str(e["v"]))
        if a is None or b is None:
            continue
        for x, y in ((a, b), (b, a)):
            if (_label(x) == "kitchen" and _label(y) in JOIN_PARTNERS
                    and (y.get("kind") or "whole") in ("whole", "primary")):
                return True
    return False


def _key(spec):
    labels = tuple(sorted((str(n["id"]), str(n.get("label"))) for n in spec.get("nodes") or []))
    ts = tuple(sorted((str(w["id"]), None if w.get("t") is None else round(float(w["t"]), 4))
                      for e in spec.get("adjacencies") or [] for w in e.get("walls") or []))
    cons = tuple(sorted((str(e["u"]), str(e["v"]), e.get("connection", 0))
                        for e in spec.get("adjacencies") or []))
    cells = tuple(sorted((o["cell"], o["to"]) for o in spec.get("cell_overrides") or []))
    return labels, ts, cons, cells


def _score(state, n_steps):
    """-> (sort key (ascending = better), readable score dict, passes)."""
    s = state["sensors"]["summary"]
    _, _, tight = _failing(state)
    joined = _joined(state["spec"])
    circ = circulation_m2(state["observation"])
    gates = bool(s["gates_pass"])
    short = G.total_shortfall(G.size_shortfalls(state["sensors"]))
    key = (not gates, -int(s["passed"]), round(short, 1), len(tight), not joined, circ, n_steps)
    score = {"gates_pass": gates, "sensors_passed": int(s["passed"]), "sensors_total": int(s["total"]),
             "size_shortfall_m2": short, "rooms_under_margin": len(tight), "kitchen_joined": joined,
             "circulation_m2": circ, "n_steps": n_steps}
    return key, score, gates and not tight


def _swap_moves(state):
    spec = state["spec"]
    fail, tight_rooms, _ = _failing(state)
    bad = set(tight_rooms)
    for name, rooms in fail.items():
        if name not in GEOMETRY_ONLY:      # a label swap cannot change a wall length, a hall or the entrance
            bad |= rooms
    rn = _room_nodes(spec)
    ids = [r for r in rn if _label(rn[r]) not in SKIP_SWAP]
    out, seen = [], set()
    for a in ids:
        for b in ids:
            if a == b or (a not in bad and b not in bad):
                continue
            if _label(rn[a]) == _label(rn[b]):
                continue
            pair = frozenset((a, b))
            if pair in seen:
                continue
            seen.add(pair)
            x, y = sorted((str(rn[a]["id"]), str(rn[b]["id"])))
            out.append({"tool": "swap_rooms", "params": {"a": x, "b": y}})
    return sorted(out, key=lambda m: (m["params"]["a"], m["params"]["b"]))


def _line_moves(state, only=None):
    obs = state["observation"]
    fail, _, tight = _failing(state)
    mrs = {str(r) for c in state["sensors"]["checks"]
           if c["sensor"] == "min_room_size" and not c["ok"] for r in c.get("failing_rooms") or []}
    out, seen = [], set()
    for rid in sorted(mrs | set(tight)):
        if only is not None and rid not in only:
            continue
        room = obs["rooms"].get(rid)
        if not room or room.get("min_side_m") is None or room.get("min_edge_m") is None:
            continue
        if room["min_side_m"] >= room["min_edge_m"] + EPS and rid not in tight:
            continue
        axis, cands = _candidates(obs, rid, room)
        for c in cands:
            if c["line"] in seen:
                continue
            seen.add(c["line"])
            need, d, tgt = line_target(room, axis, c["coord_m"])
            if tgt is None:
                continue
            out.append({"tool": "set_line", "params": {"line": c["line"], "coord_m": round(tgt, 4)}})
    return out


AREA_TARGET_M = 0.11   # same margin as the width target (placement_digest.TARGET_M)


def _area_line_moves(state):
    """Area moves (Camilo 2026-11-27): for a room failing min_room_size on area while wide
    enough, move each free line that bounds it, on either axis, outward by the area shortfall
    over the room's length along that line, plus AREA_TARGET_M. The neighbour across the line
    gives the area (005 u2 r3: the bedroom wall x2 moves 0.56 m and the bathroom passes).
    Cell pinning keeps the rest of the plan where it is; the score judges the neighbour."""
    obs = state["observation"]
    mrs = {str(r) for c in state["sensors"]["checks"]
           if c["sensor"] == "min_room_size" and not c["ok"] for r in c.get("failing_rooms") or []}
    out, seen = [], set()
    for rid in sorted(mrs):
        room = obs["rooms"].get(rid) or {}
        area, amin, bb, pos = room.get("area_m2"), room.get("min_area_m2"), room.get("bbox_m"), room.get("pos_m")
        if None in (area, amin) or not bb or not pos or area >= amin - EPS:
            continue
        if room.get("min_side_m") is not None and room.get("min_edge_m") is not None \
                and room["min_side_m"] < room["min_edge_m"] - EPS:
            continue   # too narrow: _line_moves handles the width first
        for w in sorted(obs["walls"], key=lambda w: str(w["id"])):
            if w["degenerate"] or w["fixed"] or rid not in [str(p) for p in w["pair"]]:
                continue
            if (w["line"], rid) in seen:
                continue
            seen.add((w["line"], rid))
            length = bb[1] if w["axis"] == "x" else bb[0]   # an x wall is vertical: the room's y extent
            if not length or length <= EPS:
                continue
            shift = (amin - area) / length + AREA_TARGET_M
            npos = pos[0] if w["axis"] == "x" else pos[1]
            d = 1.0 if w["coord_m"] > npos else -1.0
            out.append({"tool": "set_line", "params": {"line": w["line"], "coord_m": round(w["coord_m"] + d * shift, 4)}})
    return out


SIZE_REPAIR_S = 20.0   # extra wall time the size repair may use after the search


def _size_failing(state):
    return {str(r) for c in state["sensors"]["checks"]
            if c["sensor"] == "min_room_size" and not c["ok"] for r in c.get("failing_rooms") or []}


def size_repair(base_inputs, steps, state, deadline, max_rounds=3):
    """Greedy size repair (Camilo 2026-11-27). Each round tries, for the rooms failing
    min_room_size, their cell moves, width line moves and area line moves, and keeps the best step
    that (a) breaks no check that passes, and (b) leaves a strict subset of the failing rooms, or
    the same rooms with a smaller size shortfall. Best = fewest failing rooms, then smaller
    shortfall, then more checks passed. -> (steps, state, log)."""
    log = []
    cur = state
    for _ in range(max_rounds):
        fail = _size_failing(cur)
        if not fail:
            break
        short = G.total_shortfall(G.size_shortfalls(cur["sensors"]))
        moves = _cell_moves(cur) + _line_moves(cur, fail) + _area_line_moves(cur)
        best = None
        for mv in moves:
            if time.perf_counter() >= deadline:
                break
            new = G.run_steps(base_inputs, steps + [mv])
            if new["stopped_at"] is not None or _passing(cur) - _passing(new):
                continue
            f2 = _size_failing(new)
            s2 = G.total_shortfall(G.size_shortfalls(new["sensors"]))
            if not (f2 < fail or (f2 == fail and s2 < short - 0.05)):
                continue
            k = (len(f2), round(s2, 2), -int(new["sensors"]["summary"]["passed"]))
            if best is None or k < best[0]:
                best = (k, mv, new)
        if best is None:
            break
        steps, cur = steps + [best[1]], best[2]
        log.append({"step": best[1], "failing": sorted(_size_failing(cur)), "shortfall_m2": best[0][1]})
    return steps, cur, log


def _open_moves(state):
    """set_connection open from a room failing daylight to any node of a kitchen, living or
    dining room, including its /circ and /nook arms (an arm is part of its room). The partner
    is judged by its room's primary label."""
    from .moves import PRIVATE_FOR_OPEN
    spec = state["spec"]
    fail, _, _ = _failing(state)
    dl = fail.get("daylight") or set()
    if not dl:
        return []
    room_of = _room_of(spec)
    rn = _room_nodes(spec)
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    out = []
    for e in spec.get("adjacencies") or []:
        if e.get("connection") == 2:
            continue
        u, v = str(e["u"]), str(e["v"])
        for a, b in ((u, v), (v, u)):
            na, nb = nodes.get(a), nodes.get(b)
            if na is None or nb is None or room_of[a] == room_of[b] or room_of[a] not in dl:
                continue
            rb = rn.get(room_of[b])
            if rb is None or _label(rb) not in OPEN_PARTNERS:
                continue
            if (na.get("kind") or "whole") not in ("whole", "primary"):
                continue
            if _label(na) in PRIVATE_FOR_OPEN or _label(rb) in PRIVATE_FOR_OPEN:
                continue
            out.append({"tool": "set_connection", "params": {"u": min(u, v), "v": max(u, v),
                                                              "type": "open"}})
            break
    return out


def _kitchen_ratio_open_moves(state):
    """kitchen_ratio fails (Camilo 2026-11-27): open the kitchen to each living or dining node it is
    adjacent to by a wall or door; an open kitchen and its living room are one space."""
    spec = state["spec"]
    fail, _, _ = _failing(state)
    if not fail.get("kitchen_ratio"):
        return []
    room_of = _room_of(spec)
    rn = _room_nodes(spec)
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    out, seen = [], set()
    for e in spec.get("adjacencies") or []:
        if e.get("connection") == 2:
            continue
        u, v = str(e["u"]), str(e["v"])
        for a, b in ((u, v), (v, u)):
            na, nb = nodes.get(a), nodes.get(b)
            ra, rb = rn.get(room_of.get(a)), rn.get(room_of.get(b))
            if None in (na, nb, ra, rb) or _label(ra) != "kitchen" or _label(rb) not in JOIN_PARTNERS:
                continue
            key = (min(u, v), max(u, v))
            if key not in seen:
                seen.add(key)
                out.append({"tool": "set_connection", "params": {"u": key[0], "v": key[1], "type": "open"}})
    return out


def _conn_map(spec):
    conn = {}
    for e in spec.get("adjacencies") or []:
        u, v = str(e["u"]), str(e["v"])
        conn.setdefault(u, {})[v] = conn.setdefault(v, {})[u] = e.get("connection", 0)
    return conn


def _step(a, b, t):
    return {"tool": "set_connection", "params": {"u": min(a, b), "v": max(a, b), "type": t}}


BALCONY_DOOR_RANK = {"living": 0, "dining": 1, "hallway": 2, "corridor": 2, "bedroom": 3,
                     "master_bedroom": 3, "study": 3}


def _balcony_moves(state):
    """For each balcony failing balcony_access (2026-11-25): a door to a touching living, dining,
    hallway or bedroom node (realised shared wall >= 1.0 m, the door minimum; order living, dining, hallway,
    bedrooms) plus a wall for each of its bathroom doors, as one move. Then the kitchen route:
    a kitchen the balcony has a door to, opened to a touching living or dining node (>= 1.2 m)."""
    chk = next((c for c in state["sensors"]["checks"] if c["sensor"] == "balcony_access"), None)
    if not chk or chk["ok"]:
        return []
    spec, plan = state["spec"], state["plan"]
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    room_of = _room_of(spec)
    conn = _conn_map(spec)
    doors, kitchens = [], []
    for b in sorted(str(r) for r in chk.get("failing_rooms") or []):
        if b not in nodes:
            continue
        walls = [_step(b, n, "wall") for n in sorted(conn.get(b, {}))
                 if conn[b][n] and n in nodes and _label(nodes[n]) == "bathroom"]
        cands = []
        for n, c in conn.get(b, {}).items():
            if n not in nodes or room_of[n] == room_of[b] or c:
                continue
            rank = BALCONY_DOOR_RANK.get(_label(nodes[n]))
            if rank is None or G.connection_wall_problem(spec, plan, {"u": b, "v": n, "type": "door"}):
                continue
            cands.append((rank, n))
        doors += [[_step(b, n, "door")] + walls for _, n in sorted(cands)]
        for n, c in sorted(conn.get(b, {}).items()):
            if not c or n not in nodes or _label(nodes[n]) != "kitchen":
                continue
            for m, cm in sorted(conn.get(n, {}).items()):
                if (m in nodes and _label(nodes[m]) in JOIN_PARTNERS and cm != 2
                        and room_of[m] != room_of[n]
                        and not G.connection_wall_problem(spec, plan, {"u": n, "v": m, "type": "open"})):
                    kitchens.append([_step(n, m, "open")])
    return doors + kitchens


def _kitchen_open_moves(state):
    """KIT open to a hallway and walled from a living or dining node it touches by >= 1.2 m
    (topo_sensors.kitchen_open_gaps): open KIT to that node. Offered even when daylight passes;
    the search accepts it only when no passing check breaks and the size shortfall is not worse."""
    from .topo_sensors import kitchen_open_gaps
    spec = state["spec"]
    conn = _conn_map(spec)
    out = []
    for g in kitchen_open_gaps(state["plan"], G._mm_per_unit(spec)):
        k, o = str(g["kitchen"]), str(g["partner"])
        if k in conn and o in conn[k] and conn[k][o] != 2:
            out.append([_step(k, o, "open")])
    return out


def _door_moves(state):
    """One move (a list of steps) per (room failing kitchen_access, adjacent hallway, then living
    or dining node): door to that node, wall for each kitchen door. When the room already has a
    door to such a node, the move is only the wall. With several failing rooms, a move that
    takes the first option of each comes first."""
    chk = next((c for c in state["sensors"]["checks"] if c["sensor"] == "kitchen_access"), None)
    if not chk or chk["ok"]:
        return []
    spec = state["spec"]
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    rank = {"hallway": 0, "corridor": 0, "entrance": 0, "living": 1, "dining": 1}
    conn = {}
    for e in spec.get("adjacencies") or []:
        u, v = str(e["u"]), str(e["v"])
        conn.setdefault(u, {})[v] = conn.setdefault(v, {})[u] = e.get("connection", 0)

    def step(a, b, t):
        return {"tool": "set_connection", "params": {"u": min(a, b), "v": max(a, b), "type": t}}
    by_room = {}
    for rid, kid in chk.get("pairs") or []:
        by_room.setdefault(str(rid), []).append(str(kid))
    out, first = [], []
    for rid, kitchens in sorted(by_room.items()):
        walls = [step(rid, k, "wall") for k in kitchens if conn.get(rid, {}).get(k)]
        partners = sorted((rank[_label(nodes[b])], b) for b in conn.get(rid, {})
                          if b in nodes and _label(nodes[b]) in rank)
        if any(conn[rid][b] for _, b in partners):
            opts = [walls]
        else:
            opts = [[step(rid, b, "door")] + walls for _, b in partners]
        opts = [o for o in opts if o]
        out += opts
        first.append(opts[0] if opts else None)
    if len(first) > 1 and all(first):     # every failing room's first option, as one move
        out.insert(0, [s for o in first for s in o])
    return out


def _door_fit_moves(state):
    """-> [(move, guarded)] for each door_fits failure (door edge on a wall under the door minimum).
    Per pair: (1) a private room gets its door to another touching hallway, living or dining node
    (shared wall >= DOOR_MIN_WALL_MM) and a wall for the failing one, as one move; (2) the door
    becomes a wall, guarded: accepted only when no passing check breaks (access_typed and
    reachability keep both rooms reachable); (3) widen the shared wall: set_line on a free line
    that ends the wall, moved outward by the missing length plus 20 mm."""
    chk = next((c for c in state["sensors"]["checks"] if c["sensor"] == "door_fits"), None)
    if not chk or chk["ok"]:
        return []
    spec, plan, obs = state["spec"], state["plan"], state["observation"]
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    room_of = _room_of(spec)
    conn = _conn_map(spec)
    rank = {"hallway": 0, "corridor": 0, "living": 1, "dining": 1}
    private = {"bedroom", "master_bedroom", "study", "bathroom"}
    doors, walls, widen = [], [], []
    for u, v, seg in chk.get("pairs") or []:
        u, v = str(u), str(v)
        if u not in nodes or v not in nodes:
            continue
        for x, other in ((u, v), (v, u)):
            if _label(nodes[x]) not in private:
                continue
            cands = []
            for n, c in conn.get(x, {}).items():
                if n == other or n not in nodes or room_of[n] == room_of[x] or c == 1:
                    continue
                r = rank.get(_label(nodes[n]))
                if r is None or G.connection_wall_problem(spec, plan, {"u": x, "v": n, "type": "door"}):
                    continue
                cands.append((r, n))
            doors += [[_step(x, n, "door"), _step(x, other, "wall")] for _, n in sorted(cands)]
        walls.append([_step(u, v, "wall")])
        widen += _widen_moves(state, u, v, seg)
    return ([(m, False) for m in doors] + [(m, True) for m in walls] + [(m, False) for m in widen])


def _widen_moves(state, u, v, seg_mm):
    """set_line moves that lengthen the shared wall of rooms u and v (plan polygons) to the door
    minimum: for each free line perpendicular to the wall that stands at an end of it, outward by the
    missing length plus 20 mm, within the line's range."""
    from shapely.geometry import Polygon as SP
    from .doors import _straight_pieces
    plan, obs = state["plan"], state["observation"]
    polys = {str(r["id"]): r["polygon"] for r in plan.get("rooms") or [] if r.get("polygon")}
    if u not in polys or v not in polys:
        return []
    mm = G._mm_per_unit(state["spec"])
    m_per = mm / 1000.0
    tol = 1e-7
    shared = SP(polys[u]).buffer(0).exterior.intersection(SP(polys[v]).buffer(0).exterior.buffer(tol))
    pieces = _straight_pieces(shared)
    if not pieces:
        return []
    a, b = max(pieces, key=lambda p: ((p[1][0] - p[0][0]) ** 2 + (p[1][1] - p[0][1]) ** 2))
    horiz = abs(b[1] - a[1]) <= abs(b[0] - a[0])
    axis, ai = ("x", 0) if horiz else ("y", 1)
    ends = sorted((a[ai] * m_per, b[ai] * m_per))
    missing = DOOR_MIN_WALL_MM / 1000.0 - (ends[1] - ends[0]) + 0.02
    out = []
    for name, ln in sorted((obs.get("lines") or {}).items()):
        if ln["axis"] != axis or ln["fixed"] or ln["range_empty"] or ln["coord_m"] is None:
            continue
        for end, d in ((ends[0], -1.0), (ends[1], 1.0)):
            if abs(ln["coord_m"] - end) > 0.02:
                continue
            lo, hi = ln["range_m"]
            tgt = min(max(ln["coord_m"] + d * missing, lo), hi)
            if (tgt - ln["coord_m"]) * d < missing - 0.02 - 1e-6:
                continue                     # the range stops short of the length needed
            out.append([{"tool": "set_line", "params": {"line": name, "coord_m": round(tgt, 4)}}])
    return out


def _slide_moves(state):
    """slide_entrance to the middle of each stretch of the corridor edge inside one room, when
    entrance_clear or entrance_valid fails. Order: hallway, living or dining, kitchen (as
    `graph_tools.entrance_stretches` ranks them), nearer first. A stretch at the current position is
    left out."""
    bad = {c["sensor"] for c in state["sensors"]["checks"] if not c["ok"]}
    if not bad & {"entrance_clear", "entrance_valid"}:
        return []
    cur = G.entrance_at_m(state["spec"])
    out = []
    for r in G.entrance_stretches(state["spec"], state["plan"]):
        if cur is not None and abs(r["at_m"] - cur) < 0.005:
            continue
        out.append({"tool": "slide_entrance", "params": {"at_m": r["at_m"]}})
    return out


def _hall_width_moves(state):
    """For each hall failing hall_width: set_line on a free line the hall ends at, moved away from the
    hall node by the missing clear width plus 10 mm (the hall widens). assign_cell moves for a failing hall
    come from `_cell_moves`."""
    chk = next((c for c in state["sensors"]["checks"] if c["sensor"] == "hall_width"), None)
    if not chk or chk["ok"]:
        return []
    obs = state["observation"]
    lines = []
    seen = set()
    for hid in sorted(str(r) for r in chk.get("failing_rooms") or []):
        room = obs["rooms"].get(hid)
        if not room or room.get("bbox_m") is None:
            continue
        clear = (chk.get("clear_mm") or {}).get(hid, chk.get("clear_mm", {}).get(str(hid)))
        clear_m = (clear if clear is not None else room["min_side_m"] * 1000.0) / 1000.0
        axis, cands = _candidates(obs, hid, room)
        r2 = dict(room, min_edge_m=HALL_CLEAR_MM / 1000.0 - G_TARGET_FIX, min_side_m=clear_m)
        for c in cands or []:
            if c["line"] in seen:
                continue
            seen.add(c["line"])
            need, d, tgt = line_target(r2, axis, c["coord_m"])
            if tgt is not None:
                lines.append({"tool": "set_line", "params": {"line": c["line"], "coord_m": round(tgt, 4)}})
    return lines            # cells a neighbour can give come from _cell_moves (hall_width is a CELL_SENSOR)


def _cell_moves(state):
    """assign_cell for each cell a neighbour can give to a room failing min_room_size or
    kitchen_ratio, smallest cell first. A kitchen over the ratio does not receive."""
    obs, by = state["observation"], {}
    for c in state["sensors"]["checks"]:
        if not c["ok"] and c["sensor"] in CELL_SENSORS:
            for r in c.get("failing_rooms") or []:
                by.setdefault(str(r), set()).add(c["sensor"])
    out = []
    for rid, why in by.items():
        lab = (obs["rooms"].get(rid) or {}).get("label")
        if lab is None or (why == {"kitchen_ratio"} and lab == "kitchen"):
            continue
        out += [(c["area_m2"], cid, rid) for cid, c in donor_cells(obs, rid)]
    return [{"tool": "assign_cell", "params": {"cell": cid, "to": rid}} for _, cid, rid in sorted(out)]


ENTRANCE_SWAP_BUDGET = 0.35   # share of the time budget the entrance swap may use


def _balcony_door_prefix(state, involved):
    """Doors that give a balcony whose door goes to a node of the swap (`involved`: node ids; the
    swap may turn that partner into a bathroom and wall the door) another access (living, dining, hallway or
    bedroom, as `_balcony_moves` ranks them), to put before the swap_rooms:
    the access guard (graph_tools.access_regression) rejects a swap that leaves the balcony
    unreachable, and the guard is kept (2026-11-26, dev/demo). -> [step] (first ranked door per balcony)."""
    spec, plan = state["spec"], state["plan"]
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    room_of = _room_of(spec)
    conn = _conn_map(spec)
    out = []
    for b, nb in sorted(nodes.items()):
        if _label(nb) != "balcony":
            continue
        if not any(c and n in involved for n, c in conn.get(b, {}).items()):
            continue
        cands = []
        for n, c in conn.get(b, {}).items():
            if n not in nodes or room_of[n] == room_of[b] or c or n in involved:
                continue
            rank = BALCONY_DOOR_RANK.get(_label(nodes[n]))
            if rank is None or G.connection_wall_problem(spec, plan, {"u": b, "v": n, "type": "door"}):
                continue
            cands.append((rank, n))
        if cands:
            out.append(_step(b, sorted(cands)[0][1], "door"))
    return out


def _entrance_swaps(base_inputs, steps, start, deadline):
    """Entrance swap (2026-11-26): when entrance_valid fails, swap the entry room with each other
    room that is not a balcony (hallway and storage nodes keep their labels), or with it plus the
    kitchen opening: a kitchen that lands on the entry room is opened to each adjacent living or
    dining node (kitchen and living stay one room, and a kitchen is a transit room). Each candidate
    goes through `_repair` and the sensors. The best state that beats `start` by the keep-best rule
    (`placement_agent.beats`) wins; ties go to the score key. -> (steps, state, n_tried) or None."""
    from .placement_agent import beats
    fail, _, _ = _failing(start)
    entry = fail.get("entrance_valid")
    if not entry:
        return None
    spec = start["spec"]
    rn = _room_nodes(spec)
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    room_of = _room_of(spec)
    base_sum = _summary(start)
    best, tried = None, 0
    for er in sorted(entry):
        a = rn.get(er)
        if a is None or _label(a) in SKIP_SWAP:
            continue
        for xr in sorted(rn):
            x = rn[xr]
            if xr == er or _label(x) in SKIP_SWAP or _label(x) == "balcony" or _label(x) == _label(a):
                continue
            if time.perf_counter() >= deadline:
                break
            sw = {"tool": "swap_rooms", "params": {"a": min(str(a["id"]), str(x["id"])),
                                                   "b": max(str(a["id"]), str(x["id"]))}}
            pre = []
            sstate = G.run_steps(base_inputs, steps + [sw])
            if sstate["stopped_at"] is not None:      # the access guard: give the balcony a door first
                pre = _balcony_door_prefix(start, {str(a["id"]), str(x["id"])})
                if not pre:
                    continue
                sstate = G.run_steps(base_inputs, steps + pre + [sw])
                if sstate["stopped_at"] is not None:
                    continue
            variants = [pre + [sw]]
            if _label(x) == "kitchen":     # the kitchen lands on the entry room: open it to living or dining
                if True:
                    sspec = sstate["spec"]
                    snodes = {str(n["id"]): n for n in sspec.get("nodes") or []}
                    kit = str(a["id"])      # the node id that now carries the kitchen label (ids stay)
                    for e in sspec.get("adjacencies") or []:
                        u, v = str(e["u"]), str(e["v"])
                        if kit not in (u, v) or e.get("connection") == 2:
                            continue
                        o = v if u == kit else u
                        if _label(snodes[o]) in JOIN_PARTNERS and (snodes[o].get("kind") or "whole") in ("whole", "primary"):
                            variants.append(pre + [sw, _step(kit, o, "open")])
            for v in variants:
                if time.perf_counter() >= deadline:
                    break
                tried += 1
                rsteps, new = _repair(base_inputs, steps + v)
                if new is None or not beats(base_sum, _summary(new)):
                    continue
                key, _, _ = _score(new, len(rsteps))
                if best is None or key < best[0]:
                    best = (key, rsteps, new)
    return None if best is None else (best[1], best[2], tried)


def _passing(state):
    return {c["sensor"] for c in state["sensors"]["checks"] if c["ok"]}


def _repair(base_inputs, steps, max_rounds=3):
    """rule_pass, then the first balcony move that fixes balcony_access (2026-11-25; without it a
    label swap that walls a bathroom door left the balcony for depth 2, and the search cut lost
    three passes), then lift rooms under the margin (those passing min_room_size, and those the rule left failing): set_line to
    the digest target, kept only when no passing check breaks and the under-margin count or
    the worst margin improves; rule_pass again after each lift. -> (steps, state | None)."""
    rp = rule_pass(base_inputs, steps=steps)
    if (rp["handover"] or {}).get("reason") == "input_rejected":
        return None, None
    steps = rp["steps"]
    cur = G.run_steps(base_inputs, steps)
    if cur["stopped_at"] is not None:
        return None, None
    for mv in _balcony_moves(cur):      # a balcony that fails balcony_access: first move that helps
        new = G.run_steps(base_inputs, steps + mv)
        if (new["stopped_at"] is None and not _passing(cur) - _passing(new)
                and "balcony_access" in _passing(new)
                and not G.size_worse(G.size_shortfalls(cur["sensors"]), G.size_shortfalls(new["sensors"]))):
            steps, cur = steps + mv, new
            break
    for _ in range(max_rounds):
        _, _, tight = _failing(cur)
        if not tight:
            break
        only = set(tight)  # also rooms the rule left failing min_room_size
        worst = min(m["side_margin_m"] for m in tight.values())
        done = False
        for mv in _line_moves(cur, only):
            new = G.run_steps(base_inputs, steps + [mv])
            if (new["stopped_at"] is not None or _passing(cur) - _passing(new)
                    or G.size_worse(G.size_shortfalls(cur["sensors"]), G.size_shortfalls(new["sensors"]))):
                continue
            _, _, t2 = _failing(new)
            w2 = min((m["side_margin_m"] for m in t2.values()), default=1.0)
            if len(t2) < len(tight) or (len(t2) == len(tight) and w2 > worst + EPS):
                rp2 = rule_pass(base_inputs, steps=steps + [mv])
                new2 = G.run_steps(base_inputs, rp2["steps"])
                if new2["stopped_at"] is None and not (_passing(cur) - _passing(new2)):
                    steps, cur, done = rp2["steps"], new2, True
                    break
        if not done:
            break
    return steps, cur


def hall_cleanup(base_inputs, steps, max_rounds=4):
    """Hall cleanup pass (Camilo 2026-11-25). For each excess hall part (`topo_sensors.hall_measures`:
    short side over 2.0 m, or serves at most one room by door and is open to living or dining) try
    absorb_hall; when the hall touches a living or dining node by >= 1.2 m without an open edge, also
    try opening that edge first. After an absorption retry the balcony move and the kitchen opening
    moves; when the hall cannot be absorbed (not open to living or dining) the retry alone is tried. A result is kept only when no check that passed fails, the room sizes are not worse, the
    count of checks passed does not fall and a state that passed (gates, nothing under the margin)
    still does. Runs on units that already pass too. -> (steps, state, info); info = {excess, tried,
    kept} lists of hall ids / {hall, steps}. Never raises on a rejected step."""
    from .topo_sensors import hall_measures
    cur = G.run_steps(base_inputs, steps)
    info = {"excess": 0, "tried": [], "kept": []}
    if cur["stopped_at"] is not None:
        return steps, cur, info
    mm = G._mm_per_unit(cur["spec"])
    tried = set()

    def search_pass(st):
        _, _, tight = _failing(st)
        return bool(st["sensors"]["summary"]["gates_pass"]) and not tight
    for _ in range(max_rounds):
        halls = [h for h in hall_measures(cur["plan"], mm) if h["excess"]]
        if _ == 0:
            info["excess"] = len(halls)
        halls = [h for h in halls if h["hall"] not in tried]
        if not halls:
            break
        h = halls[0]
        tried.add(h["hall"])
        info["tried"].append(h["hall"])
        hid = str(h["hall"])
        variants = [[{"tool": "absorb_hall", "params": {"hall": hid}}]]
        for n in sorted(_conn_map(cur["spec"]).get(hid, {}), key=str):
            nodes = {str(x["id"]): x for x in cur["spec"]["nodes"]}
            if (_conn_map(cur["spec"])[hid][n] != 2 and n in nodes and _label(nodes[n]) in JOIN_PARTNERS
                    and (nodes[n].get("kind") or "whole") in ("whole", "primary")
                    and not G.connection_wall_problem(cur["spec"], cur["plan"], {"u": hid, "v": n, "type": "open"})):
                variants.append([_step(hid, n, "open"), {"tool": "absorb_hall", "params": {"hall": hid}}])
        variants.append([])                       # last: no absorption, only the retried moves
        for var in variants:
            st = G.run_steps(base_inputs, steps + var)
            if st["stopped_at"] is not None:
                continue
            new_steps = steps + var
            for mv in _balcony_moves(st):         # retry the balcony and kitchen moves on the new state
                nw = G.run_steps(base_inputs, new_steps + mv)
                if (nw["stopped_at"] is None and not _passing(st) - _passing(nw) and "balcony_access" in _passing(nw)
                        and not G.size_worse(G.size_shortfalls(st["sensors"]), G.size_shortfalls(nw["sensors"]))):
                    new_steps, st = new_steps + mv, nw
                    break
            for mv in _kitchen_open_moves(st):
                nw = G.run_steps(base_inputs, new_steps + mv)
                if (nw["stopped_at"] is None and not _passing(st) - _passing(nw)
                        and not G.size_worse(G.size_shortfalls(st["sensors"]), G.size_shortfalls(nw["sensors"]))):
                    new_steps, st = new_steps + mv, nw
            if len(new_steps) == len(steps):
                continue
            ok = (not _passing(cur) - _passing(st)
                  and not G.size_worse(G.size_shortfalls(cur["sensors"]), G.size_shortfalls(st["sensors"]))
                  and st["sensors"]["summary"]["passed"] >= cur["sensors"]["summary"]["passed"]
                  and (not search_pass(cur) or search_pass(st)))
            if ok:
                info["kept"].append({"hall": hid, "absorbed": any(x["tool"] == "absorb_hall" for x in var),
                                     "steps": new_steps[len(steps):]})
                steps, cur = new_steps, st
                break
    return steps, cur, info


def _tagged_moves(state):
    """-> [(move, guarded)]: the moves in a fixed order. A guarded move is accepted by the search
    only when no check that passes in `state` breaks and the size shortfall is not worse."""
    return ([(m, False) for m in _balcony_moves(state)] + [(m, False) for m in _slide_moves(state)]
            + _door_fit_moves(state) + [(m, False) for m in _door_moves(state)]
            + [(m, False) for m in _swap_moves(state)] + [(m, False) for m in _line_moves(state)]
            + [(m, False) for m in _area_line_moves(state)]
            + [(m, False) for m in _open_moves(state)]
            + [(m, False) for m in _kitchen_ratio_open_moves(state)]
            + [(m, True) for m in _kitchen_open_moves(state)]
            + [(m, False) for m in _hall_width_moves(state)]
            + [(m, False) for m in _cell_moves(state)])


def moves(state):
    """Moves derived from `state` (a run_steps result), in a fixed order: balcony doors, kitchen
    doors, swaps, lines, opens, kitchen openings, cells. A move is one step, or a list of steps.
    Cells come last: earlier, they used up the candidate cap before a swap that passes
    (test-plate-002 u1, 2026-11-24)."""
    return [m for m, _ in _tagged_moves(state)]


def _notes(state, steps_new):
    fail, _, tight = _failing(state)
    notes = [f"{s['tool']} {s['params']}" for s in steps_new]
    if fail:
        notes.append("failing: " + ", ".join(f"{k} {sorted(v)}" for k, v in sorted(fail.items())))
    if tight:
        notes.append("under margin: " + ", ".join(f"{r} {m['side_margin_m']:+.2f} m"
                                                  for r, m in sorted(tight.items())))
    return notes


def _summary(state):
    s = G._summary(state["sensors"])
    return {"passed": s["passed"], "total": s["total"], "gates_pass": s["gates_pass"],
            "shortfalls": s["shortfalls"],
            "failing": [{"sensor": c["sensor"], "failing_rooms": [str(r) for r in c["failing_rooms"]]}
                        for c in s["failing"]]}


def passes_now(out):
    return any(c["passes"] for _, _, c in out)


def search(base_inputs, rule_steps, max_depth=2, max_candidates=400, time_budget_s=5.0):
    t0 = time.perf_counter()
    rule_steps = [dict(s) for s in rule_steps or []]
    n0 = len(rule_steps)
    start = G.run_steps(base_inputs, rule_steps)
    skey, sscore, spass = _score(start, 0)
    seen = {_key(start["spec"])}
    out, evaluated, rejected = [], 0, 0
    frontier = [(skey, rule_steps, start)]
    stop = False
    ent = _entrance_swaps(base_inputs, rule_steps, start, t0 + ENTRANCE_SWAP_BUDGET * time_budget_s)
    ent_info = {"tried": 0, "kept": None, "wall_s": 0.0}
    if ent is not None:
        ent_info["tried"] = ent[2]
        steps1, st1 = ent[0], ent[1]
        k1 = _key(st1["spec"])
        seen.add(k1)
        key1, score1, passes1 = _score(st1, len(steps1) - n0)
        added1 = steps1[n0:]
        out.append((key1, 0, {"steps": added1, "sensors": _summary(st1), "score": score1,
                              "passes": passes1, "improves": key1 < skey, "notes": _notes(st1, added1),
                              "depth": 0}))
        ent_info["kept"] = added1
        frontier = [(key1, steps1, st1)]
    ent_info["wall_s"] = round(time.perf_counter() - t0, 3)
    max_d = 0 if passes_now(out) else max_depth   # the swap already passes: no deeper search

    def over():
        return (time.perf_counter() - t0 >= time_budget_s) or evaluated >= max_candidates

    for depth in range(1, max_d + 1):
        nxt = []
        for _, steps, state in frontier:
            for mv, guarded in _tagged_moves(state):
                if over():
                    stop = True
                    break
                rsteps, new = _repair(base_inputs, steps + (mv if isinstance(mv, list) else [mv]))
                if new is None:
                    rejected += 1
                    continue
                if guarded and (_passing(state) - _passing(new)
                                or G.size_worse(G.size_shortfalls(state["sensors"]),
                                                G.size_shortfalls(new["sensors"]))):
                    rejected += 1
                    continue
                rp = {"steps": rsteps}
                k = _key(new["spec"])
                if k in seen:
                    continue
                seen.add(k)
                evaluated += 1
                key, score, passes = _score(new, len(rp["steps"]) - n0)
                added = rp["steps"][n0:]
                cand = {"steps": added, "sensors": _summary(new), "score": score,
                        "passes": passes, "improves": key < skey, "notes": _notes(new, added),
                        "depth": depth}
                out.append((key, len(out), cand))
                nxt.append((key[:2] + key[3:], rp["steps"], new))
            if stop:
                break
        if stop:
            break
        if any(c["passes"] for _, _, c in out):
            break  # a passing candidate at this depth: deeper levels only add steps
        nxt.sort(key=lambda x: x[0])
        frontier = nxt
        if not frontier:
            break
    exhausted = not stop
    # Size repair (Camilo 2026-11-27): greedy, room by room, from the start and from the best state.
    size_info = []
    seeds = [(rule_steps, start)]
    if out:
        b0 = min(out, key=lambda x: (x[0], x[1]))[2]
        seeds.append((rule_steps + b0["steps"], None))
    for steps0, st0 in seeds:
        if time.perf_counter() - t0 >= time_budget_s + SIZE_REPAIR_S:
            break
        st0 = st0 or G.run_steps(base_inputs, steps0)
        steps1, st1, log = size_repair(base_inputs, steps0, st0, t0 + time_budget_s + SIZE_REPAIR_S)
        size_info.append({"from": len(steps0) - n0, "kept": [s for s in steps1[len(steps0):]], "log": log})
        if st1 is None or len(steps1) == len(steps0):
            continue
        k = _key(st1["spec"])
        if k in seen:
            continue
        seen.add(k)
        key, score, passes = _score(st1, len(steps1) - n0)
        added = steps1[n0:]
        out.append((key, len(out), {"steps": added, "sensors": _summary(st1), "score": score,
                                    "passes": passes, "improves": key < skey,
                                    "notes": _notes(st1, added), "depth": "size_repair"}))
    out.sort(key=lambda x: (x[0], x[1]))
    cands = [c for _, _, c in out]
    return {"candidates": cands, "best": cands[0] if cands else None, "evaluated": evaluated,
            "wall_s": round(time.perf_counter() - t0, 3), "exhausted": exhausted,
            "rejected": rejected, "entrance_swap": ent_info, "size_repair": size_info,
            "start": {"score": sscore, "passes": spass, "sensors": _summary(start)}}
