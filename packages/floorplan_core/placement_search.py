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
from .placement_rule import rule_pass

OPEN_PARTNERS = {"kitchen", "living", "dining"}
SKIP_SWAP = {"hallway", "storage"}
JOIN_PARTNERS = {"living", "dining"}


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
    for rooms in fail.values():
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


def _passing(state):
    return {c["sensor"] for c in state["sensors"]["checks"] if c["ok"]}


def _repair(base_inputs, steps, max_rounds=3):
    """rule_pass, then lift rooms under the margin (those passing min_room_size, and those the rule left failing): set_line to
    the digest target, kept only when no passing check breaks and the under-margin count or
    the worst margin improves; rule_pass again after each lift. -> (steps, state | None)."""
    rp = rule_pass(base_inputs, steps=steps)
    if (rp["handover"] or {}).get("reason") == "input_rejected":
        return None, None
    steps = rp["steps"]
    cur = G.run_steps(base_inputs, steps)
    if cur["stopped_at"] is not None:
        return None, None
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


def moves(state):
    """Moves derived from `state` (a run_steps result), in a fixed order: doors, swaps, lines,
    opens, cells. A move is one step, or a list of steps. Cells come last: earlier, they used up
    the candidate cap before a swap that passes (test-plate-002 u1, 2026-11-24)."""
    return (_door_moves(state) + _swap_moves(state) + _line_moves(state) + _open_moves(state)
            + _cell_moves(state))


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

    def over():
        return (time.perf_counter() - t0 >= time_budget_s) or evaluated >= max_candidates

    for depth in range(1, max_depth + 1):
        nxt = []
        for _, steps, state in frontier:
            for mv in moves(state):
                if over():
                    stop = True
                    break
                rsteps, new = _repair(base_inputs, steps + (mv if isinstance(mv, list) else [mv]))
                if new is None:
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
    out.sort(key=lambda x: (x[0], x[1]))
    cands = [c for _, _, c in out]
    return {"candidates": cands, "best": cands[0] if cands else None, "evaluated": evaluated,
            "wall_s": round(time.perf_counter() - t0, 3), "exhausted": exhausted,
            "rejected": rejected,
            "start": {"score": sscore, "passes": spass, "sensors": _summary(start)}}
