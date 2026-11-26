"""Placement rule (2026-11-19): the cheap tier of the placement stage. Pure: no I/O, no globals.

`rule_pass(base_inputs, steps=None, margin_m=0.10, max_rounds=6, choose="best")` reads
`graph_tools.observe` and proposes `set_t` steps that lift rooms failing `min_room_size` above
their minimum edge. It never acts on other failures; it hands them over.

Rule (port of tools/diag_graph_tools_001b.py). A room that fails min_room_size and has
min_side_m < min_edge_m is short on its smaller bbox axis a. Candidate walls: walls of axis a
that have the room as an end node, on a free line (not fixed, not degenerate). The move sets t
on every non-degenerate wall of that line so that the line moves by deficit + margin_m away from
the room's node.

Choice. choose="best": every candidate is realised (run_steps on steps + candidate). A candidate
is rejected when it is rejected by the runner, makes another room fail min_room_size, drops a
passing room's margin (min side - min edge) under margin_m, grows the deficit of another failing
room, breaks a sensor that passed, or makes the room sizes worse (graph_tools.size_worse). A step is applied only when it fixes a room outright (the
room passes min_room_size afterwards, at margin_m). The fixing candidate with the largest gain
wins; ties by wall id. Partial moves (deficit reduced, no room fixed, no conflict) are never
applied; they go to handover["suggestions"] (best first, cap 5). choose="first_by_id": the first
candidate by wall id of the first room in id order (the 18 Nov demonstration), accepted as is
unless the runner rejects it (exempt from the fix-only rule).

Handover reasons: conflict, no_free_wall, no_progress, area_deficit, out_of_scope, budget.
"""
from . import graph_tools as G

EPS = 1e-6


def _summary(sensors):
    s = sensors["summary"]
    return {"passed": s["passed"], "total": s["total"], "gates_pass": s["gates_pass"],
            "shortfalls": G.size_shortfalls(sensors),
            "failing": [{"sensor": c["sensor"], "failing_rooms": list(c.get("failing_rooms") or [])}
                        for c in sensors["checks"] if not c["ok"]]}


def _mrs_fail(sensors):
    for c in sensors["checks"]:
        if c["sensor"] == "min_room_size" and not c["ok"]:
            return sorted(str(r) for r in c.get("failing_rooms") or [])
    return []


def _passing(sensors):
    return {c["sensor"] for c in sensors["checks"] if c["ok"]}


def _failing_other(sensors):
    return [{"sensor": c["sensor"], "failing_rooms": [str(r) for r in c.get("failing_rooms") or []]}
            for c in sensors["checks"] if not c["ok"] and c["sensor"] != "min_room_size"]


def _deficit(rooms, rids):
    return sum(max(0.0, rooms[r]["min_edge_m"] - rooms[r]["min_side_m"]) for r in rids
               if rooms[r]["min_edge_m"] is not None and rooms[r]["min_side_m"] is not None)


def _margin(r):
    if r["min_edge_m"] is None or r["min_side_m"] is None:
        return None
    return r["min_side_m"] - r["min_edge_m"]


def _candidates(state, rid, margin_m):
    """-> list of {room, wall, line, sign, steps}, ordered by wall id."""
    obs, spec = state["observation"], state["spec"]
    r = obs["rooms"][rid]
    m_per = obs["units"]["m_per_unit"]
    pos = {str(n["id"]): n["pos"] for n in spec["nodes"]}
    edge_of = {w["id"]: e for e in spec["adjacencies"] for w in e.get("walls") or []}
    a = "x" if r["bbox_m"][0] < r["bbox_m"][1] else "y"
    ai = 0 if a == "x" else 1
    deficit_u = (r["min_edge_m"] - r["min_side_m"] + margin_m) / m_per
    walls = sorted(obs["walls"], key=lambda w: str(w["id"]))
    out = []
    for w in walls:
        if w["axis"] != a or w["degenerate"] or w["fixed"] or rid not in map(str, w["pair"]):
            continue
        sign = 1.0 if w["coord"] > pos[rid][ai] else -1.0
        steps = []
        for x in walls:
            if x["line"] != w["line"] or x["axis"] != a or x["degenerate"]:
                continue
            e = edge_of[x["id"]]
            pu, pv = pos[str(e["u"])][ai], pos[str(e["v"])][ai]
            if pv == pu:  # both nodes on one coordinate (a swapped plan): t cannot move this wall
                steps = None
                break
            t = (x["coord"] + sign * deficit_u - pu) / (pv - pu)
            steps.append({"tool": "set_t", "params": {"wall": x["id"], "t": round(t, 6)}})
        if steps is None:
            continue
        out.append({"room": rid, "wall": w["id"], "line": w["line"], "sign": sign, "steps": steps})
    return out


def _evaluate(inputs, steps, cand, cur, margin_m):
    """Realise steps + candidate. -> (new_state | None, rejection | None, gain)."""
    new = G.run_steps(inputs, steps + cand["steps"])
    if new["stopped_at"] is not None:
        rej = new["log"][-1].get("rejected")
        return new, {"why": "runner_rejected", "detail": rej, "rooms": []}, None
    old_f, new_f = set(_mrs_fail(cur["sensors"])), set(_mrs_fail(new["sensors"]))
    broke = sorted(new_f - old_f)
    ro, rn = cur["observation"]["rooms"], new["observation"]["rooms"]
    for rid, r in rn.items():
        if rid == cand["room"] or rid in broke or rid in old_f:
            continue
        mo, mn = _margin(ro[rid]), _margin(r)
        if mo is not None and mn is not None and mn < margin_m - EPS and mn < mo - EPS:
            broke.append(rid)
    for rid in old_f:
        if rid != cand["room"] and rid in rn and _deficit(rn, [rid]) > _deficit(ro, [rid]) + EPS:
            broke.append(rid)
    broke = sorted(set(broke))
    lost = sorted(_passing(cur["sensors"]) - _passing(new["sensors"]) - {"min_room_size"})
    worse = G.size_worse(G.size_shortfalls(cur["sensors"]), G.size_shortfalls(new["sensors"]))
    if broke or lost or worse:
        return new, {"why": "conflict", "detail": {"rooms": sorted(broke), "sensors": lost, "sizes": worse},
                     "rooms": sorted(broke)}, None
    fixed = [r for r in old_f - new_f
             if _margin(rn[r]) is None or _margin(rn[r]) >= margin_m - EPS]
    red = _deficit(ro, old_f) - _deficit(rn, new_f)
    return new, None, (len(fixed), round(red, 6))


def _handover(reason, rooms, detail, suggestions=None):
    return {"reason": reason, "rooms": sorted(rooms), "detail": detail,
            "suggestions": suggestions or []}


def _suggestions(entry_cands, limit=5):
    rows = [c["suggestion"] for c in entry_cands if c.get("suggestion")]
    rows.sort(key=lambda x: (x["deficit_after_m"] - x["deficit_before_m"], str(x["wall"])))
    return rows[:limit]


HALL_DOOR_PRIVATE = ("bedroom", "master_bedroom", "bathroom")
HALL_DOOR_HALLS = ("hallway", "corridor")


def hall_door_pass(base_inputs, steps, cur):
    """Item C (Camilo 2026-11-26): a bedroom, master bedroom or bathroom whose door goes to a living
    room and that shares a wall with a hall gets its door on the hall: set_connection room-hall door,
    then room-living wall. Only when the realised room-hall wall takes a door
    (`graph_tools.connection_wall_problem`) and the pair is kept by the runner (access guard) with
    no check that passed failing. One room at a time, in id order. -> (steps, state, [moved rooms])."""
    moved = []
    spec = cur["spec"]
    nodes = {str(n["id"]): n for n in spec.get("nodes") or []}
    lab = {k: G._node_label(n) for k, n in nodes.items()}
    for rid in sorted(k for k, l in lab.items() if l in HALL_DOOR_PRIVATE):
        spec, plan = cur["spec"], cur["plan"]
        conn = {}
        for e in spec.get("adjacencies") or []:
            u, v = str(e["u"]), str(e["v"])
            if rid in (u, v):
                conn[v if u == rid else u] = e.get("connection", 0)
        if any(c == 1 and lab.get(n) in HALL_DOOR_HALLS for n, c in conn.items()):
            continue
        livs = sorted(n for n, c in conn.items() if c == 1 and lab.get(n) == "living")
        halls = sorted(n for n, c in conn.items() if c == 0 and lab.get(n) in HALL_DOOR_HALLS)
        if not livs or not halls:
            continue
        for h in halls:
            if G.connection_wall_problem(spec, plan, {"u": rid, "v": h, "type": "door"}):
                continue
            mv = [{"tool": "set_connection", "params": {"u": min(rid, h), "v": max(rid, h), "type": "door"}}]
            mv += [{"tool": "set_connection", "params": {"u": min(rid, n), "v": max(rid, n), "type": "wall"}}
                   for n in livs]
            new = G.run_steps(base_inputs, steps + mv)
            if new["stopped_at"] is not None or _passing(cur["sensors"]) - _passing(new["sensors"]):
                continue
            steps, cur = steps + mv, new
            moved.append(rid)
            break
    return steps, cur, moved


def rule_pass(base_inputs, steps=None, margin_m=0.10, max_rounds=6, choose="best", hall_doors=True):
    """-> {steps, handover, log, sensors_before, sensors_after, out_of_scope}.
    steps: input steps first, then the accepted rule steps. sensors_before: state after the
    input steps. handover: None when min_room_size passes and nothing else fails."""
    if choose not in ("best", "first_by_id"):
        raise ValueError("choose must be 'best' or 'first_by_id'")
    steps = [dict(s) for s in (steps or [])]
    cur = G.run_steps(base_inputs, steps)
    before = _summary(cur["sensors"])
    log, handover = [], None
    if cur["stopped_at"] is not None:
        handover = _handover("input_rejected", [], {"step": cur["stopped_at"]})
        return {"steps": steps, "handover": handover, "log": log, "sensors_before": before,
                "sensors_after": before, "out_of_scope": _failing_other(cur["sensors"])}
    rounds = 0
    while True:
        fails = _mrs_fail(cur["sensors"])
        other = _failing_other(cur["sensors"])
        if not fails:
            if other:
                handover = _handover("out_of_scope", [r for o in other for r in o["failing_rooms"]],
                                     {"checks": other})
            break
        rooms = cur["observation"]["rooms"]
        short = [r for r in fails if rooms[r]["min_side_m"] is not None
                 and rooms[r]["min_edge_m"] is not None
                 and rooms[r]["min_side_m"] < rooms[r]["min_edge_m"]]
        if not short:
            handover = _handover("area_deficit", fails, {"checks": other, "rooms": {
                r: {"area_m2": rooms[r]["area_m2"], "min_area_m2": rooms[r]["min_area_m2"]}
                for r in fails}})
            break
        if rounds >= max_rounds:
            handover = _handover("budget", fails, {"max_rounds": max_rounds, "checks": other})
            break
        rounds += 1
        cands = []
        for rid in short:
            c = _candidates(cur, rid, margin_m)
            cands += c
            if choose == "first_by_id" and c:
                cands = c[:1]
                break
        if not cands:
            handover = _handover("no_free_wall", short, {"checks": other})
            break
        entry = {"round": rounds, "candidates": []}
        accepted = []
        pool = cands if choose == "best" else cands[:1]
        seen = {}
        dup = set()
        for c in pool:
            key = repr(c["steps"])
            if key in seen:
                ev = seen[key]
            else:
                ev = seen[key] = _evaluate(base_inputs, steps, c, cur, margin_m) if choose == "best" \
                    else (None, None, None)
            new, rej, gain = ev
            row = {"room": c["room"], "wall": c["wall"], "line": c["line"],
                   "sign": c["sign"], "rejected": rej, "gain": gain}
            entry["candidates"].append(row)
            if choose == "best" and rej is None:
                if gain[0] > 0:
                    accepted.append((gain, c, new))
                elif gain[1] > EPS and key not in dup:
                    dup.add(key)
                    ro, rn = cur["observation"]["rooms"], new["observation"]["rooms"]
                    row["suggestion"] = {
                        "room": c["room"], "wall": c["wall"], "line": c["line"], "step": c["steps"],
                        "deficit_before_m": round(_deficit(ro, [c["room"]]), 4),
                        "deficit_after_m": round(_deficit(rn, [c["room"]]), 4)}
        if choose == "first_by_id":
            c = pool[0]
            new = G.run_steps(base_inputs, steps + c["steps"])
            if new["stopped_at"] is not None:
                entry["candidates"][0]["rejected"] = {"why": "runner_rejected",
                                                      "detail": new["log"][-1].get("rejected"),
                                                      "rooms": []}
                log.append(entry)
                handover = _handover("conflict", short, {"runner": new["log"][-1].get("rejected")})
                break
            accepted.append(((0, 0.0), c, new))
        if not accepted:
            log.append(entry)
            sugg = _suggestions(entry["candidates"])
            if all(e["rejected"] for e in entry["candidates"]):
                broken = {r for e in entry["candidates"] for r in e["rejected"].get("rooms", [])}
                handover = _handover("conflict", set(short) | broken,
                                     {"failing": short, "broken_by": {
                                         e["wall"]: e["rejected"] for e in entry["candidates"]}})
            else:
                entry["chosen"] = None
                handover = _handover("no_progress", short,
                                     {"conflicts": [e["wall"] for e in entry["candidates"]
                                                    if e["rejected"]]}, sugg)
            break
        if choose == "best":
            accepted.sort(key=lambda a: (-a[0][0], -a[0][1], str(a[1]["wall"])))
            gain, c, new = accepted[0]
        else:
            gain, c, new = accepted[0]
        entry["chosen"] = {"room": c["room"], "wall": c["wall"], "line": c["line"],
                           "sign": c["sign"], "steps": c["steps"], "gain": gain}
        log.append(entry)
        steps = steps + c["steps"]
        cur = new
    if hall_doors and choose == "best":
        steps, cur, moved = hall_door_pass(base_inputs, steps, cur)
    else:
        moved = []
    return {"steps": steps, "handover": handover, "log": log, "sensors_before": before,
            "sensors_after": _summary(cur["sensors"]), "out_of_scope": _failing_other(cur["sensors"]),
            "hall_doors": moved}
