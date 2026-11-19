"""Placement digest (C2, 2026-11-19): compact plain text of one observation for a language
model. Pure: no I/O, no globals, no Flask, no network.

`observe_digest(obs, handover=None, spec=None) -> str`. `obs` is `graph_tools.observe` output.
Same input gives the same string. Numbers are rounded to 2 decimals. Rooms and walls are
ordered by id. Open components use the id-prefix groups the sensors use (nodes `r_0/primary`,
`r_0/circ1` form group `r_0`); when `spec` is given, edges with connection 2 join groups too.
"""
from . import graph_tools as G  # noqa: F401  (observation shape owner)

DIGEST_VERSION = "d1"
EPS = 1e-6


def _n(v):
    if v is None:
        return "n/a"
    if isinstance(v, (int, float)):
        return f"{round(float(v), 2):g}"
    return str(v)


def _short(room_id):
    return str(room_id)


def _candidates(obs, rid, room):
    """Walls of the other axis with the room as an end node, on a free line. Same rule as
    placement_rule._candidates (short axis = smaller bbox axis; wall axis equals that axis)."""
    bb = room.get("bbox_m")
    if not bb:
        return None, []
    a = "x" if bb[0] < bb[1] else "y"
    out = [w for w in sorted(obs["walls"], key=lambda w: str(w["id"]))
           if w["axis"] == a and not w["degenerate"] and not w["fixed"]
           and rid in [str(p) for p in w["pair"]]]
    return a, out


def _components(obs, spec):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for nid in obs["rooms"]:
        find(nid)
        if "/" in nid:
            union(nid, nid.split("/", 1)[0] + "/")
    if spec:
        for e in spec.get("adjacencies") or []:
            if e.get("connection") == 2:
                u, v = str(e["u"]), str(e["v"])
                if u in obs["rooms"] and v in obs["rooms"]:
                    union(u, v)
    comps = {}
    for nid in obs["rooms"]:
        comps.setdefault(find(nid), []).append(nid)
    return [sorted(m) for m in comps.values() if len(m) > 1]


def observe_digest(obs, handover=None, spec=None):
    rooms = obs["rooms"]
    sens = obs["sensors"]
    L = []
    failing_checks = [c["sensor"] for c in sens["failing"]]
    L.append(f"STATE sensors {sens['passed']}/{sens['total']} passed; gates_pass "
             f"{str(bool(sens['gates_pass'])).lower()}; failing: "
             f"{', '.join(failing_checks) if failing_checks else 'none'}")
    fail_ids = [r for r in sorted(rooms) if rooms[r]["failing"]]
    L.append("")
    L.append("FAILING ROOMS" + ("" if fail_ids else ": none"))
    for rid in fail_ids:
        r = rooms[rid]
        area = r["group_area_m2"] if r.get("group_area_m2") is not None else r["area_m2"]
        line = (f"{rid} ({r['label']}): area {_n(area)} m2; min side {_n(r['min_side_m'])} m; "
                f"min edge {_n(r['min_edge_m'])} m; min area {_n(r['min_area_m2'])} m2")
        if r["min_edge_m"] is not None and r["min_side_m"] is not None:
            d = r["min_edge_m"] - r["min_side_m"]
            if d > EPS:
                line += f"; edge deficit {_n(d)} m"
        if r["min_area_m2"] is not None and area is not None:
            d = r["min_area_m2"] - area
            if d > EPS:
                line += f"; area deficit {_n(d)} m2"
        L.append(line)
        for f in r["failing"]:
            # Sensor margins are per check, not per room, so they are left out;
            # the room's own deficits are on the line above.
            L.append(f"  fails {f['sensor']}: {f['text']}")
        axis, cands = _candidates(obs, rid, r)
        if axis is None:
            L.append("  candidate walls: none (room not realised)")
        elif not cands:
            L.append(f"  candidate walls (axis {axis}): none free")
        else:
            L.append(f"  candidate walls (axis {axis}, line moves all its walls together):")
            for w in cands:
                mates = [str(x["id"]) for x in sorted(obs["walls"], key=lambda x: str(x["id"]))
                         if x["line"] == w["line"] and x["axis"] == w["axis"]
                         and not x["degenerate"] and x["id"] != w["id"]]
                L.append(f"    {w['id']} axis {w['axis']} t {_n(w['t'])} line {w['line']} "
                         f"coord {_n(w['coord_m'])} m gap {_n(w['gap_m'])} m"
                         + (f"; same line: {', '.join(mates)}" if mates else ""))
    comps = _components(obs, spec)
    L.append("")
    L.append("OPEN COMPONENTS" + ("" if comps else ": none"))
    for m in comps:
        total = sum((rooms[x]["area_m2"] or 0.0) for x in m)
        labels = ", ".join(f"{x} {rooms[x]['label']}" for x in m)
        L.append(f"{len(m)} nodes, {_n(total)} m2: {labels}")
    L.append("")
    L.append("PASSING ROOMS")
    for rid in sorted(rooms):
        r = rooms[rid]
        if r["failing"]:
            continue
        if not r["realised"]:
            L.append(f"{rid} ({r['label']}): not realised")
            continue
        mg = (None if r["min_edge_m"] is None or r["min_side_m"] is None
              else r["min_side_m"] - r["min_edge_m"])
        L.append(f"{rid} ({r['label']}): area {_n(r['area_m2'])} m2; min side "
                 f"{_n(r['min_side_m'])} m; margin to min edge {_n(mg)} m")
    rep = obs["realiser"]
    items = [(k, rep.get(k)) for k in ("dropped", "unmet", "adjacency_not_realised")]
    items = [(k, v) for k, v in items if v]
    if items:
        L.append("")
        L.append("REALISER REPORT")
        for k, v in items:
            L.append(f"{k}: {_fmt(v)}")
    if handover:
        L.append("")
        L.append(f"HANDOVER reason {handover.get('reason')}; rooms "
                 f"{', '.join(str(x) for x in handover.get('rooms') or []) or 'none'}")
        if handover.get("detail"):
            L.append(f"detail: {_fmt(handover['detail'])}")
        for s in handover.get("suggestions") or []:
            steps = "; ".join(f"{p['tool']} {_fmt(p['params'])}" for p in s.get("step") or [])
            L.append(f"suggestion (not applied): room {s['room']}, wall {s['wall']}, line "
                     f"{s['line']}, deficit {_n(s['deficit_before_m'])} -> "
                     f"{_n(s['deficit_after_m'])} m; steps {steps}")
    return "\n".join(L) + "\n"


def _fmt(v):
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))) + "}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return _n(v)
