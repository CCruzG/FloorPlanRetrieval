"""Placement digest (C2, 2026-11-19): compact plain text of one observation for a language
model. Pure: no I/O, no globals, no Flask, no network.

`observe_digest(obs, handover=None, spec=None, start_circ_m2=None) -> str`. `obs` is `graph_tools.observe` output.
Same input gives the same string. Numbers are rounded to 2 decimals. Rooms and walls are
ordered by id. Open components use the id-prefix groups the sensors use (nodes `r_0/primary`,
`r_0/circ1` form group `r_0`); when `spec` is given, edges with connection 2 join groups too.
"""
from . import graph_tools as G  # noqa: F401  (observation shape owner)

DIGEST_VERSION = "d5"
EPS = 1e-6
MARGIN_M = 0.10  # limit margin over the min edge (m): where another room falls to the check margin
TARGET_M = 0.11  # target margin (m): 0.01 m over the check, since the bbox estimate can land ~2 mm short (2026-11-20)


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


def circulation_m2(obs):
    """Total area (m2) of hallway rooms and nodes whose id contains /circ."""
    tot = 0.0
    for nid, r in obs["rooms"].items():
        if r.get("label") == "hallway" or "/circ" in nid:
            tot += r.get("area_m2") or 0.0
    return round(tot, 4)


def line_target(room, axis, coord):
    """Target for moving a free line (m). -> (need, d, tgt). need = min edge + TARGET_M - min
    side (None when the room lacks either); d = +1 when the line lies above the room's node on
    `axis`, else -1 (None without a node position); tgt = coord + d * need when need > EPS,
    else None. Shared by the digest and placement_search."""
    need = None
    if room.get("min_edge_m") is not None and room.get("min_side_m") is not None:
        need = room["min_edge_m"] + TARGET_M - room["min_side_m"]
    ai = 0 if axis == "x" else 1
    npos = room["pos_m"][ai] if room.get("pos_m") else None
    if coord is None or npos is None:
        return need, None, None
    d = 1.0 if coord > npos else -1.0
    tgt = coord + d * need if need is not None and need > EPS else None
    return need, d, tgt


def _line_guidance(obs, rid, room, axis, cands):
    """Per candidate line: current coordinate, allowed range, bbox-estimate target for the
    failing room and bbox-estimate limits for the other rooms on the line. Metres."""
    ai = 0 if axis == "x" else 1
    walls = sorted(obs["walls"], key=lambda w: str(w["id"]))
    lines = obs.get("lines") or {}
    out, seen = [], set()
    for c in cands:
        ln = c["line"]
        if ln in seen:
            continue
        seen.add(ln)
        on = [w for w in walls if w["line"] == ln and w["axis"] == axis and not w["degenerate"]]
        coord = c["coord_m"]
        li = lines.get(ln) or {}
        rng = li.get("range_m")
        head = f"    line {ln} (walls {', '.join(str(w['id']) for w in on)}): now {_n(coord)} m"
        if rng:
            head += f"; range {_n(rng[0])} to {_n(rng[1])} m" + (" (empty)" if li.get("range_empty") else "")
        out.append(head)
        npos = room["pos_m"][ai] if room.get("pos_m") else None
        if coord is None or npos is None:
            continue
        need, d, tgt = line_target(room, axis, coord)
        if need is not None and need > EPS:
            line = f"      target {_n(tgt)} m: {rid} reaches min edge + {TARGET_M:g} m (bbox estimate, line moves {'up' if d > 0 else 'down'} by {_n(need)} m)"
            if rng and not (rng[0] - EPS <= tgt <= rng[1] + EPS):
                line += "; outside range"
            out.append(line)
        elif need is not None:
            out.append(f"      target: {rid} is already at min edge + {TARGET_M:g} m on this axis")
        others = []
        for w in on:
            for x in w["pair"]:
                x = str(x)
                if x != rid and x not in others:
                    others.append(x)
        for x in sorted(others):
            r = obs["rooms"].get(x)
            if not r or not r.get("pos_m") or r.get("min_edge_m") is None or not r.get("bbox_m"):
                continue
            if (r["pos_m"][ai] - coord) * d <= 0:
                out.append(f"      {x}: on the failing side, grows as the line moves")
                continue
            lim = coord + d * (r["bbox_m"][ai] - r["min_edge_m"] - MARGIN_M)
            note = ""
            if (lim - coord) * d < 0:
                note = "; already under the margin"
            elif tgt is not None and (tgt - lim) * d > EPS:
                note = f"; reached before the target ({_n(tgt)} m)"
            out.append(f"      limit {_n(lim)} m: {x} falls to margin {MARGIN_M:g} m "
                       f"(bbox estimate{note})")
    return out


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


CELL_SENSORS = {"min_room_size", "kitchen_ratio", "hall_width"}


def donor_cells(obs, rid):
    """Cells a neighbour can give to node `rid`: [(cell id, cell)], smallest first."""
    return sorted(((k, c) for k, c in (obs.get("cells") or {}).items()
                   if rid in c["touches"] and not c["has_node"] and c["owner"] in obs["rooms"]),
                  key=lambda kc: (kc[1]["area_m2"], kc[0]))


def observe_digest(obs, handover=None, spec=None, start_circ_m2=None, requirements=None):
    """`requirements` ({bedrooms, bathrooms, ...}, optional) adds the programme audit
    (placement_audit) as the first section; needs `spec`."""
    rooms = obs["rooms"]
    sens = obs["sensors"]
    L = []
    if requirements is not None and spec is not None:
        from .placement_audit import audit_text, programme_audit
        L.append(audit_text(programme_audit(obs, spec, requirements)))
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
            L.append("  line guidance (metres; targets and limits are bbox estimates, the sensor "
                     "is the verdict):")
            L.extend(_line_guidance(obs, rid, r, axis, cands))
        if any(f["sensor"] in CELL_SENSORS for f in r["failing"]):
            near = donor_cells(obs, rid)
            L.append("  cells a neighbour can give (assign_cell)" + ("" if near else ": none"))
            for cid, c in near:
                L.append(f"    {cid} {_n(c['size_m'][0])} x {_n(c['size_m'][1])} m, {_n(c['area_m2'])} m2, "
                         f"from {c['owner']} ({rooms[c['owner']]['label']})")
    cells = obs.get("cells") or {}
    if cells:
        L.append("")
        free = [(k, c) for k, c in sorted(cells.items()) if not c["has_node"]]
        L.append("CELLS WITHOUT A NODE (move_node_to_cell targets; assign_cell and split_cell take cell ids)"
                 + ("" if free else ": none"))
        for k, c in free:
            L.append(f"  {k} {_n(c['size_m'][0])} x {_n(c['size_m'][1])} m, {_n(c['area_m2'])} m2, "
                     f"owner {c['owner']}")
        L.append("CELLS BY ROOM")
        owned = {}
        for k, c in sorted(cells.items()):
            owned.setdefault(c["owner"], []).append(k + ("*" if c["has_node"] else ""))
        for rid in sorted(owned, key=str):
            L.append(f"  {rid}: {', '.join(owned[rid])}")
        L.append("  (* = holds the room's node)")
    comps = _components(obs, spec)
    L.append("")
    L.append("OPEN COMPONENTS" + ("" if comps else ": none"))
    for m in comps:
        total = sum((rooms[x]["area_m2"] or 0.0) for x in m)
        labels = ", ".join(f"{x} {rooms[x]['label']}" for x in m)
        L.append(f"{len(m)} nodes, {_n(total)} m2: {labels}")
    circ = circulation_m2(obs)
    line = f"CIRCULATION {_n(circ)} m2 (hallway rooms and /circ nodes)"
    if start_circ_m2 is not None:
        line += f"; start {_n(start_circ_m2)} m2; change {circ - start_circ_m2:+.2f} m2"
    L.append("")
    L.append(line)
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
