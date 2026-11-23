"""Capture live pipeline data for the UI-style mockup.

Calls the running API (/compose_plate) for one saved plate and writes plate-data.js
(window.PLATE). Read-only against the pipeline: it only sends requests.

Run (API on 5002 first: .venv/bin/python apps/api/server.py --port 5002):
    .venv/bin/python apps/web/mockups/ui-style/capture.py
    .venv/bin/python apps/web/mockups/ui-style/capture.py --plate test-plate-002 --mix 1,1,1,0

Output, all coordinates in plate metres (y down):
    plate     boundary, cores, corridors, north_deg, street_edges
    units[]   id, type, polygon, edges (edge types), entrance, status, summary, failing,
              rooms[] (id, type, polygon, area)                       -> current mockup drawing
              plan    rooms, edges, doors, windows, frame, node_pos, room_edges (plan units) -> walls, graph
              candidates[] rank, plan_id, dist, chosen, boundary, rooms (RPlan, normalised)
"""
import argparse
import datetime as dt
import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
CRITIQUE = REPO.parents[2] / "experiments" / "critique"


def door_syms(plan):
    """Door swing symbols by the action app's rule (experiments/critique/pairs.py, read-only import):
    swing into the more private room, entrance into the unit, hinge on the jamb nearer a corner.
    Returns [{hinge, u, n, w}] in plan units, or [] when the module is not available.
    Prefers plan["door_syms"] from the API (floorplan_core.doors.door_symbols); the pairs.py import is the fallback."""
    if plan.get("door_syms") is not None:
        return plan["door_syms"]
    try:
        for p in (str(REPO), str(CRITIQUE)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from pairs import door_symbols, MM_PER_UNIT
    except Exception as exc:  # noqa: BLE001
        print("door symbols skipped:", exc)
        return []
    k = plan["frame"]["mm_per_unit"]
    if abs(k - MM_PER_UNIT) > 1e-6:
        raise SystemExit(f"mm_per_unit {k} differs from pairs.MM_PER_UNIT {MM_PER_UNIT}")
    rooms = [{"id": r["id"], "polygon": r["polygon"], "type": r["type"]} for r in plan["rooms"]]
    return door_symbols({"rooms": rooms}, plan["doors"])
MIX_KEYS = ["1B1b", "2B1b", "2B2b", "3B2b"]


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def area(poly):
    return abs(sum(poly[i][0] * poly[i - 1][1] - poly[i - 1][0] * poly[i][1] for i in range(len(poly)))) / 2


def simplify(poly, eps=1e-6):
    """Drop repeated and collinear points."""
    q = []
    for p in poly:
        p = [round(p[0], 4), round(p[1], 4)]
        if not q or p != q[-1]:
            q.append(p)
    if len(q) > 1 and q[0] == q[-1]:
        q.pop()
    changed = True
    while changed and len(q) > 3:
        changed = False
        for i in range(len(q)):
            a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
            if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < eps:
                q.pop(i)
                changed = True
                break
    return q


def candidate(c, chosen_rank):
    p = c["plan"]
    return {
        "rank": c["rank"], "plan_id": str(c.get("plan_id") or p.get("id")), "dist": round(c["dist"], 4),
        "chosen": c["rank"] == chosen_rank,
        "boundary": [[b[0], b[1]] for b in p["boundary"]],
        "entrance": p.get("entrance"),
        "rooms": [{"id": r["id"], "label": r.get("label"), "polygon": r["polygon"]} for r in p.get("rooms", [])],
        "flags": flags_summary((p.get("retrieval") or {}).get("flags")),
    }


def flags_summary(flags):
    """Retrieval pre-checks as the app's result card shows them: passed/total plus failing check names."""
    if not flags:
        return None
    s = flags.get("summary") or {}
    return {"passed": s.get("passed"), "total": s.get("total"),
            "failing": [c.get("sensor") for c in flags.get("checks", []) if not c.get("ok")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:5002")
    ap.add_argument("--plate", default="test-plate-002")
    ap.add_argument("--mix", default="1,1,1,0", help="weights for " + ",".join(MIX_KEYS))
    ap.add_argument("--realiser", default="relative")
    ap.add_argument("--out", default=str(HERE / "plate-data.js"))
    a = ap.parse_args()

    mix = dict(zip(MIX_KEYS, [float(v) for v in a.mix.split(",")]))
    lib = get(f"{a.api}/floor_plates")
    plates = lib.get("plates", lib) if isinstance(lib, dict) else lib
    meta = next(p for p in plates if p["id"] == a.plate)
    res = post(f"{a.api}/compose_plate", {"plate_id": a.plate, "mix": mix, "balcony": False,
                                          "options": {"realiser": a.realiser}})
    if res.get("status") != "ok":
        raise SystemExit(f"compose failed: {res.get('status')} {res.get('reason') or res.get('error')}")
    rec = res["record"]
    asm = rec["assembler"]

    units = []
    for au in asm["units"]:
        slot = rec["slots"][au["id"]]
        plan = slot.get("plan") or {}
        k = plan.get("frame", {}).get("mm_per_unit", 18000.0) / 1000.0  # plan units -> plate metres
        rooms = []
        for r in plan.get("rooms", []):
            poly = simplify([[x * k, y * k] for x, y in r["polygon"]])
            rooms.append({"id": r["id"], "type": r["type"], "polygon": poly, "area": round(area(poly), 1)})
        sensors = slot.get("sensors") or {}
        units.append({
            "id": au["id"], "type": au["type"], "polygon": au["polygon"],
            "edges": [e["type"] for e in au["typed_edges"]], "entrance": au.get("entrance_point"),
            "status": slot.get("status"), "summary": sensors.get("summary"),
            "failing": [{"sensor": f.get("sensor"), "rooms": f.get("failing_rooms", []), "detail": f.get("detail", "")}
                        for f in sensors.get("failing", [])],
            "requirements": slot.get("requirements"),
            "rooms": rooms,
            "plan": {**{key: plan.get(key) for key in ("rooms", "edges", "doors", "windows", "frame", "node_pos", "room_edges")},
                     "door_syms": door_syms(plan)},
            "candidates": [candidate(c, (slot.get("chosen") or {}).get("rank")) for c in slot.get("candidates", [])],
        })

    out = {
        "source": f"/compose_plate {a.plate} mix {a.mix} realiser {a.realiser}",
        "captured": dt.datetime.now().isoformat(timespec="seconds"),
        "plate_id": a.plate, "plate_name": meta.get("name", a.plate),
        "boundary": asm["boundary"],
        "cores": [{k: c[k] for k in ("id", "lobby_polygon", "service_polygon")} for c in asm.get("cores", [])],
        "corridors": [{"id": c["id"], "polygon": c["polygon"]} for c in asm.get("corridors", [])],
        "north_deg": meta.get("north_deg", 0), "street_edges": meta.get("street_edges", []),
        "area_m2": round(area(asm["boundary"]), 1),
        "metrics": {k: asm.get("metrics", {}).get(k) for k in ("candidates_tried", "candidates_survived", "max_walk_m")},
        "units": units,
    }
    pathlib.Path(a.out).write_text(
        f"// Generated by capture.py ({out['source']}, {out['captured']}). Do not edit.\n"
        f"window.PLATE = {json.dumps(out, indent=1)};\n")
    for u in units:
        print(f"{u['id']} {u['type']} {u['status']}: rooms {len(u['rooms'])}, doors {len(u['plan']['doors'] or [])}, "
              f"windows {len(u['plan']['windows'] or [])}, door syms {len(u['plan']['door_syms'])}, candidates {len(u['candidates'])}, "
              f"sensors {u['summary'] and u['summary'].get('passed')}/{u['summary'] and u['summary'].get('total')}, "
              f"failing {[f['sensor'] for f in u['failing']]}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
