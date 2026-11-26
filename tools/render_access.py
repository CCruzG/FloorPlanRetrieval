"""Render the access-audit sample (2026-11-26): 5 plans where walk fails, 5 where it passes.

    .venv/bin/python tools/render_access.py AUDIT.json SWEEP.json [OUTDIR]

Takes fix-1 states from the audit file (tools/audit_access.py); the walk-fail plans are fix-1 states first, those where
reachability disagrees with walk before the rest, the walk-pass plans are spread over the plates. Uses
placement_render.render_placement.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]


def main():
    audit = json.load(open(sys.argv[1]))
    sw = {json.dumps(k): v for k, v in json.load(open(sys.argv[2]))}
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / "data/outputs/diagnostics/access_2026-11-26"
    out.mkdir(parents=True, exist_ok=True)
    import sweep_fix_placement as SW
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_render import render_placement
    rows = []
    for k, r in audit:
        for st in ("fix1", "start"):
            x = r.get(st)
            if x and "err" not in x and x["stopped"] is None:
                rows.append((k, st, x))
    bad = sorted([t for t in rows if t[2]["walk_rooms"]], key=lambda t: (t[1] != "fix1", set(t[2]["walk_rooms"]) == set(t[2]["reach_rooms"]), -len(t[2]["walk_rooms"])))
    good = [t for t in rows if not t[2]["walk_rooms"] and t[1] == "fix1"]
    seen, pick_bad = set(), []
    for t in bad:
        if json.dumps(t[0]) not in seen:
            seen.add(json.dumps(t[0])); pick_bad.append(t)
    pick_bad = pick_bad[:5]
    step = max(1, len(good) // 5)
    pick_good = good[::step][:5]
    want = {json.dumps(t[0]) for t in pick_bad + pick_good}
    jobs = {json.dumps(k): jb for k, jb in SW.build_jobs(False) if json.dumps(k) in want}
    for tag, pick in (("walkFAIL", pick_bad), ("walkPASS", pick_good)):
        for i, (k, st, x) in enumerate(pick, 1):
            b = jobs[json.dumps(k)]["base_inputs"]
            steps = [] if st == "start" else sw[json.dumps(k)]["steps"]
            s = G.run_steps(b, steps)
            name = f"{tag}_{i}_{k[0]}_{''.join(map(str, k[1]))}_{'bal' if k[2] else 'nobal'}_{k[3]}_r{k[5]}_{st}"
            case = f"{tag} {k[0]} mix {k[1]} {k[3]} r{k[5]} {st}; walk rooms {x['walk_rooms']}; reach rooms {x['reach_rooms']}"
            png = render_placement(s["plan"], s["spec"], s["observation"], case=case)
            (out / f"{name}.png").write_bytes(png)
            print(name, "walk", x["walk_rooms"], "reach", x["reach_rooms"], "hard_fail", x["hard_fail"])


if __name__ == "__main__":
    main()
