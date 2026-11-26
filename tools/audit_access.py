"""Access audit (2026-11-26). For each case of a sweep file, replay the start and fix-1 states and record
`walk` (drawn plan) against `reachability` (room graph) and every hard sensor.

    .venv/bin/python tools/audit_access.py SWEEP.json [--out PATH] [--jobs 8] [--only-keys FILE]

Needs the cases of tools/sweep_fix_placement.py (build_jobs). Output: a JSON with per-case rows and a
summary: cases where walk fails and every other hard sensor passes; cases where walk and reachability
disagree (rooms listed); cases where any hard sensor, walk included, passes while a room is unreachable
on the drawn plan.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]

STEPS = {}


def job(a):
    k, b, steps_by = a
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.topo_sensors import REGISTRY
    hard = {n for n, _, kind in REGISTRY if kind == "hard"}
    rows = {}
    for name, steps in steps_by.items():
        try:
            x = G.run_steps(b, steps)
            ch = {c["sensor"]: c for c in x["sensors"]["checks"]}
            fail = sorted(n for n in hard if n in ch and not ch[n]["ok"])
            w = ch["walk"]
            rows[name] = {"stopped": x["stopped_at"], "hard_fail": fail,
                          "walk_rooms": w["failing_rooms"], "walk_skipped": bool(w.get("skipped")),
                          "reach_rooms": ch["reachability"]["failing_rooms"],
                          "labels": {str(r["id"]): r.get("type") for r in x["plan"]["rooms"]}}
        except Exception as e:   # noqa: BLE001
            rows[name] = {"err": repr(e)}
    return k, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--out", default=str(REPO / "data/outputs/diagnostics/access_2026-11-26/audit.json"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--reduced", action="store_true")
    a = ap.parse_args()
    import sweep_fix_placement as SW
    sw = {json.dumps(k): v for k, v in json.load(open(a.sweep))}
    for kk, v in sw.items():
        if "steps" in v:
            STEPS[kk] = {"start": [], "fix1": v["steps"], "fix2": v.get("steps2", v["steps"])}
    J = [(k, jb["base_inputs"], STEPS[json.dumps(k)]) for k, jb in SW.build_jobs(a.reduced)
         if json.dumps(k) in STEPS]
    with ProcessPoolExecutor(a.jobs) as ex:
        R = list(ex.map(job, J))
    Path(a.out).write_text(json.dumps(R))
    summ = {}
    for st in ("start", "fix1", "fix2"):
        X = [(k, r[st]) for k, r in R if st in r and "err" not in r[st] and r[st]["stopped"] is None]
        wf = [(k, r) for k, r in X if r["walk_rooms"]]
        only = [k for k, r in wf if not set(r["hard_fail"]) - {"walk"}]
        dis = [(k, r["walk_rooms"], r["reach_rooms"]) for k, r in X
               if set(r["walk_rooms"]) != set(r["reach_rooms"])]
        bad = [k for k, r in X if r["walk_rooms"] and not r["hard_fail"]]
        summ[st] = {"cases": len(X), "walk_fails": len(wf), "walk_fails_other_hard_pass": len(only),
                    "unreachable_and_all_hard_pass": len(bad), "disagree_walk_vs_reach": len(dis),
                    "errors": sum(1 for k, r in R if st in r and "err" in r[st]),
                    "only_keys": only, "disagreements": dis}
    print(json.dumps(summ, indent=1, default=str))
    Path(a.out).with_name("audit_summary.json").write_text(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
