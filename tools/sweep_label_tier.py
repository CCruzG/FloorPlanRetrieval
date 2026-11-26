"""Label-swap tier cost and gain (2026-11-26, dev/rules): the reduced sweep, Fix placement once per case,
with the tier on and off (env LABEL_SWAPS_ALL=0 gives the entrance-only stage), and the cap given by
--cap (LABEL_SWAP_BUDGET env). Prints per case: checks passed, seconds. Run:
  python tools/sweep_label_tier.py --out FILE [--jobs 6]   (env set by the caller)"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]


def job(a):
    k, jb = a
    from packages.floor_plate_design import place_units as PU
    from packages.floorplan_core import graph_tools as G
    t0 = time.perf_counter()
    r = PU.run_unit(jb)
    s = round(time.perf_counter() - t0, 2)
    st = G.run_steps(jb["base_inputs"], r["steps"])
    return k, {"p": st["sensors"]["summary"]["passed"], "total": st["sensors"]["summary"]["total"],
               "full": not [c for c in st["sensors"]["checks"] if not c["ok"]], "s": s,
               "drop": len(st["plan"]["report"].get("dropped") or []), "ls": r.get("label_swap"),
               "steps": len(r["steps"]),
               "hall_door_pairs": sum(1 for a, b in zip(r["steps"], r["steps"][1:])
                                      if a["tool"] == b["tool"] == "set_connection"
                                      and a["params"]["type"] == "door" and b["params"]["type"] == "wall"
                                      and set(a["params"]["u"] + a["params"]["v"]) and
                                      (a["params"]["u"] in (b["params"]["u"], b["params"]["v"])
                                       or a["params"]["v"] in (b["params"]["u"], b["params"]["v"])))}


if __name__ == "__main__":
    import sweep_fix_placement as SW
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    J = SW.build_jobs(True)
    with ProcessPoolExecutor(a.jobs) as ex:
        R = list(ex.map(job, J))
    Path(a.out).write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "cases": R}))
    print("wall", round(time.time() - t0, 1), "passed", sum(v["p"] for _, v in R), "full", sum(v["full"] for _, v in R),
          "drop", sum(bool(v["drop"]) for _, v in R))
