"""Draw the cases newly flagged by the pole rule (2026-11-26): walk3_NEW_<n>_<case>_<state>.png.

    .venv/bin/python tools/render_walk_new.py SWEEP.json [OUTDIR]
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]

# (plate, mix, balcony, unit, rank, state)
CASES = [("test-plate-002", (0, 0, 0, 1), True, "u1", 5, "start"),
         ("test-plate-002", (1, 0, 0, 0), True, "u1", 5, "start"),
         ("test-plate-002-2", (1, 1, 1, 0), False, "u2", 2, "start"),
         ("test-plate-002-2", (1, 1, 1, 0), False, "u2", 5, "start"),
         ("test-plate-002-2", (1, 1, 1, 0), True, "u1", 1, "fix1"),
         ("test-plate-002-2", (1, 0, 0, 0), True, "u4", 2, "fix1"),
         ("test-plate-002", (0, 0, 1, 0), True, "u1", 5, "fix1")]


def main():
    import sweep_fix_placement as SW
    from packages.floorplan_core import graph_tools as G
    from render_walk import draw
    sw = {json.dumps(k): v for k, v in json.load(open(sys.argv[1]))}
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "data/outputs/diagnostics/access_2026-11-26"
    jobs = {(k[0], tuple(k[1]), k[2], k[3], k[5]): (k, jb) for k, jb in SW.build_jobs(False)}
    for n, (plate, mix, bal, uid, rk, st) in enumerate(CASES, 1):
        k, jb = jobs[(plate, mix, bal, uid, rk)]
        steps = [] if st == "start" else sw[json.dumps(k)]["steps"]
        s = G.run_steps(jb["base_inputs"], steps)
        mm = G._mm_per_unit(s["spec"])
        name = f"walk3_NEW_{n}_{plate}_{''.join(map(str, mix))}_{'bal' if bal else 'nobal'}_{uid}_r{rk}_{st}"
        draw(s["plan"], mm, f"NEW {n} {plate} mix {list(mix)} {uid} r{rk} {st} (stopped_at {s['stopped_at']})", out / (name + ".png"))
        print(name)


if __name__ == "__main__":
    main()
