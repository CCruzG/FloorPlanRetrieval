"""Fix-placement sweep (2026-11-25): the 194-case sweep of
data/outputs/diagnostics/fix_placement_faults_2026-11-24/sw.py as a tool.

    .venv/bin/python tools/sweep_fix_placement.py                       # all cases, 8 processes
    .venv/bin/python tools/sweep_fix_placement.py --reduced             # the 20 cases listed in REDUCED
    .venv/bin/python tools/sweep_fix_placement.py --compare FILE        # then compare with an earlier sweep file
    .venv/bin/python tools/sweep_fix_placement.py --jobs 4 --out PATH

Each case is one unit of a composed plate (plate, mix, balcony, unit, candidate rank). A case runs
`place_units.run_unit` twice (second run starts from the first run's steps) and records the plan
state at start, after fix 1 and after fix 2 (rooms, sensors passed, dropped, split, failing).
The output file has the format of sw.json: a list of [key, result]. The result of a case does
not depend on the number of processes or the order they finish in (map keeps the case order).

The process sets PYTHONHASHSEED=0 for itself (it restarts once if the variable is not "0"); worker
processes inherit it. The search stops on a candidate cap (40) and has a wall-clock guard
(`place_units.TIME_BUDGET_S`, 60 s). The summary lists any case whose search ended before the cap
without exhausting: that is the clock guard, and a loaded machine can trigger it.

--compare FILE reads an earlier sweep file and prints, over the cases both files hold:
cases whose result is identical, passes lost and gained (full pass = no failing sensor after fix 1),
cases that lose rooms (report.dropped non-empty after fix 1), status changes (placed / needs_model).
Exit 0 always; the numbers are for reading.
"""
import argparse
import collections
import copy
import datetime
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

# Reduced set: [plate, mix, balcony, unit, type, rank]. Chosen from sw_after_2026-11-25.json:
#  - the 10 cases that were a full pass in sw.json (2026-11-24) and lost it in sw_after_2026-11-25.json;
#  - 8 full passes (placed) and 2 full passes that still need a model (33, 128);
#  - all three plates, balcony on and off, unit types 1B1b, 2B1b, 2B2b, 3B2b.
REDUCED = [
    # lost a pass on 2026-11-25
    ["test-plate-002", [1, 1, 1, 0], True, "u3", "1B1b", 1],
    ["test-plate-002", [1, 1, 1, 0], False, "u1", "2B1b", 4],
    ["test-plate-002", [1, 1, 1, 0], False, "u2", "2B2b", 4],
    ["test-plate-002", [0, 0, 0, 1], True, "u2", "3B2b", 4],
    ["test-plate-002", [1, 1, 0, 0], True, "u1", "1B1b", 4],
    ["test-plate-002", [1, 1, 0, 0], True, "u3", "1B1b", 1],
    ["test-plate-002-2", [1, 1, 1, 0], True, "u1", "1B1b", 3],
    ["test-plate-002-2", [1, 1, 1, 0], False, "u2", "1B1b", 2],
    ["test-plate-002-2", [1, 0, 0, 0], True, "u3", "1B1b", 1],
    ["test-plate-001", [1, 1, 1, 0], True, "u1", "2B1b", 5],
    # full passes
    ["test-plate-002", [1, 1, 1, 0], True, "u1", "2B1b", 1],
    ["test-plate-002", [1, 0, 0, 0], True, "u1", "1B1b", 5],
    ["test-plate-002", [0, 0, 0, 1], True, "u1", "3B2b", 5],
    ["test-plate-002", [0, 1, 1, 1], True, "u2", "3B2b", 2],
    ["test-plate-002-2", [1, 1, 1, 0], True, "u3", "2B2b", 1],
    ["test-plate-002-2", [1, 1, 1, 0], False, "u3", "2B2b", 3],
    ["test-plate-001", [1, 1, 1, 0], True, "u1", "2B1b", 1],
    ["test-plate-001", [1, 1, 1, 0], False, "u3", "1B1b", 1],
    # full passes that still hand over to a model (status needs_model)
    ["test-plate-002", [1, 0, 0, 0], True, "u1", "1B1b", 4],
    ["test-plate-002-2", [1, 1, 1, 0], True, "u3", "2B2b", 5],
]

PLATES = ("test-plate-002", "test-plate-002-2", "test-plate-001")
MIXES = [(1, 1, 1, 0), (1, 1, 1, 1), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
         (1, 1, 0, 0), (0, 1, 1, 0), (0, 1, 1, 1), (0, 0, 1, 1)]
MIX_KEYS = ("1B1b", "2B1b", "2B2b", "3B2b")
DEFAULT_JOBS = 8   # the machine has 12 performance cores; one sweep process uses one core


def _desc(st):
    from shapely.geometry import Polygon
    rs = []
    for r in st["plan"]["rooms"]:
        P = Polygon(r["polygon"])
        b = P.bounds
        w, h = (b[2] - b[0]) * 18, (b[3] - b[1]) * 18
        op = P.buffer(-.25 / 18, join_style=2).buffer(.25 / 18, join_style=2)   # sliver under 0.5 m lost under opening
        thin = max(0, (P.area - op.area)) * 324
        rs.append((r["id"], r["type"], round(P.area * 324, 1), round(min(w, h), 2), round(thin, 2)))
    return rs


def job(a):
    """One case -> (key, result, meta). meta (seconds, search ended by the clock guard) is not part of the result."""
    k, jb = a
    from packages.floor_plate_design import place_units as PU
    from packages.floorplan_core import graph_tools as G
    t0 = time.perf_counter()
    try:
        r = PU.run_unit(jb)
        b = jb["base_inputs"]
        r2 = PU.run_unit({**jb, "start_steps": r["steps"]})
        out = {}
        for n, x in (("start", []), ("fix1", r["steps"]), ("fix2", r2["steps"])):
            st = G.run_steps(b, x)
            out[n] = {"rooms": _desc(st), "p": st["sensors"]["summary"]["passed"],
                      "g": st["sensors"]["summary"]["gates_pass"],
                      "drop": st["plan"]["report"].get("dropped"),
                      "split": st["plan"]["report"].get("split_regions"),
                      "fail": [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]]}
        out["steps"] = r["steps"]
        out["status"] = r["status"]
        out["lab"] = {str(x["id"]): x["label"] for x in b["fp"]["rooms"]}
        out["steps2"] = r2["steps"]
        cut = any((x.get("search") or {}).get("exhausted") is False
                  and ((x.get("search") or {}).get("evaluated") or 0) < PU.MAX_CANDIDATES for x in (r, r2))
        return k, out, {"seconds": round(time.perf_counter() - t0, 2), "clock_guard": bool(cut)}
    except Exception as e:   # noqa: BLE001 - a crashed case is a finding
        return k, {"err": repr(e)}, {"seconds": round(time.perf_counter() - t0, 2), "clock_guard": False}


def build_jobs(reduced):
    """The cases, in sw.py's order (first sighting of a boundary wins). reduced: only those in REDUCED."""
    from diag_placement_rule import load_server
    from packages.floor_plate_design import compose as C, place_units as PU
    want = {json.dumps(k) for k in REDUCED} if reduced else None
    S = load_server()
    c = S.app.test_client()
    J, seen = [], set()
    for pid in PLATES:
        for m in (MIXES if pid != "test-plate-001" else [(1, 1, 1, 0), (1, 1, 1, 1)]):
            for bal in (True, False):
                if not bal and m not in [(1, 1, 1, 0), (1, 1, 1, 1)]:
                    continue
                if want is not None and not any(json.loads(w)[:3] == [pid, list(m), bal] for w in want):
                    continue
                d = c.post("/compose_plate", json={"plate_id": pid, "mix": dict(zip(MIX_KEYS, m)),
                                                  "balcony": bal, "options": {"realiser": "relative"}}).get_json()
                if "record" not in d:
                    continue
                comp = C.from_record(d["record"])
                for u in comp.assembler["units"]:
                    s = comp.slots[u["id"]]
                    for rk in range(1, len(s.candidates) + 1):
                        s.chosen = {"rank": rk, "mirror": False}
                        b = PU.base_inputs_for_slot(u, s)
                        key = json.dumps([b["boundary"], b["entrance_point"], b["typed_edges"], b["fp"].get("id")])
                        if key in seen:
                            continue
                        seen.add(key)
                        k = (pid, m, bal, u["id"], u["type"], rk)
                        if want is not None and json.dumps(list(k[:1]) + [list(m)] + list(k[2:])) not in want:
                            continue
                        J.append((k, {"unit_id": u["id"], "base_inputs": copy.deepcopy(b)}))
    if want is not None and len(J) != len(want):
        have = {json.dumps([k[0], list(k[1]), *k[2:]]) for k, _ in J}
        print("WARNING: reduced cases not found:", sorted(want - have), file=sys.stderr)
    return J


# -- summary and compare -------------------------------------------------------------------

def _full(v):
    return "fix1" in v and not v["fix1"]["fail"]


def _lost_rooms(v):
    return "fix1" in v and len(v["fix1"]["drop"] or []) > 0


def summarise(R):
    X = [v for _, v in R]
    return {"cases": len(X), "errors": sum("err" in v for v in X),
            "full_passes": sum(map(_full, X)), "cases_losing_rooms": sum(map(_lost_rooms, X)),
            "full_pass_and_lost_room": sum(_full(v) and _lost_rooms(v) for v in X),
            "status": dict(collections.Counter(v.get("status") for v in X))}


def compare(R, path):
    O = {json.dumps(k): v for k, v in json.load(open(path))}
    N = {json.dumps(k): v for k, v in json.loads(json.dumps(R))}   # as read back from a file (tuples become lists)
    common = [k for k in N if k in O]
    print(f"compare with {path}: {len(common)} common cases of {len(N)} here and {len(O)} there")
    same = [k for k in common if N[k] == O[k]]
    print(f"identical results: {len(same)} of {len(common)}")
    for k in common:
        if N[k] != O[k]:
            parts = [f for f in ("start", "fix1", "fix2", "steps", "status", "steps2", "err") if N[k].get(f) != O[k].get(f)]
            print("  differs:", k, "in", parts)
    lost = [k for k in common if _full(O[k]) and not _full(N[k])]
    gained = [k for k in common if _full(N[k]) and not _full(O[k])]
    print(f"passes there {sum(_full(O[k]) for k in common)}, here {sum(_full(N[k]) for k in common)}; lost {len(lost)}, gained {len(gained)}")
    for k in lost:
        print("  lost pass:", k, "fails now", N[k]["fix1"]["fail"])
    for k in gained:
        print("  gained pass:", k)
    rl_o, rl_n = [k for k in common if _lost_rooms(O[k])], [k for k in common if _lost_rooms(N[k])]
    print(f"cases losing rooms there {len(rl_o)}, here {len(rl_n)}")
    st = [(k, O[k].get("status"), N[k].get("status")) for k in common if O[k].get("status") != N[k].get("status")]
    print(f"status changes {len(st)}")
    for k, a, b in st:
        print("  status:", k, a, "->", b)
    return len(same), len(common)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reduced", action="store_true", help="only the cases listed in REDUCED")
    ap.add_argument("--compare", metavar="FILE", help="compare with an earlier sweep file (sw.json format)")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help=f"worker processes (default {DEFAULT_JOBS}; 1 = in this process)")
    ap.add_argument("--out", help="output file (default data/outputs/diagnostics/sweep_fix_placement_<date>[_reduced].json)")
    a = ap.parse_args()
    t0 = time.time()
    J = build_jobs(a.reduced)
    print(len(J), "cases", flush=True)
    jobs = max(1, min(a.jobs, len(J)))
    if jobs == 1:
        res = [job(j) for j in J]
    else:
        with ProcessPoolExecutor(jobs) as ex:
            res = list(ex.map(job, J))
    R = [(k, v) for k, v, _ in res]
    meta = {json.dumps(k): m for k, _, m in res}
    out = Path(a.out) if a.out else REPO / "data/outputs/diagnostics" / (
        f"sweep_fix_placement_{datetime.date.today().isoformat()}{'_reduced' if a.reduced else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R))
    s = summarise(R)
    s["wall_s"] = round(time.time() - t0, 1)
    s["slowest_case_s"] = max((m["seconds"] for m in meta.values()), default=0)
    s["clock_guard_cases"] = [k for k, m in meta.items() if m["clock_guard"]]
    s["jobs"] = jobs
    print(json.dumps(s, indent=1))
    print("wrote", out)
    if a.compare:
        compare(R, a.compare)


if __name__ == "__main__":
    main()
