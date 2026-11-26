"""194-case sweep with sw.py's method (run_unit twice), plus per-case wall time, search flags,
the start-state verdicts and kitchen_open_gaps. Writes sw_after_kitchen_balcony_2026-11-25.json.
Run from the repo root: PYTHONHASHSEED=0 .venv/bin/python <this file> [out.json]"""
import sys, json, os, copy, time
sys.path[:0] = [".", "tools", os.path.dirname(os.path.abspath(__file__))]
from concurrent.futures import ProcessPoolExecutor
import sw
from sw import G, C, PU, desc
from packages.floorplan_core.topo_sensors import kitchen_open_gaps


def jobs():
    S = sw.load_server(); c = S.app.test_client(); J = []; seen = set()
    for pid in ("test-plate-002", "test-plate-002-2", "test-plate-001"):
        for m in ([(1,1,1,0),(1,1,1,1),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,0,0),(0,1,1,0),(0,1,1,1),(0,0,1,1)]
                  if pid != "test-plate-001" else [(1,1,1,0),(1,1,1,1)]):
            for bal in (True, False):
                if not bal and m not in [(1,1,1,0),(1,1,1,1)]: continue
                d = c.post("/compose_plate", json={"plate_id": pid, "mix": dict(zip(("1B1b","2B1b","2B2b","3B2b"), m)),
                                                   "balcony": bal, "options": {"realiser": "relative"}}).get_json()
                if "record" not in d: continue
                comp = C.from_record(d["record"])
                for u in comp.assembler["units"]:
                    s = comp.slots[u["id"]]
                    for rk in range(1, len(s.candidates) + 1):
                        s.chosen = {"rank": rk, "mirror": False}; b = PU.base_inputs_for_slot(u, s)
                        key = json.dumps([b["boundary"], b["entrance_point"], b["typed_edges"], b["fp"].get("id")])
                        if key in seen: continue
                        seen.add(key)
                        J.append(((pid, m, bal, u["id"], u["type"], rk), {"unit_id": u["id"], "base_inputs": copy.deepcopy(b)}))
    return J


def job(a):
    k, jb = a
    try:
        t0 = time.perf_counter()
        r = PU.run_unit(jb); t1 = time.perf_counter(); b = jb["base_inputs"]
        r2 = PU.run_unit({**jb, "start_steps": r["steps"]}); t2 = time.perf_counter()
        out = {}
        for n, x in (("start", []), ("fix1", r["steps"]), ("fix2", r2["steps"])):
            st = G.run_steps(b, x)
            out[n] = {"rooms": desc(st, 0), "p": st["sensors"]["summary"]["passed"], "g": st["sensors"]["summary"]["gates_pass"],
                      "total": st["sensors"]["summary"]["total"],
                      "drop": st["plan"]["report"].get("dropped"), "split": st["plan"]["report"].get("split_regions"),
                      "fail": [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]],
                      "verdict": {c["sensor"]: c["ok"] for c in st["sensors"]["checks"]},
                      "gaps": kitchen_open_gaps(st["plan"], G._mm_per_unit(st["spec"])),
                      "companions": sum(1 for l in st["log"] for c in l["changes"] if c.get("companion")),
                      "stopped_at": st["stopped_at"]}
        out["steps"] = r["steps"]; out["status"] = r["status"]; out["lab"] = {str(x["id"]): x["label"] for x in b["fp"]["rooms"]}
        out["steps2"] = r2["steps"]
        out["wall"] = [round(t1 - t0, 2), round(t2 - t1, 2)]
        out["search"] = [r.get("search"), r2.get("search")]
        return k, out
    except Exception as e:
        return k, {"err": repr(e)}


if __name__ == "__main__":
    J = jobs(); print(len(J), "cases", flush=True)
    outp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "sw_after_kitchen_balcony_2026-11-25.json")
    with ProcessPoolExecutor(8) as ex: R = list(ex.map(job, J))
    json.dump(R, open(outp, "w"))
    print("wrote", outp)
