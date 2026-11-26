"""For each lost pass: T1 steps + each balcony move (rule repaired) -> sensors failing. Run: <this> <T1 json> <new json>"""
import sys, json, os, importlib.util
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [".", "tools", here]
sp = importlib.util.spec_from_file_location("sk", os.path.join(here, "sweep_kitchen_balcony_2026-11-25.py"))
X = importlib.util.module_from_spec(sp); sp.loader.exec_module(X)
from sw import G
from packages.floorplan_core import placement_search as PS
O = {json.dumps(k): v for k, v in json.load(open(sys.argv[1]))}
N = {json.dumps(k): v for k, v in json.load(open(sys.argv[2]))}
lost = [k for k in O if not O[k]["fix1"]["fail"] and N[k]["fix1"]["fail"]]
for k, jb in X.jobs():
    kk = json.dumps(k)
    if kk not in lost: continue
    b = jb["base_inputs"]; steps = O[kk]["steps"]
    st = G.run_steps(b, steps)
    for mv in PS._balcony_moves(st):
        new = G.run_steps(b, steps + mv)
        print(k, "T1 steps +", [(s["params"]["u"], s["params"]["v"], s["params"]["type"]) for s in mv], "->", "stopped", new["stopped_at"], "fail", [c["sensor"] for c in new["sensors"]["checks"] if not c["ok"]], "shortfall", new["sensors"]["summary"]["passed"])
