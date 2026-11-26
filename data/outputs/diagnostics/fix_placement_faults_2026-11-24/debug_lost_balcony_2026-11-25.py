"""Replay a lost case's T1 steps under the new code and list the balcony moves and the search result.
PYTHONHASHSEED=0 .venv/bin/python <this> <T1 json> <rank> [pid mix-index...]"""
import sys, json, os, importlib.util, time
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [".", "tools", here]
sp = importlib.util.spec_from_file_location("sk", os.path.join(here, "sweep_kitchen_balcony_2026-11-25.py"))
X = importlib.util.module_from_spec(sp); sp.loader.exec_module(X)
from sw import G
from packages.floorplan_core import placement_search as PS
from packages.floorplan_core.placement_rule import rule_pass
O = {json.dumps(k): v for k, v in json.load(open(sys.argv[1]))}
want = json.loads(sys.argv[2])
for k, jb in X.jobs():
    if json.dumps(k) != json.dumps(want): continue
    b = jb["base_inputs"]
    st = G.run_steps(b, O[json.dumps(k)]["steps"])
    print("T1 steps replay: fail", [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]])
    print("balcony check", [c for c in st["sensors"]["checks"] if c["sensor"] == "balcony_access"][0]["detail"])
    print("balcony moves", PS._balcony_moves(st))
    rs = rule_pass(b)["steps"]
    t = time.time(); r = PS.search(b, rs, max_depth=2, max_candidates=400, time_budget_s=60.0)
    print("search wall", round(time.time() - t, 1), "evaluated", r["evaluated"], "exhausted", r["exhausted"], "best", r["best"] and (r["best"]["passes"], r["best"]["steps"], r["best"]["sensors"]["failing"]))
    print("any passing", [(c["steps"]) for c in r["candidates"] if c["passes"]][:2])
