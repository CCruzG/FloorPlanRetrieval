"""Compare the T1 sweep with the kitchen/balcony sweep. Run from the repo root:
PYTHONHASHSEED=0 .venv/bin/python <this> <T1 json> <new json> [replay]
`replay` also replays each lost pass's T1 steps under the new code (needs the case inputs, ~1 min)."""
import json, sys, os, collections, importlib.util
O = {json.dumps(k): v for k, v in json.load(open(sys.argv[1]))}
N = {json.dumps(k): v for k, v in json.load(open(sys.argv[2]))}
print("cases", len(O), len(N), "same keys", O.keys() == N.keys(), "errors", [k for k, v in N.items() if "err" in v][:3])
full = lambda v: not v["fix1"]["fail"]
lost = lambda v: bool(v["fix1"]["drop"])
for nm, D in (("T1", O), ("new", N)):
    X = list(D.values())
    print(nm, "full", sum(map(full, X)), "placed", sum(v["status"] == "placed" for v in X), "lost-room cases", sum(map(lost, X)),
          "fix2 full", sum(not v["fix2"]["fail"] for v in X), "needs_model", sum(v["status"] == "needs_model" for v in X))
print("start fail (new)", collections.Counter(f for v in N.values() for f in v["start"]["fail"]))
print("fix1 fail (T1)", collections.Counter(f for v in O.values() for f in v["fix1"]["fail"]))
print("fix1 fail (new)", collections.Counter(f for v in N.values() for f in v["fix1"]["fail"]))
Lost = [k for k in O if full(O[k]) and not full(N[k])]
Gain = [k for k in O if full(N[k]) and not full(O[k])]
print("LOST passes", len(Lost))
for k in Lost:
    print(" ", k, "new fail", N[k]["fix1"]["fail"], "status", N[k]["status"], "T1 tools", [s["tool"] for s in O[k]["steps"]],
          "new tools", [s["tool"] for s in N[k]["steps"]], "rooms dropped", N[k]["fix1"]["drop"])
print("GAINED passes", len(Gain))
for k in Gain: print(" ", k, "T1 fail", O[k]["fix1"]["fail"], "new tools", [s["tool"] for s in N[k]["steps"]])
# existing-sensor verdicts on an identical plan
bad = []
for k in O:
    for st in ("start",):
        a = [f for f in O[k][st]["fail"]]; b = [f for f in N[k][st]["fail"] if f != "balcony_access"]
        if a != b: bad.append((k, st, a, b))
    if O[k]["steps"] == N[k]["steps"]:
        a = O[k]["fix1"]["fail"]; b = [f for f in N[k]["fix1"]["fail"] if f != "balcony_access"]
        if a != b or O[k]["fix1"]["rooms"] != N[k]["fix1"]["rooms"]: bad.append((k, "fix1 same steps", a, b))
same_steps = sum(O[k]["steps"] == N[k]["steps"] for k in O)
print("cases with identical steps", same_steps, "of", len(O), "; existing-sensor verdict changes on identical plans", len(bad)); [print(" ", b) for b in bad[:10]]
print("start balcony_access fails", sum("balcony_access" in v["start"]["fail"] for v in N.values()),
      "fix1 balcony_access fails", sum("balcony_access" in v["fix1"]["fail"] for v in N.values()),
      "of which reachability also fails (fix1)", sum("balcony_access" in v["fix1"]["fail"] and "reachability" in v["fix1"]["fail"] for v in N.values()),
      "start: reachability also fails", sum("balcony_access" in v["start"]["fail"] and "reachability" in v["start"]["fail"] for v in N.values()))
print("balcony_access in start fail, fixed by fix1:", sum("balcony_access" in v["start"]["fail"] and "balcony_access" not in v["fix1"]["fail"] for v in N.values()))
print("kitchen gaps start/fix1:", sum(bool(v["start"]["gaps"]) for v in N.values()), sum(bool(v["fix1"]["gaps"]) for v in N.values()),
      "companions fix1 cases", sum(v["fix1"]["companions"] > 0 for v in N.values()))
w = sorted(((max(v["wall"]), k) for k, v in N.items() if "wall" in v), reverse=True)
print("slowest", w[:4], "total wall mean", sum(sum(v["wall"]) for v in N.values()) / len(N))
cut = [k for k in N if (N[k]["search"][0] or {}).get("exhausted") is False or (N[k]["search"][1] or {}).get("exhausted") is False]
print("cases with a search not exhausted (time or candidate cap)", len(cut))
diff = [k for k in cut if full(O[k]) != full(N[k]) or O[k]["status"] != N[k]["status"]]
print("  of those, with changed pass/status vs T1:", diff)
changed_status = [k for k in O if O[k]["status"] != N[k]["status"]]
print("status changed", len(changed_status), [(k, O[k]["status"], N[k]["status"]) for k in changed_status][:12])
if len(sys.argv) > 3 and Lost:
    here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [".", "tools", here]
    sp = importlib.util.spec_from_file_location("sk", os.path.join(here, "sweep_kitchen_balcony_2026-11-25.py"))
    X = importlib.util.module_from_spec(sp); sp.loader.exec_module(X)
    from sw import G
    L = set(Lost)
    for k, jb in X.jobs():
        kk = json.dumps(k)
        if kk in L:
            st = G.run_steps(jb["base_inputs"], O[kk]["steps"])
            print("REPLAY of T1 steps under new code", k, "fail", [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]],
                  "stopped_at", st["stopped_at"])
