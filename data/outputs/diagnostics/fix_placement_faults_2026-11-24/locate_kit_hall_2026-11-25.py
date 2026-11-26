"""Where do the KIT-HALL open edges of the kitchen-fault cases come from? Per case with the fault in the T1
file: the source-plan edge kitchen-hall (connection), the Spec adjacency before any step, and the steps
that open it. Run: PYTHONHASHSEED=0 .venv/bin/python <this> <sw json>"""
import sys, json, os, importlib.util
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [".", "tools", here]
spec_ = importlib.util.spec_from_file_location("sk", os.path.join(here, "sweep_kitchen_balcony_2026-11-25.py"))
X = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(X)
from sw import G
from packages.floorplan_core.topo_sensors import kitchen_open_gaps
if len(sys.argv) > 2 and sys.argv[2] == "nocomp":      # replay the old states without the companion rule
    G.kitchen_companions = lambda *a, **k: {"changes": [], "warnings": []}
from packages.floorplan_core.placement_rule import rule_pass
N = {json.dumps(k): v for k, v in json.load(open(sys.argv[1]))}
n = 0
for k, jb in X.jobs():
    v = N.get(json.dumps(k))
    if not v or "err" in v: continue
    b = jb["base_inputs"]
    st = G.run_steps(b, v["steps"])
    gaps = kitchen_open_gaps(st["plan"], G._mm_per_unit(st["spec"]))
    pl = st["plan"]; kk_ = 18
    from shapely.geometry import Polygon
    P = {r["id"]: Polygon(r["polygon"]) for r in pl["rooms"]}; L = {r["id"]: r["type"] for r in pl["rooms"]}
    old = []
    for r in P:
        if L[r] != "kitchen": continue
        touch = []
        for e in pl["edges"]:
            if r in (e["u"], e["v"]):
                o = e["v"] if e["u"] == r else e["u"]
                if L[o] in ("living", "dining", "hallway"):
                    touch.append((L[o], o, e["connection"], round(P[r].boundary.intersection(P[o].buffer(1e-6)).length * kk_, 2)))
        liv = [x for x in touch if x[0] in ("living", "dining") and x[3] >= 1.2]
        if any(x[0] == "hallway" and x[2] == 2 for x in touch) and liv and any(x[2] != 2 for x in liv): old.append((r, touch))
    if old and not gaps: print("OLD-ONLY", k, old, [(r["id"], r["type"], r.get("label")) for r in pl["rooms"]][:8])
    if not gaps: continue
    n += 1
    lab = {str(r["id"]): r["label"] for r in b["fp"]["rooms"]}
    src = [(e["u"], e["v"], e.get("connection")) for e in b["fp"]["edges"]
           if {lab.get(str(e["u"])), lab.get(str(e["v"]))} == {"Kitchen", "LivingRoom"} or "Kitchen" in (lab.get(str(e["u"])), lab.get(str(e["v"])))]
    st0 = G.run_steps(b, [])
    nodes = {str(x["id"]): G._node_label(x) for x in st0["spec"]["nodes"]}
    a0 = [(e["u"], e["v"], e.get("connection")) for e in st0["spec"]["adjacencies"] if "kitchen" in (nodes[str(e["u"])], nodes[str(e["v"])])]
    opens = [s for s in v["steps"] if s["tool"] == "set_connection" and s["params"]["type"] == "open"]
    rs = rule_pass(b)["steps"]
    src_of = ["rule" if o in rs else "search/agent" for o in opens] if (opens := [s for s in v["steps"] if s["tool"] == "set_connection" and s["params"]["type"] == "open"]) else ["no open step (swap_rooms or source plan)"]
    print(k[:1], k[3:], "SOURCE", src_of, "tools", [s["tool"] for s in v["steps"]], "\n  source kitchen edges", src, "\n  spec0 kitchen adjacencies", a0, "\n  open steps", opens, "\n  gaps", [(g["kitchen"], g["partner"], g["connection"], g["wall_mm"]) for g in gaps])
print("cases with gap", n)
