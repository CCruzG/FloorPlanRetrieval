"""Graph tools on the thin chain (2026-11-18): identity of run_steps(inputs, []) with
server._generate_plan(realiser="relative"), the routes, determinism across two processes.
Needs the retrieval index and the test boundary library (skipped when absent)."""
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"

pytestmark = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index or boundary library not available")


def _inputs(S, name, rank=1):
    e = {x["name"]: x for x in json.load(open(LIB))}[name]
    B = [[v["x"], v["y"]] for v in e["vertices"]]
    ent = [e["entrance"]["x"], e["entrance"]["y"]]
    te = [{"edge_index": i, "type": t} for i, t in enumerate(e.get("edgeTypes") or []) if t]
    req = e.get("requirements") or {}
    r = S.app.test_client().post("/retrieve", json={
        "boundary": B, "entrance_point": ent, "requirements": req, "topn": rank,
        "typed_edges": te}).get_json()
    return {"fp": r["plans"][rank - 1], "boundary": B, "entrance_point": ent,
            "typed_edges": te, "requirements": req}


@pytest.fixture(scope="module")
def S():
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(NPZ), data_dir=str(DATA),
                                               logger=logging.getLogger("t"))
    return S


def _rooms(plan):
    return json.dumps(plan["rooms"], sort_keys=True, default=str)


@pytest.mark.parametrize("name", ["test_boundary_001b", "test_boundary_005b"])
def test_identity_with_generate_plan(S, name):
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, name)
    ref = S._generate_plan(inp["fp"], inp["boundary"], inp["entrance_point"],
                           typed_edges=inp["typed_edges"], requirements=inp["requirements"],
                           realiser="relative")
    out = graph_tools.run_steps(inp, [])
    assert _rooms(out["plan"]) == _rooms(ref["plan"])
    assert json.dumps(out["sensors"], sort_keys=True, default=str) == \
        json.dumps(ref["sensors"], sort_keys=True, default=str)
    assert json.dumps(out["spec"], sort_keys=True, default=str) == \
        json.dumps(ref["spec"], sort_keys=True, default=str)
    assert out["log"] == [] and out["stopped_at"] is None


def test_run_steps_logs_and_stops_on_reject(S):
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, "test_boundary_001b")
    base = graph_tools.run_steps(inp, [])
    w = next(w for w in base["observation"]["walls"] if not w["degenerate"])
    steps = [{"tool": "set_t", "params": {"wall": w["id"], "t": w["t"] + 0.1}},
             {"tool": "set_t", "params": {"wall": w["id"], "t": 9}},
             {"tool": "set_t", "params": {"wall": w["id"], "t": 0.5}}]
    out = graph_tools.run_steps(inp, steps)
    assert len(out["log"]) == 2 and out["stopped_at"] == 1
    assert out["log"][0]["rejected"] is None and out["log"][0]["changes"]
    assert out["log"][0]["sensors"]["total"] == out["initial"]["total"]
    assert "outside" in out["log"][1]["rejected"]
    # the state is the one after step 0
    after0 = graph_tools.run_steps(inp, steps[:1])
    assert _rooms(out["plan"]) == _rooms(after0["plan"])


def test_routes(S):
    inp = _inputs(S, "test_boundary_001b")
    c = S.app.test_client()
    sc = c.get("/graph_tools/schema").get_json()
    assert {t["name"] for t in sc["tools"]} == {"move_node", "set_t", "set_line", "swap_rooms", "set_adjacency", "set_connection", "assign_cell", "slide_entrance", "absorb_hall"}
    gen = c.post("/generate", json={**inp, "realiser": "relative"}).get_json()
    r = c.post("/graph_tools/run", json={**inp, "steps": []}).get_json()
    assert r["status"] == "ok"
    assert json.dumps(r["rooms"], sort_keys=True) == json.dumps(gen["rooms"], sort_keys=True)
    assert r["sensors"]["summary"] == gen["sensors"]["summary"]
    assert {"observation", "log"} <= set(r) and r["log"] == []
    r2 = c.post("/graph_tools/run", json={**inp, "steps": [
        {"tool": "swap_rooms", "params": {"a": "r_2", "b": "r_3"}},
        {"tool": "nope", "params": {}}]}).get_json()
    assert len(r2["log"]) == 2 and r2["log"][1]["rejected"] and r2["stopped_at"] == 1
    assert c.post("/graph_tools/run", json={**inp, "realiser": "grid"}).status_code == 400
    assert c.post("/graph_tools/run", json={**inp, "steps": "x"}).status_code == 400


def _d24(out):
    return next(c for c in out["sensors"]["checks"] if c["sensor"] == "min_room_size")


def test_set_connection_open_kitchen_001b(S):
    """001b rank 1 (relative): the kitchen r_2 opens to the living room (r_0/primary).
    Before: closed rule, r_2 fails (edge 2077/2400). After: open rule (open wall on a long side,
    1.2 m core), r_2 passes, the living component is judged jointly, r_3 still fails."""
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, "test_boundary_001b")
    base = graph_tools.run_steps(inp, [])
    assert _d24(base)["kitchen_rules"]["r_2"] == {"rule": "closed"}
    assert _d24(base)["failing_rooms"] == ["r_3", "r_2"]
    out = graph_tools.run_steps(inp, [{"tool": "set_connection",
                                       "params": {"u": "r_0/primary", "v": "r_2", "type": "open"}}])
    assert out["stopped_at"] is None and out["log"][0]["rejected"] is None
    d = _d24(out)
    assert d["kitchen_rules"]["r_2"]["rule"] == "open" and d["kitchen_rules"]["r_2"]["min_edge_mm"] == 1200
    assert d["kitchen_rules"]["r_2"]["component"] == "r_0/primary"
    assert d["failing_rooms"] == ["r_3"]
    assert out["sensors"]["summary"]["passed"] == base["sensors"]["summary"]["passed"] == 14   # +1: balcony_frontage (2026-11-27)
    # the realiser carries the connection through (reconcile_edges keeps connection 2)
    edge = next(e for e in out["plan"]["edges"] if {e["u"], e["v"]} == {"r_0/primary", "r_2"})
    assert edge["connection"] == 2


def test_set_connection_door_follows_open(S):
    """derive_doors reads connection 1 only: opening a door edge removes that door."""
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, "test_boundary_001b")
    base = graph_tools.run_steps(inp, [])
    out = graph_tools.run_steps(inp, [{"tool": "set_connection",
                                       "params": {"u": "r_0/circ0a", "v": "r_2", "type": "open"}}])
    assert len(out["plan"]["doors"]) == len(base["plan"]["doors"]) - 1


def test_set_connection_rejections_in_run_steps(S):
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, "test_boundary_001b")
    # not in the Spec; no-op; private room
    for params, why in [({"u": "r_2", "v": "r_3", "type": "door"}, "no adjacency"),
                        ({"u": "r_2", "v": "r_0/circ0a", "type": "door"}, "no-op"),
                        ({"u": "r_4", "v": "r_0/primary", "type": "open"}, "private")]:
        out = graph_tools.run_steps(inp, [{"tool": "set_connection", "params": params}])
        assert out["stopped_at"] == 0 and why in out["log"][0]["rejected"]
    # an adjacency whose rooms do not touch once realised: rejected after realisation,
    # the state stays the last accepted one (the added adjacency)
    steps = [{"tool": "set_adjacency", "params": {"u": "r_2", "v": "r_3", "present": True}},
             {"tool": "set_connection", "params": {"u": "r_2", "v": "r_3", "type": "door"}}]
    out = graph_tools.run_steps(inp, steps)
    assert out["stopped_at"] == 1 and "not touching" in out["log"][1]["rejected"]
    only_adj = graph_tools.run_steps(inp, steps[:1])
    assert _rooms(out["plan"]) == _rooms(only_adj["plan"])
    assert json.dumps(out["spec"], sort_keys=True, default=str) == \
        json.dumps(only_adj["spec"], sort_keys=True, default=str)


def _edge_conns(spec):
    return {frozenset((str(e["u"]), str(e["v"]))): e["connection"] for e in spec["adjacencies"]}


def test_swap_rooms_living_with_bedroom_001b(S, capsys):
    """001b rank 1: swap the living room (selected by its hallway node r_0/circ0a) with the
    bedroom r_3. Members of r_0 that are primary or nook take 'bedroom'; hallway and storage keep
    their labels. Open edges from r_0 to other rooms become doors. Prints labels, edges, sensors."""
    from packages.floorplan_core import graph_tools
    inp = _inputs(S, "test_boundary_001b")
    base = graph_tools.run_steps(inp, [])
    out = graph_tools.run_steps(inp, [{"tool": "swap_rooms", "params": {"a": "r_0/circ0a", "b": "r_3"}}])
    lg = out["log"][0]
    # rejected for a short wall, or (access guard, 2026-11-26) because the swap cuts a room off
    assert (lg["rejected"] is None or "wall" in lg["rejected"] or "touching" in lg["rejected"]
            or "before the step and fails after it" in lg["rejected"])
    before = {n["id"]: n["label"] for n in base["spec"]["nodes"]}
    after = {n["id"]: n["label"] for n in out["spec"]["nodes"]}
    kinds = {n["id"]: n["kind"] for n in base["spec"]["nodes"]}
    if lg["rejected"] is None:
        for nid, k in kinds.items():
            if nid.startswith("r_0") and k in ("circ", "stor"):
                assert after[nid] == before[nid]
            elif nid.startswith("r_0") and k in ("primary", "nook"):
                assert after[nid] == before["r_3"]
        assert after["r_3"] == before["r_0/primary"]
        c0, c1 = _edge_conns(base["spec"]), _edge_conns(out["spec"])
        changed = {tuple(sorted(k)): (c0[k], c1[k]) for k in c0 if c0[k] != c1[k]}
        assert all(v == (2, 1) for v in changed.values())
        assert all(("r_0" in k[0] or "r_0" in k[1]) and not (k[0].startswith("r_0") and k[1].startswith("r_0"))
                   for k in changed)
    print("001b swap living/r_3", json.dumps({
        "rejected": lg["rejected"], "labels_before": before, "labels_after": after,
        "edges_changed": changed if lg["rejected"] is None else None,
        "warnings": lg["warnings"], "sensors_before": base["initial"], "sensors_after": lg.get("sensors")},
        default=str))


NOOK_PLAN = "6079"      # gate set: r_4/nook0 (a nook of the living room r_4)


def test_swap_rooms_nook_room_6079():
    """Plan 6079 (gate set), own boundary: swap the room of the nook r_4/nook0 with the bedroom r_3.
    Primary and nook take the bedroom label; the hallway arms keep theirs; r_3 takes living."""
    from packages.floorplan_core import graph_tools
    f = DATA / f"{NOOK_PLAN}.json"
    if not f.exists():
        pytest.skip("plan 6079 not available")
    p = json.load(open(f))
    e = p["entrance"]
    inp = {"fp": p, "boundary": [[q[0], q[1]] for q in p["boundary"]],
           "entrance_point": [e[0], (e[1] + e[3]) / 2], "typed_edges": [], "requirements": None}
    out = graph_tools.run_steps(inp, [{"tool": "swap_rooms", "params": {"a": "r_4/nook0", "b": "r_3"}}])
    assert out["log"][0]["rejected"] is None and out["stopped_at"] is None
    lab = {n["id"]: n["label"] for n in out["spec"]["nodes"]}
    assert lab["r_4/primary"] == lab["r_4/nook0"] == "bedroom" and lab["r_3"] == "living"
    assert lab["r_4/circ0"] == lab["r_4/circ1"] == "hallway"
    assert "entry_private:r_4" in out["log"][0]["warnings"]
    d = out["spec"]["demands"]
    assert d["r_4/nook0"]["min_area"] == 0.0 and d["r_4/nook0"]["min_edge"] == 0.0


_SCRIPT = r"""
import hashlib, json, logging, sys
sys.path.insert(0, %(repo)r)
from apps.api import server as S
from packages.floorplan_core.index_store import build_index_store_from_npz
from packages.floorplan_core import graph_tools
S.INDEX_STORE = build_index_store_from_npz(npz_path=%(npz)r, data_dir=%(data)r, logger=logging.getLogger("t"))
e = {x["name"]: x for x in json.load(open(%(lib)r))}["test_boundary_001b"]
B = [[v["x"], v["y"]] for v in e["vertices"]]
ent = [e["entrance"]["x"], e["entrance"]["y"]]
te = [{"edge_index": i, "type": t} for i, t in enumerate(e.get("edgeTypes") or []) if t]
req = e.get("requirements") or {}
r = S.app.test_client().post("/retrieve", json={"boundary": B, "entrance_point": ent, "requirements": req, "topn": 1, "typed_edges": te}).get_json()
inp = {"fp": r["plans"][0], "boundary": B, "entrance_point": ent, "typed_edges": te, "requirements": req}
base = graph_tools.run_steps(inp, [])
wid = next(w["id"] for w in base["observation"]["walls"] if not w["degenerate"])
steps = [{"tool": "set_t", "params": {"wall": wid, "t": 0.6}},
         {"tool": "swap_rooms", "params": {"a": "r_2", "b": "r_3"}},
         {"tool": "set_adjacency", "params": {"u": "r_2", "v": "r_3", "present": True}}]
out = graph_tools.run_steps(inp, steps)
blob = json.dumps({k: out[k] for k in ("plan", "sensors", "observation", "log", "spec")}, sort_keys=True, default=str)
print(hashlib.sha256(blob.encode()).hexdigest())
"""


def test_determinism_two_processes():
    code = _SCRIPT % {"repo": str(REPO), "npz": str(NPZ), "data": str(DATA), "lib": str(LIB)}
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    hs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env=env, cwd=str(REPO), timeout=600)
        assert p.returncode == 0, p.stderr[-800:]
        hs.append(p.stdout.strip().splitlines()[-1])
    assert hs[0] == hs[1] and len(hs[0]) == 64
