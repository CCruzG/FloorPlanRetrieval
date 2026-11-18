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
    assert {t["name"] for t in sc["tools"]} == {"move_node", "set_t", "swap_nodes", "set_adjacency"}
    gen = c.post("/generate", json={**inp, "realiser": "relative"}).get_json()
    r = c.post("/graph_tools/run", json={**inp, "steps": []}).get_json()
    assert r["status"] == "ok"
    assert json.dumps(r["rooms"], sort_keys=True) == json.dumps(gen["rooms"], sort_keys=True)
    assert r["sensors"]["summary"] == gen["sensors"]["summary"]
    assert {"observation", "log"} <= set(r) and r["log"] == []
    r2 = c.post("/graph_tools/run", json={**inp, "steps": [
        {"tool": "swap_nodes", "params": {"a": "r_2", "b": "r_3"}},
        {"tool": "nope", "params": {}}]}).get_json()
    assert len(r2["log"]) == 2 and r2["log"][1]["rejected"] and r2["stopped_at"] == 1
    assert c.post("/graph_tools/run", json={**inp, "realiser": "grid"}).status_code == 400
    assert c.post("/graph_tools/run", json={**inp, "steps": "x"}).status_code == 400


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
         {"tool": "swap_nodes", "params": {"a": "r_2", "b": "r_3"}},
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
