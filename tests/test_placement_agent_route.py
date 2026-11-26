"""POST /placement_agent/run (C7, 2026-11-20). Replay on a recorded transcript; cli and local
with the model call patched (no network, no CLI). Needs the retrieval index, the boundary
library and the floor plate library (skipped when absent)."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"
TRANSCRIPT = REPO / "data/outputs/agent/2026-11-20_tp002-u2_11.json"

pytestmark = pytest.mark.skipif(
    not (NPZ.exists() and DATA.exists() and LIB.exists() and TRANSCRIPT.exists()),
    reason="index, boundary library or recorded transcript not available")

KEYS = ("fp", "boundary", "entrance_point", "typed_edges", "requirements")


@pytest.fixture(scope="module")
def D():
    import diag_placement_rule as D
    D.S = D.load_server()
    return D


@pytest.fixture(scope="module")
def body(D):
    inp = D.plate_inputs(D.S)[1]  # test-plate-002 u2, the recorded transcript's case
    return {k: inp[k] for k in KEYS}


@pytest.fixture(scope="module")
def recorded():
    return json.loads(TRANSCRIPT.read_text())


@pytest.fixture
def client(D, tmp_path, monkeypatch):
    monkeypatch.setattr(D.S, "PLACEMENT_AGENT_OUT", tmp_path)
    return D.S.app.test_client()


def test_bad_mode(client, body):
    assert client.post("/placement_agent/run", json={**body, "mode": "api"}).status_code == 400
    assert client.post("/placement_agent/run", json=body).status_code == 400


def test_replay_matches_transcript(client, body, recorded):
    r = client.post("/placement_agent/run", json={**body, "mode": "replay", "transcript": recorded})
    assert r.status_code == 200
    d = r.get_json()
    assert d["status"] == "solved" and d["steps"] == recorded["steps"]
    assert d["n_rule_steps"] == recorded["n_rule_steps"]
    # replayed, not copied; the transcript was recorded with 7 sensors, there are 15 since 2026-11-26 (door_fits, hall_width, entrance_clear, walk)
    rf = recorded["final_sensors"]
    assert d["final_sensors"] == {**rf, "passed": rf["passed"] + 8, "total": rf["total"] + 8, "shortfalls": {}}
    assert d["sensors_before"]["passed"] < d["sensors_before"]["total"]
    assert d["turns"] and all(set(t) == {"tool", "params", "why", "accepted", "summary"}
                              for t in d["turns"])
    # the returned steps through /graph_tools/run give the same sensors
    g = client.post("/graph_tools/run", json={**body, "steps": d["steps"]}).get_json()
    assert g["sensors"]["summary"]["passed"] == d["final_sensors"]["passed"]
    assert g["stopped_at"] is None


def test_replay_by_file_name(client, body, recorded, monkeypatch, D):
    monkeypatch.setattr(D.S, "PLACEMENT_AGENT_OUT", TRANSCRIPT.parent)
    r = client.post("/placement_agent/run", json={**body, "mode": "replay",
                                                  "transcript": "../../" + TRANSCRIPT.name})
    assert r.status_code == 200 and r.get_json()["steps"] == recorded["steps"]
    r = client.post("/placement_agent/run", json={**body, "mode": "replay", "transcript": "nope.json"})
    assert r.status_code == 400
    r = client.post("/placement_agent/run", json={**body, "mode": "replay"})
    assert r.status_code == 400


def test_cli_patched(client, body, recorded, monkeypatch, D):
    import run_placement_agent as R
    seen = {}

    def fake(case, inputs, a, out_dir, init_only=False, timeout_s=None):
        seen.update(case=case, keys=sorted(inputs), timeout=timeout_s, model=a.model,
                    no_search=a.no_search)
        return {"tr": recorded}

    monkeypatch.setattr(R, "run_cli", fake)
    d = client.post("/placement_agent/run", json={**body, "mode": "cli"}).get_json()
    assert seen["case"] == "app" and seen["timeout"] == 300 and set(KEYS) <= set(seen["keys"])
    assert seen["no_search"] is False
    client.post("/placement_agent/run", json={**body, "mode": "cli", "use_search": False})
    assert seen["no_search"] is True
    assert d["status"] == "solved" and d["steps"] == recorded["steps"] and d["wall_s"] >= 0

    def boom(*a, **k):
        raise TimeoutError("the CLI run exceeded 300 s")

    monkeypatch.setattr(R, "run_cli", boom)
    r = client.post("/placement_agent/run", json={**body, "mode": "cli"})
    d = r.get_json()
    assert r.status_code == 200 and d["status"] == "model_error" and "300 s" in d["reason"]


def test_local_patched(client, body, monkeypatch, tmp_path):
    import run_placement_agent as R
    made = {}

    class Scripted:
        def __init__(self, model, max_tokens, client=None, **kw):
            made.update(model=model, base_url=str(client.base_url))
            self.name = model

        def __call__(self, system, messages, tools):
            return {"content": [{"type": "tool_use", "id": "t1", "name": "finish",
                                 "input": {"status": "stuck", "reason": "scripted", "why": "w"}}],
                    "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 1}}

    monkeypatch.setattr(R, "AnthropicModel", Scripted)
    d = client.post("/placement_agent/run", json={**body, "mode": "local", "use_search": False}).get_json()
    assert made["model"] == "qwen3.8:27b" and "11434" in made["base_url"]
    assert d["status"] == "stuck" and d["reason"] == "scripted" and d["reverted"] is False
    assert d["transcript_path"] and Path(d["transcript_path"]).parent == tmp_path
    assert "_app_" in Path(d["transcript_path"]).name

    class Failing(Scripted):
        def __call__(self, *a):
            raise ConnectionError("ollama down")

    monkeypatch.setattr(R, "AnthropicModel", Failing)
    d = client.post("/placement_agent/run", json={**body, "mode": "local", "use_search": False}).get_json()
    assert d["status"] == "model_error" and "ollama down" in d["reason"]


def test_local_search_solves_without_model(client, body, monkeypatch):
    """Default use_search: the search solves test-plate-002 u2; the model is never called."""
    import run_placement_agent as R

    class Never:
        def __init__(self, model, max_tokens, client=None, **kw):
            self.name = model

        def __call__(self, *a):
            raise AssertionError("the model must not be called")

    monkeypatch.setattr(R, "AnthropicModel", Never)
    d = client.post("/placement_agent/run", json={**body, "mode": "local"}).get_json()
    assert d["status"] == "solved_by_search" and d["final_sensors"]["gates_pass"]
    assert d["turns"] == [] and d["search"]["solved"] and d["search"]["evaluated"] > 0
    assert d["n_rule_steps"] == len(d["steps"])
