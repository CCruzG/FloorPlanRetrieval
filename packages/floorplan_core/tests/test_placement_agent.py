"""Placement agent loop (C4). No network: a scripted model returns pre-set responses.
Needs the retrieval index and the test boundary library (skipped when absent)."""
import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"

pytestmark = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index or boundary library not available")


class Scripted:
    """Returns pre-set responses in order; records the messages it received."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, system, messages, tools):
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "tools": tools})
        if not self.responses:
            raise RuntimeError("script exhausted")
        return self.responses.pop(0)


def use(name, inp, n=[0]):
    n[0] += 1
    return {"type": "tool_use", "id": f"tu_{n[0]}", "name": name, "input": inp}


def resp(*blocks, text="", inp=100, out=10):
    content = ([{"type": "text", "text": text}] if text else []) + list(blocks)
    return {"content": content, "stop_reason": "tool_use",
            "usage": {"input_tokens": inp, "output_tokens": out}}


def finish(status="solved", reason="done"):
    return resp(use("finish", {"status": status, "reason": reason}))


@pytest.fixture(autouse=True)
def _no_search(request, monkeypatch):
    """The loop tests run without the search stage (it has its own tests, test_placement_search)."""
    from packages.floorplan_core import placement_search
    monkeypatch.setattr(placement_search, "search", lambda *a, **k: {
        "candidates": [], "best": None, "evaluated": 0, "wall_s": 0.0, "exhausted": True})


@pytest.fixture(scope="module")
def D():
    import diag_placement_rule as D
    D.S = D.load_server()
    return D


@pytest.fixture(scope="module")
def inp001b(D):
    return D.boundary_inputs(D.S, "test_boundary_001b")


@pytest.fixture(scope="module")
def rule001b(inp001b):
    from packages.floorplan_core.placement_rule import rule_pass
    return rule_pass(inp001b)


def _blocks(msg, kind):
    return [b for b in msg["content"] if b.get("type") == kind]


def _results(call):
    last = call["messages"][-1]
    assert last["role"] == "user"
    return last["content"]


def test_tools_and_prompt(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([finish("stuck")])
    A.run(inp001b, m, with_image=False, use_rule=False)
    names = [t["name"] for t in m.calls[0]["tools"]]
    assert names == ["move_node", "set_t", "set_line", "swap_rooms", "set_adjacency",
                     "set_connection", "assign_cell", "move_node_to_cell", "split_cell", "slide_entrance",
                     "absorb_hall", "diagnose", "undo_last", "restore", "check",
                     "finish"]
    assert A.PROMPT_VERSION == "p11"
    assert "set_line" in A.SYSTEM_PROMPT and "Keep circulation" in A.SYSTEM_PROMPT
    assert "Do not finish with a deficit moved from one room to another." in A.SYSTEM_PROMPT
    assert "Checks are judged when you finish" in A.SYSTEM_PROMPT
    assert all({"name", "description", "input_schema"} <= set(t) for t in m.calls[0]["tools"])
    assert m.calls[0]["system"] == A.SYSTEM_PROMPT
    assert len(A.SYSTEM_PROMPT.split()) < 1500  # limit 1,100 -> 1,500 (2026-11-26; no measurement behind either)
    for t in m.calls[0]["tools"]:
        assert "why" in t["input_schema"]["properties"], t["name"]
        assert "why" in t["input_schema"]["required"], t["name"]


def test_scripted_rule_steps_match_rule(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    rs = rule001b["steps"]
    m = Scripted([resp(use(s["tool"], s["params"])) for s in rs] + [finish("solved")])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["steps"] == rs and tr["reverted"] is False
    assert tr["final_sensors"] == rule001b["sensors_after"]
    assert tr["status"] == "solved"
    # daylight still fails on 001b, so the solved claim is false
    assert tr["claimed_solved_false"] is True
    assert "min_room_size" not in [c["sensor"] for c in tr["final_sensors"]["failing"]]
    assert "min_room_size" in tr["checks_fixed"]
    assert tr["input_tokens"] == 100 * len(m.calls)


def test_rejected_step_reaches_model_and_run_continues(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([resp(use("set_t", {"wall": "no_such_wall", "t": 0.5})), finish("stuck")])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    res = _results(m.calls[1])
    assert res[0]["type"] == "tool_result" and res[0].get("is_error") is True
    assert "no_such_wall" in json.dumps(res[0]["content"]) or "wall" in json.dumps(res[0]["content"])
    assert tr["steps"] == []
    assert tr["status"] == "stuck"
    assert tr["turns"][0]["results"][0]["accepted"] is False


def test_undo_last_restores_state(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    step = rule001b["steps"][0]
    m = Scripted([resp(use(step["tool"], step["params"])), resp(use("undo_last", {})),
                  finish("stuck")])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    from packages.floorplan_core import graph_tools as G
    base = A._summary(G.run_steps(inp001b, [])["sensors"])
    assert tr["steps"] == []
    assert tr["final_sensors"] == base
    assert tr["turns"][1]["results"][0]["accepted"] is True


def test_undo_never_drops_rule_steps(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    assert rule001b["steps"], "001b rule pass must give steps"
    m = Scripted([resp(use("undo_last", {})), finish("stuck")])
    tr = A.run(inp001b, m, with_image=False, use_rule=True)
    assert _results(m.calls[1])[0].get("is_error") is True
    assert tr["steps"] == rule001b["steps"]
    assert tr["n_rule_steps"] == len(rule001b["steps"])


def test_budget_stop_at_16_tool_calls(inp001b):
    from packages.floorplan_core import placement_agent as A
    script = [resp(use("set_t", {"wall": "p5w0", "t": round(0.30 + 0.01 * i, 2)}))
              for i in range(40)]
    m = Scripted(script)
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["status"] == "budget"
    assert len(m.calls) == 16
    assert tr["steps"] == []                     # reverted to the rule's (here empty) state
    assert len(tr["model_steps_attempted"]) == 16 and tr["reverted"] is True


def test_budget_bad_calls_and_tokens(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([resp(use("set_t", {"wall": "zz", "t": 0.5})) for _ in range(20)])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["status"] == "budget" and len(m.calls) == 9
    m = Scripted([resp(use("undo_last", {}), inp=80_000) for _ in range(5)])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["status"] == "budget" and len(m.calls) == 2


def test_false_solved_claim_flagged(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([finish("solved")])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["claimed_solved_false"] is True
    assert tr["status"] == "solved"
    assert tr["finish"]["check"]["failing"]


def test_stuck_is_not_a_false_claim(inp001b):
    from packages.floorplan_core import placement_agent as A
    tr = A.run(inp001b, Scripted([finish("needs_topology", "no")]), with_image=False,
               use_rule=False)
    assert tr["claimed_solved_false"] is False and tr["status"] == "needs_topology"


def test_model_error_and_no_tool_call(inp001b):
    from packages.floorplan_core import placement_agent as A
    tr = A.run(inp001b, Scripted([]), with_image=False, use_rule=False)
    assert tr["status"] == "model_error"
    tr = A.run(inp001b, Scripted([resp(text="I am done.")]), with_image=False, use_rule=False)
    assert tr["status"] == "no_tool_call"


def test_replay_gives_final_sensors(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    rs = rule001b["steps"]
    m = Scripted([resp(use(s["tool"], s["params"])) for s in rs] + [finish("solved")])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert A.replay(inp001b, tr) == tr["final_sensors"] == rule001b["sensors_after"]


def _extra_step(n=0):
    return resp(use("set_t", {"wall": "p5w0", "t": round(0.31 + 0.01 * n, 2),
                              "why": "probe"}))


def test_revert_on_stuck_keeps_rule_state(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([_extra_step(), _extra_step(1), finish("stuck")])
    tr = A.run(inp001b, m, with_image=False, use_rule=True)
    assert tr["status"] == "stuck" and tr["reverted"] is True
    assert tr["steps"] == rule001b["steps"]
    assert [x["tool"] for x in tr["model_steps_attempted"]] == ["set_t", "set_t"]
    assert tr["final_sensors"] == rule001b["sensors_after"]
    assert tr["checks_broken"] == [] and tr["checks_fixed"] == []
    assert A.replay(inp001b, tr) == tr["final_sensors"]


def test_revert_on_budget_and_other_stops(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([_extra_step(i) for i in range(30)])
    tr = A.run(inp001b, m, with_image=False, use_rule=True)
    assert tr["status"] == "budget" and tr["reverted"] is True
    assert tr["steps"] == rule001b["steps"] and len(tr["model_steps_attempted"]) == 16
    assert A.replay(inp001b, tr) == tr["final_sensors"] == rule001b["sensors_after"]
    for script, status in (([_extra_step(), finish("needs_topology", "x")], "needs_topology"),
                           ([_extra_step()], "model_error"),
                           ([_extra_step(), resp(text="done")], "no_tool_call")):
        tr = A.run(inp001b, Scripted(script), with_image=False, use_rule=True)
        assert tr["status"] == status and tr["reverted"] is True
        assert tr["steps"] == rule001b["steps"] and len(tr["model_steps_attempted"]) == 1
        assert tr["final_sensors"] == rule001b["sensors_after"]


def test_solved_keeps_model_state_even_when_claim_false(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([_extra_step(), finish("solved")])
    tr = A.run(inp001b, m, with_image=False, use_rule=True)
    assert tr["status"] == "solved" and tr["reverted"] is False
    assert tr["claimed_solved_false"] is True        # daylight still fails on 001b
    assert len(tr["steps"]) == len(rule001b["steps"]) + 1
    assert tr["model_steps_attempted"] == tr["steps"][-1:]
    assert A.replay(inp001b, tr) == tr["final_sensors"]


def test_why_is_stripped_from_steps_and_kept_in_transcript(inp001b, rule001b):
    from packages.floorplan_core import placement_agent as A
    step = rule001b["steps"][0]
    m = Scripted([resp(use(step["tool"], {**step["params"], "why": "lift the kitchen"})),
                  resp(use("finish", {"status": "solved", "reason": "r", "why": "all clear"}))])
    tr = A.run(inp001b, m, with_image=False, use_rule=False)
    assert tr["steps"] == [step]
    assert "why" not in json.dumps(tr["steps"])
    assert tr["turns"][0]["tool_calls"][0]["why"] == "lift the kitchen"
    assert "why" not in tr["turns"][0]["tool_calls"][0]["input"]
    assert tr["turns"][0]["results"][0]["why"] == "lift the kitchen"
    assert tr["turns"][1]["tool_calls"][0]["why"] == "all clear"
    assert tr["model_steps_attempted"] == [step]


def test_step_result_reports_circulation(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([_extra_step(), finish("stuck")])
    A.run(inp001b, m, with_image=False, use_rule=True)
    txt = json.dumps(_results(m.calls[1])[0]["content"])
    assert "Circulation" in txt and "change from start" in txt


def test_image_flag(inp001b):
    from packages.floorplan_core import placement_agent as A
    m = Scripted([finish("stuck")])
    A.run(inp001b, m, with_image=False, use_rule=False)
    assert not _blocks(m.calls[0]["messages"][0], "image")
    m = Scripted([finish("stuck")])
    A.run(inp001b, m, with_image=True, use_rule=False)
    imgs = _blocks(m.calls[0]["messages"][0], "image")
    assert len(imgs) == 1
    assert imgs[0]["source"]["type"] == "base64" and imgs[0]["source"]["media_type"] == "image/png"


def test_null_handover_skips_model(inp001b, monkeypatch):
    """No natural case with a null handover was found; the rule pass is stubbed."""
    from packages.floorplan_core import placement_agent as A
    from packages.floorplan_core import graph_tools as G
    s = A._summary(G.run_steps(inp001b, [])["sensors"])
    monkeypatch.setattr(A, "rule_pass", lambda b, steps=None: {
        "steps": [], "handover": None, "log": [], "sensors_before": s, "sensors_after": s,
        "out_of_scope": []})
    m = Scripted([finish("solved")])
    tr = A.run(inp001b, m, with_image=False, use_rule=True)
    assert tr["status"] == "no_handover"
    assert m.calls == []


def test_transcript_written_with_image_files(inp001b, rule001b, tmp_path):
    from packages.floorplan_core import placement_agent as A
    step = rule001b["steps"][0]
    m = Scripted([resp(use(step["tool"], step["params"]), text="try the first wall"),
                  finish("stuck", "test")])
    tr = A.run(inp001b, m, with_image=True, use_rule=False, case="t001b", out_dir=tmp_path)
    files = sorted(p.name for p in tmp_path.iterdir())
    js = [f for f in files if f.endswith(".json")]
    pngs = [f for f in files if f.endswith(".png")]
    assert len(js) == 1 and js[0].endswith("_t001b_1.json")
    assert len(pngs) == 2  # start image and one accepted step
    raw = (tmp_path / js[0]).read_text()
    assert "base64" not in raw and "iVBOR" not in raw
    data = json.loads(raw)
    assert data["initial"]["image"] in pngs
    assert data["turns"][0]["results"][0]["image"] in pngs
    assert data["turns"][0]["text"] == "try the first wall"
    for k in ("version", "model", "prompt_version", "digest_version", "render_version", "inputs",
              "rule", "turns", "steps", "final_sensors", "status", "reason", "checks_fixed",
              "checks_broken", "claimed_solved_false", "input_tokens", "output_tokens",
              "wall_time_s"):
        assert k in data
    assert data["model"] == "scripted" and len(data["inputs"]["input_hash"]) == 64
    # a second run takes the next free integer
    A.run(inp001b, Scripted([finish("stuck")]), with_image=False, use_rule=False,
          case="t001b", out_dir=tmp_path)
    assert (tmp_path / js[0].replace("_1.json", "_2.json")).exists()
    assert A.replay(inp001b, data) == data["final_sensors"]


def test_tool_schemas_use_valid_json_schema_types():
    # The API rejects non-standard types (e.g. "array[number]") with a 400.
    from packages.floorplan_core import placement_agent as A
    valid = {"string", "number", "integer", "boolean", "array", "object", "null"}

    def check(node, where):
        t = node.get("type")
        if t is not None:
            assert t in valid, f"{where}: type {t!r}"
        if t == "array":
            assert "items" in node, f"{where}: array without items"
            check(node["items"], where + ".items")
        for k, v in node.get("properties", {}).items():
            check(v, f"{where}.{k}")

    for tool in A._tools():
        check(tool["input_schema"], tool["name"])


def test_margin_tolerance_one_mm(monkeypatch):
    from packages.floorplan_core import placement_agent as A
    fake = {"a": {"side_margin_m": 0.0999, "area_margin_m2": 1.0},
            "b": {"side_margin_m": 0.0989, "area_margin_m2": 1.0}}
    monkeypatch.setattr(A, "room_margins", lambda obs: fake)
    assert set(A._tight_rooms({})) == {"b"}


def test_group_primary_margin_uses_sensor_union(inp001b, rule001b):
    """001b: bedroom to the lit corner, kitchen opened to the hallway, y1 moved (live run
    2026-11-20_001b_5). The living primary's bbox side is 2.79 m, but the sensor judges the
    living group + open kitchen union, where a 3.1 m square fits; r_2's 0.096 m is real."""
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as A
    s = G.run_steps(inp001b, rule001b["steps"] + [
        {"tool": "swap_rooms", "params": {"a": "r_3", "b": "r_2"}},
        {"tool": "set_connection", "params": {"u": "r_3", "v": "r_0/circ1", "type": "open"}},
        {"tool": "set_line", "params": {"line": "y1", "coord_m": 8.36}}])
    assert s["stopped_at"] is None
    bbox_only = A._tight_rooms(s["observation"])
    assert "r_0/primary" in bbox_only
    tight = A._tight_rooms(s["observation"], plan=s["plan"], spec=s["spec"])
    assert "r_0/primary" not in tight
    assert "r_2" in tight
