"""Agent pass (A1, 2026-11-26): the run starts from the plan after the fix, with no rule and no
search, and keeps the best state (never worse than the plan after the fix). No network."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(Path(__file__).parent))

from test_placement_agent import Scripted, finish, resp, use  # noqa: E402,F401

from packages.floorplan_core import placement_agent as A  # noqa: E402
from packages.floorplan_core import placement_search  # noqa: E402


def _s(passed, failing=(), shortfalls=None, total=14):
    return {"passed": passed, "total": total, "gates_pass": not failing, "shortfalls": shortfalls or {},
            "failing": [{"sensor": n, "failing_rooms": []} for n in failing]}


@pytest.fixture()
def fake_session(monkeypatch):
    """A Session with fake state, to test _keep_best on summaries alone."""
    def make(base, cands):
        S = A.Session({}, with_image=False, agent_pass={"start_steps": []})
        S.start_sensors, S.start_state = base, "after-fix-state"
        S.steps, S.n_rule = [{"i": 0}, {"i": 1}], 1
        S.after_fix_steps = [{"i": 0}]
        S.cands = [([{"i": 0}] + [{"i": k} for k in range(1, c[0] + 1)], c[1]) + tuple(c[2:]) for c in cands]
        monkeypatch.setattr(A, "_summary", lambda x: x)
        monkeypatch.setattr(A.G, "run_steps", lambda base, steps, **k: {"sensors": "rebuilt"})
        return S
    return make


def test_keep_best_takes_more_passes(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(1, _s(11, ["a", "b", "c"])), (2, _s(12, ["a", "b"]))])
    assert S._keep_best() == "agent"
    assert len(S.steps) == 3  # the rule's step plus two


def test_keep_best_tie_goes_to_fewer_steps(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(3, _s(12, ["a", "b"])), (1, _s(12, ["a", "c"]))])
    assert S._keep_best() == "agent"
    assert len(S.steps) == 2


@pytest.mark.parametrize("cand", [
    _s(10, ["a", "b", "c", "d"]),                       # no gain
    _s(9, ["a", "b", "c", "d", "e"]),                   # fewer pass
    _s(12, ["a", "b", "x"]),                            # more pass, but x newly fails
    _s(12, ["a", "b"], {"bedroom": [1.0]}),             # more pass, a room size worse
])
def test_keep_best_never_worse_than_after_fix(fake_session, cand):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(1, cand)])
    assert S._keep_best() == "after_fix"
    assert S.state == "after-fix-state" and S.steps == [{"i": 0}]


def test_keep_best_skips_a_worse_size_but_takes_a_good_one(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"], {"bedroom": [0.5]}),
                     [(1, _s(13, ["a"], {"bedroom": [2.0]})), (2, _s(12, ["a", "b"], {"bedroom": [0.2]}))])
    assert S._keep_best() == "agent"
    assert len(S.steps) == 3


# -- integration on 001b: the plan after the rule fails daylight (no tool fixes it). Counts are read
# from the same run (the registry grows: dev/access adds the hard sensor `walk`), never fixed. ---------

def _after(inp, steps):
    from packages.floorplan_core import graph_tools as G
    return A._summary(G.run_steps(inp, steps)["sensors"])

@pytest.fixture(scope="module")
def after_fix(request):
    D = request.getfixturevalue("D")
    inp = D.boundary_inputs(D.S, "test_boundary_001b")
    from packages.floorplan_core.placement_rule import rule_pass
    return inp, rule_pass(inp)["steps"]


@pytest.fixture(scope="module")
def D():
    import diag_placement_rule as D
    D.S = D.load_server()
    return D


def _no_search(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the agent pass must not search")
    monkeypatch.setattr(placement_search, "search", boom)


def test_pass_starts_from_after_fix_without_search(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([finish("stuck", "nothing to do")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps, "before_sensors": _s(11, ["x"]), "enforce_depth": False})
    assert tr["steps"] == steps and tr["n_rule_steps"] == len(steps)
    assert tr["agent_pass"]["kept"] == "after_fix"
    a = _after(inp, steps)
    assert tr["agent_pass"]["sensors_after_fix"]["passed"] == a["passed"]
    assert tr["rule"]["sensors_before"]["passed"] == 11  # the before-fix sensors, as given
    first = m.calls[0]["messages"][0]["content"][0]["text"]
    assert "Plan before the fix: 11/14" in first and f"after the fix: {a['passed']}/{a['total']}" in first


def test_worse_agent_state_is_not_kept(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([resp(use("swap_rooms", {"a": "r_1", "b": "r_2"})), finish("stuck", "gave up")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps, "enforce_depth": False})
    assert tr["model_steps_attempted"] and tr["reverted"] is True
    assert tr["steps"] == steps and tr["agent_pass"]["kept"] == "after_fix"
    assert tr["final_sensors"]["passed"] >= tr["agent_pass"]["sensors_after_fix"]["passed"]
    assert tr["final_sensors"] == tr["agent_pass"]["sensors_after_fix"]


def test_solved_claim_does_not_keep_a_worse_state(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([resp(use("swap_rooms", {"a": "r_1", "b": "r_2"})), finish("solved", "done")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps, "enforce_depth": False})
    assert tr["final_sensors"]["passed"] == _after(inp, steps)["passed"] and tr["agent_pass"]["kept"] == "after_fix"
    assert A.replay(inp, tr) == tr["final_sensors"]


def test_agent_pass_writes_a_transcript(after_fix, monkeypatch, tmp_path):
    _no_search(monkeypatch)
    inp, steps = after_fix
    tr = A.run(inp, Scripted([finish("stuck", "x")]), with_image=False, out_dir=tmp_path, case="app",
               agent_pass={"start_steps": steps, "enforce_depth": False})
    assert Path(tr["transcript_path"]).is_file()


# -- A2 depth rules, restore, margin (2026-11-26) -----------------------------------------

def test_keep_best_margin_breaks_a_tie(fake_session):
    base = _s(10, ["a", "b", "c", "d"])
    S = fake_session(base, [(1, _s(12, ["a", "b"]), 0.02), (3, _s(12, ["a", "c"]), 0.15)])
    assert S._keep_best() == "agent"
    assert len(S.steps) == 4          # the larger margin wins although it has more steps


def test_keep_best_margin_then_fewer_steps(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(3, _s(12, ["a"]), 0.12), (1, _s(12, ["b"]), 0.12)])
    assert S._keep_best() == "agent" and len(S.steps) == 2


def test_margin_never_blocks_a_state(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(1, _s(11, ["a", "b", "c"]), -0.5)])
    assert S._keep_best() == "agent"


def test_margin_does_not_beat_more_passes(fake_session):
    S = fake_session(_s(10, ["a", "b", "c", "d"]), [(1, _s(12, ["a", "b"]), 0.01), (1, _s(11, ["a", "b", "c"]), 0.5)])
    S._keep_best()
    assert len(S.steps) == 2 and S.steps[-1] == {"i": 1}


def _diag():
    return resp(use("diagnose", {"essential": ["a check fails"], "improvements": [], "plan": ["try a swap"]}))


def _results(call):
    return call["messages"][-1]["content"]


def test_needs_topology_is_refused_until_two_sequences_with_a_swap_and_line(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_search import _line_moves
    sw = {"a": "r_2", "b": "r_3"}
    st = G.run_steps(inp, steps + [{"tool": "swap_rooms", "params": sw}])
    ln = _line_moves(st)[0]["params"]
    m = Scripted([_diag(), finish("needs_topology", "x"),             # refused 1: nothing tried
                  resp(use("set_line", ln)), finish("needs_topology", "x"),   # refused 2: one sequence, no swap
                  resp(use("undo_last", {})), resp(use("swap_rooms", sw)), resp(use("set_line", ln)),
                  finish("needs_topology", "x")])                      # two sequences, swap then line: accepted
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert tr["status"] == "needs_topology"
    assert [r["kind"] for r in tr["refusals"]] == ["depth", "depth"]
    first = _results(m.calls[2])[0]
    assert first["is_error"] and "Untried" in str(first["content"]) and "second" in str(first["content"])
    assert "move_node_to_cell followed by set_line" in str(_results(m.calls[4])[0]["content"])
    assert tr["turns"][-1]["results"][0]["accepted"] is True


def test_at_most_two_refusals(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([_diag(), finish("stuck", "x"), finish("stuck", "x"), finish("stuck", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert tr["status"] == "stuck" and len(tr["refusals"]) == 2
    assert tr["agent_pass"]["kept"] == "after_fix"


def test_restore_before_fix_after_fix_and_best(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    from packages.floorplan_core import graph_tools as G
    m = Scripted([resp(use("restore", {"to": "before_fix"})), resp(use("restore", {"to": "best"})),
                  resp(use("restore", {"to": "after_fix"})), resp(use("restore", {"to": "nowhere"})),
                  finish("stuck", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps, "enforce_depth": False})
    res = [t["results"][0] for t in tr["turns"]]
    assert [r["accepted"] for r in res[:3]] == [True, True, True] and res[3]["accepted"] is False
    assert "before_fix" in res[0]["summary"] and "restored after_fix" in res[1]["summary"]
    assert tr["steps"] == steps
    # before_fix really went back: the state passed one check fewer than after the fix
    before = A._summary(G.run_steps(inp, [])["sensors"])["passed"]
    assert "Sensors %d/" % before in str(_results(m.calls[1])[0]["content"])


def test_solved_with_a_room_under_margin_gets_one_refusal(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    monkeypatch.setattr(A, "_tight_rooms", lambda *a, **k: {"r_1": {"side_margin_m": 0.05}})
    m = Scripted([_diag(), finish("solved", "x"), finish("solved", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert [r["kind"] for r in tr["refusals"]] == ["margin"] and "r_1" in tr["refusals"][0]["text"]
    assert tr["status"] == "solved" and tr["claimed_solved_false"] is True


def test_depth_rules_are_off_without_an_agent_pass(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, _ = after_fix
    tr = A.run(inp, Scripted([finish("stuck", "x")]), with_image=False, use_rule=False)
    assert tr["status"] == "stuck" and "refusals" not in tr


def test_rooms_under_margin_note_in_the_transcript(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    tr = A.run(inp, Scripted([finish("stuck", "x")]), with_image=False,
               agent_pass={"start_steps": steps, "enforce_depth": False})
    assert isinstance(tr["agent_pass"]["rooms_under_margin"], dict)


def _st(reach_ok, rooms=()):
    return {"sensors": {"checks": [{"sensor": "walk", "ok": True, "failing_rooms": []},
                                   {"sensor": "reachability", "ok": reach_ok, "failing_rooms": list(rooms)}]}}


def test_sequence_end_reverts_a_room_that_lost_access():
    """Camilo 2026-11-26: the agent pass judges access at the end of a sequence, not per step."""
    S = A.Session({}, with_image=False, agent_pass={"start_steps": []})
    S.steps = [{"i": 0}]
    S.state = _st(True)
    S._begin_sequence()
    S.steps += [{"i": 1}, {"i": 2}]
    S.state = _st(False, ["r_1"])
    msg = S._end_sequence()
    assert "reverted" in msg and "r_1" in msg
    assert S.steps == [{"i": 0}] and S.state["sensors"]["checks"][1]["ok"]
    assert S.tr["sequence_reverts"][0]["dropped_steps"] == 2


def test_sequence_end_keeps_a_room_that_failed_at_the_start():
    S = A.Session({}, with_image=False, agent_pass={"start_steps": []})
    S.steps, S.state = [{"i": 0}], _st(False, ["r_1"])
    S._begin_sequence()
    S.steps += [{"i": 1}]
    assert S._end_sequence() is None and len(S.steps) == 2


def test_agent_pass_runs_unguarded_per_step_and_search_keeps_the_guard(monkeypatch):
    seen = []
    monkeypatch.setattr(A.G, "run_steps", lambda base, steps, access_guard=True: seen.append(access_guard) or {})
    A.Session({}, with_image=False, agent_pass={"start_steps": []})._run([])
    A.Session({}, with_image=False)._run([])
    assert seen == [False, True]
    assert "check" in {t["name"] for t in A._tools()}


# -- C (2026-11-26, dev/diag): diagnose first ----------------------------------------------------

def test_edit_tools_and_finish_are_refused_before_diagnose(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    sw = {"a": "r_2", "b": "r_3"}
    m = Scripted([resp(use("swap_rooms", sw)), finish("stuck", "x"), _diag(), resp(use("swap_rooms", sw)),
                  finish("needs_topology", "x"), finish("needs_topology", "x"), finish("needs_topology", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    kinds = [r["kind"] for r in tr["refusals"]]
    assert kinds[:2] == ["diagnose", "diagnose"]
    first = _results(m.calls[1])[0]
    assert first["is_error"] and "diagnose" in str(first["content"])
    res = [t["results"][0] for t in tr["turns"]]
    assert [r["accepted"] for r in res[:4]] == [False, False, True, True]   # swap, finish, diagnose, swap
    assert tr["diagnosis"]["plan"] == ["try a swap"] and len(tr["diagnoses"]) == 1


def test_diagnose_needs_essential_and_plan(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([resp(use("diagnose", {"essential": [], "improvements": [], "plan": []})), finish("stuck", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert "diagnosis" not in tr and tr["turns"][0]["results"][0]["accepted"] is False


def test_first_message_opens_with_the_audit(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([_diag(), finish("stuck", "x")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    first = m.calls[0]["messages"][0]["content"][0]["text"]
    assert first.startswith("PROGRAMME AUDIT") and first.index("PROGRAMME AUDIT") < first.index("Fix placement")
    assert tr["audit"]["start"]["rooms"] and tr["initial"]["digest"].startswith("PROGRAMME AUDIT")
    assert "final" in tr["audit"]


def test_diagnose_is_free_without_an_agent_pass(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, _ = after_fix
    m = Scripted([resp(use("diagnose", {"essential": ["a"], "improvements": [], "plan": ["b"]})), finish("stuck", "x")])
    tr = A.run(inp, m, with_image=False, use_rule=False)
    assert tr["diagnosis"]["essential"] == ["a"] and "refusals" not in tr
