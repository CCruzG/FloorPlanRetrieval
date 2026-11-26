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
        S.cands = [([{"i": 0}] + [{"i": k} for k in range(1, n + 1)], s) for n, s in cands]
        monkeypatch.setattr(A, "_summary", lambda x: x)
        monkeypatch.setattr(A.G, "run_steps", lambda base, steps: {"sensors": "rebuilt"})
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


# -- integration on 001b: the plan after the rule has 13/14 (daylight fails) -------------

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
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps, "before_sensors": _s(11, ["x"])})
    assert tr["steps"] == steps and tr["n_rule_steps"] == len(steps)
    assert tr["agent_pass"]["kept"] == "after_fix"
    assert tr["agent_pass"]["sensors_after_fix"]["passed"] == 13
    assert tr["rule"]["sensors_before"]["passed"] == 11  # the before-fix sensors, as given
    first = m.calls[0]["messages"][0]["content"][0]["text"]
    assert "Plan before the fix: 11/14" in first and "after the fix: 13/14" in first


def test_worse_agent_state_is_not_kept(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([resp(use("swap_rooms", {"a": "r_1", "b": "r_2"})), finish("stuck", "gave up")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert tr["model_steps_attempted"] and tr["reverted"] is True
    assert tr["steps"] == steps and tr["agent_pass"]["kept"] == "after_fix"
    assert tr["final_sensors"]["passed"] >= tr["agent_pass"]["sensors_after_fix"]["passed"]
    assert tr["final_sensors"] == tr["agent_pass"]["sensors_after_fix"]


def test_solved_claim_does_not_keep_a_worse_state(after_fix, monkeypatch):
    _no_search(monkeypatch)
    inp, steps = after_fix
    m = Scripted([resp(use("swap_rooms", {"a": "r_1", "b": "r_2"})), finish("solved", "done")])
    tr = A.run(inp, m, with_image=False, agent_pass={"start_steps": steps})
    assert tr["final_sensors"]["passed"] == 13 and tr["agent_pass"]["kept"] == "after_fix"
    assert A.replay(inp, tr) == tr["final_sensors"]


def test_agent_pass_writes_a_transcript(after_fix, monkeypatch, tmp_path):
    _no_search(monkeypatch)
    inp, steps = after_fix
    tr = A.run(inp, Scripted([finish("stuck", "x")]), with_image=False, out_dir=tmp_path, case="app",
               agent_pass={"start_steps": steps})
    assert Path(tr["transcript_path"]).is_file()
