"""Best partial search result on needs_model (2026-11-24)."""
from packages.floorplan_core.placement_agent import best_partial


def _s(*failing):
    return {"passed": 9 - len(failing), "total": 9, "failing": [{"sensor": f, "failing_rooms": []} for f in failing]}


def _res(start, *cands):
    return {"start": {"sensors": start}, "candidates": [{"steps": [i], "sensors": c} for i, c in enumerate(cands)]}


def test_best_partial():
    s0 = _s("a", "b")
    assert best_partial(None) is None and best_partial(_res(s0)) is None
    assert best_partial(_res(s0, _s("a", "b"))) is None                # no gain
    assert best_partial(_res(s0, _s("c"))) is None                     # more pass, but breaks c
    assert best_partial(_res(s0, _s("c"), _s("b")))["steps"] == [1]    # first that breaks none
