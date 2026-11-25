"""assign_cell (2026-11-24) on the synthetic Spec of test_graph_tools."""
import copy

import pytest
from shapely.geometry import Polygon

from packages.floorplan_core.graph_tools import GraphToolRejected, apply, observe
from packages.floorplan_core.realise_relative import cell_table, realise
from packages.floorplan_core.tests.test_graph_tools import _spec


def _free(s):
    return [(k, c) for k, c in cell_table(s).items() if not c["has_node"] and c["touches"]]


def _areas(s):
    return {str(r["id"]): Polygon(r["polygon"]).area for r in realise(s)["rooms"]}


def _accepted(s):
    for k, c in _free(s):
        for to in c["touches"]:
            try:
                return k, c, to, apply("assign_cell", s, {"cell": k, "to": to})
            except GraphToolRejected:
                pass
    raise AssertionError("no assignable cell")


def test_moves_the_cell_area_and_leaves_input():
    s = _spec()
    before = copy.deepcopy(s)
    k, c, to, r = _accepted(s)
    assert s == before and r.changes[0] == {"kind": "cell", "cell": k, "from": c["owner"], "to": to}
    a0, a1 = _areas(s), _areas(r.spec)
    w, h = c["size"]
    assert a1[to] - a0[to] == pytest.approx(w * h) and a0[c["owner"]] - a1[c["owner"]] == pytest.approx(w * h)
    assert cell_table(r.spec)[k]["owner"] == to
    assert set(observe(r.spec, realise(r.spec), {"checks": [], "summary": {}})["cells"]) == set(cell_table(s))


def test_rejections():
    s = _spec()
    k, c, to, r = _accepted(s)
    held = next(i for i, x in cell_table(s).items() if x["has_node"] and x["touches"])
    for spec, p in ((s, {"cell": "zz", "to": to}), (s, {"cell": k, "to": "nope"}),
                    (s, {"cell": k, "to": c["owner"]}), (r.spec, {"cell": k, "to": to}),
                    (s, {"cell": held, "to": cell_table(s)[held]["touches"][0]})):
        with pytest.raises(GraphToolRejected):
            apply("assign_cell", spec, p)


def test_cell_follows_its_lines():
    s = _spec()
    r = _accepted(s)[3]
    for w in (w for e in r.spec["adjacencies"] for w in e.get("walls") or [] if w.get("t") is not None):
        w["t"] += 0.02
    assert "cell_overrides_missed" not in realise(r.spec)["report"]


def test_no_override_is_identical():
    s = _spec()
    assert realise(s) == realise({**s, "cell_overrides": []})
