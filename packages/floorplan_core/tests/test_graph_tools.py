"""Graph tools (2026-11-18): accept and reject per tool, the set_adjacency axis and line rules,
the observation, the runner on a synthetic Spec. Rectangles in a 10 x 6 boundary."""
import copy

import pytest

from packages.floorplan_core import graph_tools as G
from packages.floorplan_core.graph_tools import GraphToolRejected, apply, observe, schemas
from packages.floorplan_core.generate import generate
from packages.floorplan_core.room_norms import MINIMUM_SIZES
from packages.floorplan_core.spec import build_options, spec_problems
from packages.floorplan_core.spec_walls import attach_walls

BOUNDARY = [[0, 0], [10, 0], [10, 6], [0, 6]]


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


SOURCE = {"a": _rect(0, 0, 3, 4), "b": _rect(3, 0, 7, 4), "c": _rect(7, 0, 10, 4),
          "d": _rect(3, 4, 7, 6)}
POS = {"a": [1.5, 2], "b": [5, 2], "c": [8.5, 2], "d": [5, 5]}


def _spec(entry="a"):
    s = {
        "boundary": copy.deepcopy(BOUNDARY), "edge_types": None, "mm_per_unit": 1000.0,
        "nodes": [{"id": k, "room_id": k, "kind": "whole", "label": "bedroom", "pos": list(v)}
                  for k, v in POS.items()],
        "adjacencies": [{"u": "a", "v": "b", "connection": 1}, {"u": "b", "v": "c", "connection": 0},
                        {"u": "b", "v": "d", "connection": 2}],
        "demands": {}, "boundary_demands": {}, "entrance": None, "entry_room": entry,
        "precedence": [],
    }
    return attach_walls(s, SOURCE, BOUNDARY)


def _wall(spec, wid):
    return next(w for e in spec["adjacencies"] for w in e.get("walls") or [] if w["id"] == wid)


def _pair(spec, u, v):
    return [e for e in spec["adjacencies"] if {e["u"], e["v"]} == {u, v}]


def test_base_spec_valid():
    assert spec_problems(_spec()) == []


# move_node

def test_move_node_accept_and_input_untouched():
    s = _spec()
    before = copy.deepcopy(s)
    r = apply("move_node", s, {"id": "b", "pos": [5.5, 2.5]})
    assert s == before
    assert next(n for n in r.spec["nodes"] if n["id"] == "b")["pos"] == [5.5, 2.5]
    assert spec_problems(r.spec) == []
    assert r.changes[0] == {"kind": "node_pos", "id": "b", "from": [5, 2], "to": [5.5, 2.5]}
    # walls follow through t: the wall a-b moves
    assert any(c["kind"] == "wall_coord" for c in r.changes)


@pytest.mark.parametrize("params,why", [
    ({"id": "b", "pos": [5, 2]}, "no-op"),
    ({"id": "b", "pos": [11, 2]}, "outside"),
    ({"id": "zz", "pos": [5, 2.5]}, "unknown"),
    ({"id": "b", "pos": [5]}, "pos"),
    ({"id": "b", "pos": [float("nan"), 1]}, "finite"),
])
def test_move_node_reject(params, why):
    with pytest.raises(GraphToolRejected) as ei:
        apply("move_node", _spec(), params)
    assert why in ei.value.reason


# set_t

def test_set_t_accept():
    s = _spec()
    wid = _pair(s, "a", "b")[0]["walls"][0]["id"]
    r = apply("set_t", s, {"wall": wid, "t": 0.8})
    assert _wall(r.spec, wid)["t"] == 0.8
    assert _wall(s, wid)["t"] != 0.8
    r2 = apply("set_t", s, {"wall": wid, "t": 0.02})
    assert _wall(r2.spec, wid)["t"] == 0.02
    assert spec_problems(r2.spec) == []


@pytest.mark.parametrize("t,why", [(1.0, "outside"), (0.0, "outside"), (-0.156, "outside"), (1.2, "outside"), (None, "finite")])
def test_set_t_reject_range(t, why):
    s = _spec()
    wid = _pair(s, "a", "b")[0]["walls"][0]["id"]
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_t", s, {"wall": wid, "t": t})
    assert why in ei.value.reason


def test_set_t_reject_unknown_noop_degenerate():
    s = _spec()
    wid = _pair(s, "a", "b")[0]["walls"][0]["id"]
    with pytest.raises(GraphToolRejected):
        apply("set_t", s, {"wall": "p99w9", "t": 0.5})
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_t", s, {"wall": wid, "t": _wall(s, wid)["t"]})
    assert "no-op" in ei.value.reason
    s2 = copy.deepcopy(s)
    _wall(s2, wid)["t"] = None
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_t", s2, {"wall": wid, "t": 0.5})
    assert "degenerate" in ei.value.reason


# set_line (2026-11-20)

_SRC6 = {"a": _rect(0, 0, 3, 3), "b": _rect(3, 0, 7, 3), "c": _rect(7, 0, 10, 3),
         "d": _rect(0, 3, 3, 6), "e": _rect(3, 3, 7, 6), "f": _rect(7, 3, 10, 6)}
_POS6 = {"a": [1.5, 1.5], "b": [5, 1.5], "c": [8.5, 1.5], "d": [1.5, 4.5], "e": [5, 4.5],
         "f": [8.5, 4.5]}


def _spec6():
    """Two rows of three. Line x1 holds two walls (a|b and d|e); x2 holds b|c and e|f."""
    s = {"boundary": copy.deepcopy(BOUNDARY), "edge_types": None, "mm_per_unit": 1000.0,
         "nodes": [{"id": k, "room_id": k, "kind": "whole", "label": "bedroom", "pos": list(v)}
                   for k, v in _POS6.items()],
         "adjacencies": [{"u": u, "v": v, "connection": 0} for u, v in
                         [("a", "b"), ("b", "c"), ("d", "e"), ("e", "f"), ("a", "d"), ("b", "e"),
                          ("c", "f")]],
         "demands": {}, "boundary_demands": {}, "entrance": None, "entry_room": "a",
         "precedence": []}
    return attach_walls(s, _SRC6, BOUNDARY)


def test_set_line_moves_every_wall_of_the_line():
    s = _spec6()
    r = apply("set_line", s, {"line": "x1", "coord_m": 3.5})
    for wid, (pu, pv) in {"p0w0": (1.5, 5.0), "p2w0": (1.5, 5.0)}.items():
        w = _wall(r.spec, wid)
        assert w["t"] == pytest.approx((3.5 - pu) / (pv - pu))
        assert G.wall_coordinate(r.spec, next(e for e in r.spec["adjacencies"]
                                              if any(x["id"] == wid for x in e["walls"])), w) == pytest.approx(3.5)
    assert _wall(r.spec, "p1w0")["t"] == _wall(s, "p1w0")["t"]       # other lines stay
    assert _wall(s, "p0w0")["t"] != _wall(r.spec, "p0w0")["t"]       # input untouched
    assert {c["wall"] for c in r.changes if c["kind"] == "wall_t"} == {"p0w0", "p2w0"}
    assert spec_problems(r.spec) == []


def test_set_line_uses_metres_with_m_per_unit():
    s = _spec6()
    s["mm_per_unit"] = 500.0                     # 0.5 m per unit
    r = apply("set_line", s, {"line": "x1", "coord_m": 1.75})   # 3.5 units
    assert _wall(r.spec, "p0w0")["t"] == pytest.approx((3.5 - 1.5) / 3.5)


def test_set_line_rejects():
    s = _spec6()
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_line", s, {"line": "x9", "coord_m": 3.5})
    assert "unknown line" in ei.value.reason
    f = copy.deepcopy(s)
    _wall(f, "p2w0")["fixed"] = True
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_line", f, {"line": "x1", "coord_m": 3.5})
    assert "fixed" in ei.value.reason
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_line", s, {"line": "x1", "coord_m": 6.0})      # t = 1.29 on a|b
    assert "outside" in ei.value.reason
    with pytest.raises(GraphToolRejected) as ei:
        apply("set_line", s, {"line": "x1", "coord_m": 3.0})
    assert "no-op" in ei.value.reason


def test_observe_lists_line_ranges():
    s = _spec6()
    plan = generate(s, build_options(realiser="relative"))
    o = observe(s, plan, {"summary": {"passed": 1, "total": 1, "gates_pass": True}, "checks": []})
    x1 = o["lines"]["x1"]
    assert x1["coord_m"] == pytest.approx(3.0) and x1["walls"] == ["p0w0", "p2w0"]
    assert x1["range_m"] == pytest.approx([1.5 + 0.02 * 3.5, 1.5 + 0.98 * 3.5])
    # the range is exactly what set_line accepts
    apply("set_line", s, {"line": "x1", "coord_m": x1["range_m"][1] - 1e-6})
    with pytest.raises(GraphToolRejected):
        apply("set_line", s, {"line": "x1", "coord_m": x1["range_m"][1] + 1e-3})


# swap_rooms

def _labelled():
    s = _spec()
    for n in s["nodes"]:
        if n["id"] == "a":
            n["label"] = "kitchen"
    s["demands"] = {"a": {"min_edge": 2400.0, "min_area": 6.0, "aspect_max": 3.0, "area_frac": 0.2},
                    "c": {"min_edge": 3000.0, "min_area": 9.0, "aspect_max": 3.0, "area_frac": 0.3},
                    "b": {"min_edge": 0.0, "min_area": 0.0, "aspect_max": 3.0, "area_frac": 0.25},
                    "d": {"min_edge": 0.0, "min_area": 0.0, "aspect_max": 3.0, "area_frac": 0.25}}
    return s


def _rooms_spec(d_kind="nook"):
    """a: kitchen (whole, room a); b: primary living of room L with d (nook or circ) in L;
    c: bedroom (whole, room c). a-b open, b-c wall, b-d open (internal)."""
    s = _spec(entry="b")
    lab = {"a": "kitchen", "b": "living", "c": "bedroom", "d": "living" if d_kind == "nook" else "hallway"}
    kind = {"a": "whole", "b": "primary", "c": "whole", "d": d_kind}
    room = {"a": "a", "b": "L", "c": "c", "d": "L"}
    for n in s["nodes"]:
        n["label"], n["kind"], n["room_id"] = lab[n["id"]], kind[n["id"]], room[n["id"]]
    for e in s["adjacencies"]:
        if {e["u"], e["v"]} == {"a", "b"}:
            e["connection"] = 2
            e["separation"] = "open"
    ms = MINIMUM_SIZES
    s["demands"] = {
        "a": {**G_ld("kitchen"), "area_frac": 0.2},
        "b": {**G_ld("living"), "min_area": ms["living"]["area"] * 0.7, "area_frac": 0.3},
        "c": {**G_ld("bedroom"), "area_frac": 0.25},
        "d": {"min_edge": 0.0, "min_area": 0.0, "aspect_max": 2.5, "area_frac": 0.25}}
    if d_kind == "circ":
        s["demands"]["d"] = {**G_ld("hallway"), "min_area": 0.0, "area_frac": 0.25}
    return s


def G_ld(label):
    from packages.floorplan_core.spec import label_demands
    return label_demands(label)


def _lab(spec):
    return {n["id"]: n["label"] for n in spec["nodes"]}


def test_swap_rooms_member_labels_nook_follows():
    from packages.floorplan_core.room_norms import MINIMUM_SIZES as ms
    s = _rooms_spec("nook")
    r = apply("swap_rooms", s, {"a": "d", "b": "c"})          # d is a nook: resolves to room L
    assert _lab(r.spec) == {"a": "kitchen", "b": "bedroom", "c": "living", "d": "bedroom"}
    assert [n["pos"] for n in r.spec["nodes"]] == [n["pos"] for n in s["nodes"]]
    assert [(n["kind"], n["room_id"]) for n in r.spec["nodes"]] == \
        [(n["kind"], n["room_id"]) for n in s["nodes"]]
    d = r.spec["demands"]
    assert d["b"]["min_area"] == pytest.approx(ms["bedroom"]["area"] * 0.7)    # share kept
    assert d["b"]["min_edge"] == ms["bedroom"]["min_edge"]
    assert d["c"]["min_edge"] == ms["living"]["min_edge"] and d["c"]["min_area"] == ms["living"]["area"]
    assert d["d"]["min_edge"] == 0.0 and d["d"]["min_area"] == 0.0              # nook: none
    assert [d[k]["area_frac"] for k in "abcd"] == [0.2, 0.3, 0.25, 0.25]       # stays with the node


def test_swap_rooms_circ_and_stor_keep_labels():
    s = _rooms_spec("circ")
    r = apply("swap_rooms", s, {"a": "b", "b": "c"})
    assert _lab(r.spec) == {"a": "kitchen", "b": "bedroom", "c": "living", "d": "hallway"}
    assert r.spec["demands"]["d"] == s["demands"]["d"]
    s2 = _rooms_spec("circ")
    s2["nodes"][3]["kind"], s2["nodes"][3]["label"] = "stor", "storage"
    assert _lab(apply("swap_rooms", s2, {"a": "b", "b": "c"}).spec)["d"] == "storage"


def test_swap_rooms_private_label_turns_open_edges_to_doors():
    s = _rooms_spec("nook")
    r = apply("swap_rooms", s, {"a": "b", "b": "c"})           # bedroom lands on room L
    conn = lambda sp, u, v: _pair(sp, u, v)[0]["connection"]
    assert conn(s, "a", "b") == 2 and conn(r.spec, "a", "b") == 1
    assert "separation" not in _pair(r.spec, "a", "b")[0]
    assert conn(r.spec, "b", "d") == 2                          # internal edge stays open
    assert conn(r.spec, "b", "c") == 0
    assert [c for c in r.changes if c["kind"] == "connection"] == [
        {"kind": "connection", "u": "a", "v": "b", "from": "open", "to": "door"}]
    # no private label: edges untouched
    s3 = _rooms_spec("nook")
    for n in s3["nodes"]:
        if n["id"] == "c":
            n["label"] = "dining"
    r3 = apply("swap_rooms", s3, {"a": "b", "b": "c"})
    assert r3.spec["adjacencies"] == s3["adjacencies"]


def test_swap_rooms_reject():
    s = _rooms_spec("nook")
    with pytest.raises(GraphToolRejected):
        apply("swap_rooms", s, {"a": "b", "b": "d"})           # same room
    with pytest.raises(GraphToolRejected):
        apply("swap_rooms", s, {"a": "a", "b": "nope"})
    with pytest.raises(GraphToolRejected):
        apply("swap_rooms", s, {"a": "a", "b": "a"})
    s["nodes"][2]["label"] = "kitchen"
    with pytest.raises(GraphToolRejected) as ei:
        apply("swap_rooms", s, {"a": "a", "b": "c"})           # same label
    assert "no-op" in ei.value.reason


def test_swap_rooms_entry_warning():
    s = _rooms_spec("nook")                                     # entry b, in room L (living)
    r = apply("swap_rooms", s, {"a": "b", "b": "c"})
    assert "entry_private:L" in r.warnings
    r2 = apply("swap_rooms", s, {"a": "b", "b": "a"})           # kitchen: not private
    assert not [w for w in r2.warnings if w.startswith("entry_private")]


# set_adjacency

def test_set_adjacency_axis_auto_rule():
    # a (1.5,2) and d (5,5): |dx| 3.5 > |dy| 3 -> wall axis x
    r = apply("set_adjacency", _spec(), {"u": "a", "v": "d", "present": True})
    e = _pair(r.spec, "a", "d")[0]
    assert e["connection"] == 0 and len(e["walls"]) == 1
    w = e["walls"][0]
    assert w["axis"] == "x" and w["t"] == 0.5 and w["fixed"] is False
    assert w["coord"] == pytest.approx((1.5 + 5) / 2)
    assert w["id"].endswith("w0") and w["id"] not in {x["id"] for x in _spec()["adjacencies"][0]["walls"]}
    assert spec_problems(r.spec) == []
    # c (8.5,2) and d (5,5): |dx| 3.5 > |dy| 3 -> x; push d so dy wins
    s = _spec()
    next(n for n in s["nodes"] if n["id"] == "d")["pos"] = [8, 5.9]
    r = apply("set_adjacency", s, {"u": "c", "v": "d", "present": True})
    assert _pair(r.spec, "c", "d")[0]["walls"][0]["axis"] == "y"


def test_set_adjacency_axis_given_and_tie():
    r = apply("set_adjacency", _spec(), {"u": "a", "v": "d", "present": True, "axis": "y"})
    assert _pair(r.spec, "a", "d")[0]["walls"][0]["axis"] == "y"
    with pytest.raises(GraphToolRejected):
        apply("set_adjacency", _spec(), {"u": "a", "v": "d", "present": True, "axis": "z"})
    # |dx| == |dy| -> not x > y -> axis y
    s = _spec()
    next(n for n in s["nodes"] if n["id"] == "d")["pos"] = [4.5, 5]     # dx 3.0, dy 3.0
    r = apply("set_adjacency", s, {"u": "a", "v": "d", "present": True})
    assert _pair(r.spec, "a", "d")[0]["walls"][0]["axis"] == "y"


def test_set_adjacency_line_joins_within_cluster_radius():
    s = _spec()
    ab = _pair(s, "a", "b")[0]["walls"][0]
    # a-b wall: x line at 3.0 (source). Put a new pair so its x-wall coordinate is near 3.0:
    # a (1.5, 2) and d (4.5, 5): mid x = 3.0 -> within 2% of extent 10 (0.2)
    next(n for n in s["nodes"] if n["id"] == "d")["pos"] = [4.5, 5.0]
    r = apply("set_adjacency", s, {"u": "a", "v": "d", "present": True, "axis": "x"})
    w = _pair(r.spec, "a", "d")[0]["walls"][0]
    assert w["line"] == ab["line"]
    assert r.changes[0]["line_new"] is False
    # a new line when farther than the radius: a (1.5,2) and d (5,5) mid x = 3.25, line at 3.0
    r2 = apply("set_adjacency", _spec(), {"u": "a", "v": "d", "present": True, "axis": "x"})
    w2 = _pair(r2.spec, "a", "d")[0]["walls"][0]
    assert w2["line"] not in {x["line"] for e in _spec()["adjacencies"] for x in e["walls"]}
    assert r2.changes[0]["line_new"] is True
    assert w2["line"].startswith("x")


def test_set_adjacency_remove_and_rejects():
    s = _spec()
    r = apply("set_adjacency", s, {"u": "b", "v": "c", "present": False})
    assert _pair(r.spec, "b", "c") == []
    assert r.changes[0]["kind"] == "adjacency_removed" and r.changes[0]["walls"]
    with pytest.raises(GraphToolRejected):           # absent
        apply("set_adjacency", s, {"u": "a", "v": "c", "present": False})
    with pytest.raises(GraphToolRejected):           # exists: adding to it is rejected
        apply("set_adjacency", s, {"u": "a", "v": "b", "present": True})
    with pytest.raises(GraphToolRejected):           # entry room a has one adjacency: a-b
        apply("set_adjacency", s, {"u": "a", "v": "b", "present": False})
    # without an entry room the same removal is allowed
    r = apply("set_adjacency", _spec(entry=None), {"u": "a", "v": "b", "present": False})
    assert _pair(r.spec, "a", "b") == []
    with pytest.raises(GraphToolRejected):
        apply("set_adjacency", s, {"u": "a", "v": "a", "present": True})
    with pytest.raises(GraphToolRejected):
        apply("set_adjacency", s, {"u": "a", "v": "d", "present": "yes"})


def test_set_adjacency_keeps_existing_connection_types():
    s = _spec()
    r = apply("set_adjacency", s, {"u": "a", "v": "d", "present": True})
    assert [e["connection"] for e in r.spec["adjacencies"][:3]] == [1, 0, 2]


def test_degenerate_warning_on_move():
    s = _spec()
    # bring c next to b on x: gap under 5% of 10 = 0.5
    r = apply("move_node", s, {"id": "c", "pos": [5.2, 2]})
    wid = _pair(s, "b", "c")[0]["walls"][0]["id"]
    assert f"degenerate:{wid}" in r.warnings
    # already degenerate before: no repeat warning
    r2 = apply("move_node", r.spec, {"id": "c", "pos": [5.3, 2]})
    assert f"degenerate:{wid}" not in r2.warnings


def test_axis_never_changes():
    s = _labelled()
    axes = {w["id"]: w["axis"] for e in s["adjacencies"] for w in e["walls"]}
    r = apply("move_node", s, {"id": "d", "pos": [5, 1]})
    r = apply("swap_rooms", r.spec, {"a": "a", "b": "d"})
    assert {w["id"]: w["axis"] for e in r.spec["adjacencies"] for w in e["walls"]} == axes


def test_unknown_tool_and_bad_params():
    with pytest.raises(GraphToolRejected):
        apply("nope", _spec(), {})
    with pytest.raises(GraphToolRejected):
        apply("move_node", _spec(), [1, 2])


def test_schemas():
    sc = schemas()
    assert {t["name"] for t in sc} == {"move_node", "set_t", "set_line", "swap_rooms", "set_adjacency",
                                      "set_connection", "assign_cell", "move_node_to_cell", "split_cell", "slide_entrance",
                                      "absorb_hall"}
    for t in sc:
        assert t["description"] and t["params"]["properties"] and t["params"]["required"]


def test_every_result_passes_spec_problems_after_realise():
    s = _spec()
    r = apply("move_node", s, {"id": "b", "pos": [4.5, 2.5]})
    plan = generate(r.spec, build_options(realiser="relative"))
    assert plan["rooms"]


def test_observe_synthetic():
    s = _spec()
    plan = generate(s, build_options(realiser="relative"))
    sensors = {"summary": {"passed": 1, "total": 2, "gates_pass": False},
               "checks": [{"sensor": "min_room_size", "kind": "hard", "ok": False,
                           "failing_rooms": ["a"], "margin": -10.0, "detail": "undersized: a (bedroom): x"}]}
    o = observe(s, plan, sensors)
    assert o["units"]["m_per_unit"] == 1.0
    a = o["rooms"]["a"]
    assert a["area_m2"] == pytest.approx(18.0)      # a takes the cells above it (nearest node)
    assert a["min_side_m"] == pytest.approx(3.0)
    assert a["norm_area_m2"] == 9.0 and a["size_ratio"] == pytest.approx(2.0)
    assert a["failing"][0]["sensor"] == "min_room_size"
    assert o["rooms"]["b"]["failing"] == []
    w = next(x for x in o["walls"] if x["id"] == "p0w0")
    assert w["pair"] == ["a", "b"] and w["axis"] == "x" and w["coord_m"] == pytest.approx(3.0)
    assert o["realiser"]["adjacency_not_realised"] == []
    # an adjacency whose rooms do not touch
    s2 = apply("set_adjacency", s, {"u": "a", "v": "c", "present": True, "axis": "x"}).spec
    o2 = observe(s2, plan, sensors)
    assert [x["u"] for x in o2["realiser"]["adjacency_not_realised"]] == ["a"]


# set_connection (2026-11-19)

def _common_spec():
    s = _spec()
    for n in s["nodes"]:
        n["label"] = {"a": "kitchen", "b": "living", "c": "bedroom", "d": "dining"}[n["id"]]
    return s


def test_set_connection_accepts_and_leaves_input():
    s = _common_spec()
    before = copy.deepcopy(s)
    r = apply("set_connection", s, {"u": "a", "v": "b", "type": "open"})   # kitchen-living, door -> open
    assert _pair(r.spec, "a", "b")[0]["connection"] == 2
    assert r.changes[0] == {"kind": "connection", "u": "a", "v": "b", "from": "door", "to": "open"}
    assert s == before
    r2 = apply("set_connection", s, {"u": "d", "v": "b", "type": "wall"})  # reversed order, open -> wall
    assert _pair(r2.spec, "b", "d")[0]["connection"] == 0
    assert _pair(r2.spec, "b", "d")[0]["walls"] == _pair(s, "b", "d")[0]["walls"]


def test_set_connection_rejects():
    s = _common_spec()
    for params, why in [({"u": "a", "v": "c", "type": "door"}, "no adjacency"),
                        ({"u": "a", "v": "b", "type": "door"}, "no-op"),
                        ({"u": "b", "v": "c", "type": "open"}, "private"),
                        ({"u": "a", "v": "b", "type": "glass"}, "type"),
                        ({"u": "a", "v": "a", "type": "door"}, "same node"),
                        ({"u": "a", "v": "zz", "type": "door"}, "unknown node")]:
        with pytest.raises(GraphToolRejected, match=why):
            apply("set_connection", s, params)


def _plan(rooms):
    return {"rooms": [{"id": i, "polygon": _rect(*g)} for i, g in rooms.items()]}


def test_connection_wall_problem_lengths():
    s = _common_spec()                               # mm_per_unit 1000: units are metres
    wide = _plan({"a": (0, 0, 4, 3), "b": (0, 3, 4, 7)})            # shared 4 m
    assert G.connection_wall_problem(s, wide, {"u": "a", "v": "b", "type": "open"}) is None
    s11 = _plan({"a": (0, 0, 4, 3), "b": (2.9, 3, 4, 7)})           # shared 1.1 m
    assert "1.10 m" in G.connection_wall_problem(s, s11, {"u": "a", "v": "b", "type": "open"})
    assert G.connection_wall_problem(s, s11, {"u": "a", "v": "b", "type": "door"}) is None   # door needs 1.0 m (DOOR_MIN_WALL_MM, 2026-11-25)
    s08 = _plan({"a": (0, 0, 4, 3), "b": (3.2, 3, 4, 7)})           # shared 0.8 m
    assert G.connection_wall_problem(s, s08, {"u": "a", "v": "b", "type": "door"})
    assert G.connection_wall_problem(s, s08, {"u": "a", "v": "b", "type": "wall"}) is None
    far = _plan({"a": (0, 0, 4, 3), "b": (5, 5, 8, 7)})
    assert "not touching" in G.connection_wall_problem(s, far, {"u": "a", "v": "b", "type": "door"})
    # other open pair (kitchen-bedroom would be private; use living-dining labels swapped to storage)
    s2 = _common_spec()
    s2["nodes"][0]["label"] = "storage"
    assert G.connection_wall_problem(s2, s11, {"u": "a", "v": "b", "type": "open"}) is None   # 0.9 m rule


def test_connection_wall_problem_same_source_room_exempt():
    s = _common_spec()
    s["nodes"][0]["id"], s["nodes"][1]["id"] = "r_1/primary", "r_1/circ0a"
    plan = _plan({"r_1/primary": (0, 0, 4, 3), "r_1/circ0a": (3.9, 3, 4, 7)})   # 0.1 m
    assert G.connection_wall_problem(s, plan, {"u": "r_1/primary", "v": "r_1/circ0a", "type": "open"}) is None
