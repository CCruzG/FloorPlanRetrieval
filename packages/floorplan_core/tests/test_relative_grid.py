"""Relative grid (test view, 2026-11-17): ratios, degenerate pairs, line membership,
both placement modes, order warnings. Plans are small rectangles in a 10 x 6 boundary."""
import pytest

from packages.floorplan_core.relative_grid import build_relative_grid, place_lines


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


BOUNDARY = [[0, 0], [10, 0], [10, 6], [0, 6]]


def _plan():
    """Three rooms in a row split at x=3 and x=7, plus a room above the middle one.
    a | b | c   (y 0..4)       d sits on b (y 4..6, x 3..7)."""
    rooms = {"a": _rect(0, 0, 3, 4), "b": _rect(3, 0, 7, 4), "c": _rect(7, 0, 10, 4),
             "d": _rect(3, 4, 7, 6)}
    pos = {"a": [1.5, 2], "b": [5, 2], "c": [8.5, 2], "d": [5, 5]}
    nodes = [{"id": k, "pos": v, "label": k} for k, v in pos.items()]
    edges = [{"u": "a", "v": "b", "connection": 1}, {"u": "b", "v": "c", "connection": 0},
             {"u": "b", "v": "d", "connection": 2}]
    return nodes, rooms, edges


def _rg():
    nodes, rooms, edges = _plan()
    return build_relative_grid(nodes, rooms, edges, BOUNDARY)


def _pair(rg, u, v):
    """The pair's first wall merged with its pair fields (id = wall id)."""
    p = next(p for p in rg["pairs"] if (p["u"], p["v"]) == (u, v))
    return {**p, **p["walls"][0]}


def test_pairs_ratio_and_axis():
    rg = _rg()
    ab, bc, bd = _pair(rg, "a", "b"), _pair(rg, "b", "c"), _pair(rg, "b", "d")
    assert ab["axis"] == "x" and ab["coord"] == pytest.approx(3.0)
    assert ab["id"] == "p0w0"
    assert ab["t"] == pytest.approx((3 - 1.5) / (5 - 1.5))
    assert bc["axis"] == "x" and bc["t"] == pytest.approx((7 - 5) / (8.5 - 5))
    assert bd["axis"] == "y" and bd["coord"] == pytest.approx(4.0)
    assert bd["t"] == pytest.approx((4 - 2) / (5 - 2))
    assert (bd["a0"], bd["a1"]) == pytest.approx((3.0, 7.0))


def test_degenerate_pair_has_no_estimate():
    nodes, rooms, edges = _plan()
    nodes[1]["pos"] = [1.8, 2]          # |x_b - x_a| = 0.3 < 5% of 10
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    ab = _pair(rg, "a", "b")
    assert ab["degenerate"] and ab["t"] is None


def test_lines_membership_and_fixed():
    rg = _rg()
    xs = {round(l["coordinate"], 6): l for l in rg["lines"] if l["axis"] == "x"}
    assert set(xs) == {0.0, 3.0, 7.0, 10.0}
    assert xs[0.0]["fixed"] and xs[10.0]["fixed"]
    assert not xs[3.0]["fixed"] and not xs[7.0]["fixed"]
    ab, bc = _pair(rg, "a", "b"), _pair(rg, "b", "c")
    assert xs[3.0]["walls"] == [ab["id"]] and xs[7.0]["walls"] == [bc["id"]]
    ys = {round(l["coordinate"], 6): l for l in rg["lines"] if l["axis"] == "y"}
    assert ys[4.0]["walls"] == [_pair(rg, "b", "d")["id"]] and not ys[4.0]["fixed"]


def test_line_with_only_degenerate_pairs_is_fixed():
    nodes, rooms, edges = _plan()
    nodes[1]["pos"] = [1.8, 2]
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    x3 = next(l for l in rg["lines"] if l["axis"] == "x" and abs(l["coordinate"] - 3) < 1e-9)
    assert x3["fixed"]


@pytest.mark.parametrize("mode", ["line", "pair"])
def test_unchanged_nodes_reproduce_source_exactly(mode):
    rg = _rg()
    out = place_lines(rg, {n["id"]: n["pos"] for n in rg["nodes"]}, mode)
    for src, new in zip(rg["lines"], out["lines"]):
        assert new["coordinate"] == src["coordinate"]
    walls = [w for p in rg["pairs"] for w in p["walls"]]
    for w, s in zip(walls, out["segments"]):
        assert s["wall"] == w["id"]
        assert s["coordinate"] == (w["coord"] if mode == "pair" else
                                   next(l for l in rg["lines"] if l["id"] == w["line"])["coordinate"])
    assert out["warnings"] == []
    # also with no positions given
    assert place_lines(rg, {}, mode)["lines"] == out["lines"]


def test_line_mode_follows_nodes():
    rg = _rg()
    ab = _pair(rg, "a", "b")
    out = place_lines(rg, {"a": [2.5, 2], "b": [5, 2]}, "line")
    x3 = next(l for l in out["lines"] if l["walls"] == [ab["id"]])
    assert x3["coordinate"] == pytest.approx(2.5 + ab["t"] * (5 - 2.5))
    assert not x3["violation"]


def test_line_mode_mean_of_pairs():
    """Two pairs on one line: the line moves by the mean of their displacements."""
    rooms = {"a": _rect(0, 0, 4, 3), "b": _rect(4, 0, 10, 3), "c": _rect(0, 3, 4, 6),
             "d": _rect(4, 3, 10, 6)}
    pos = {"a": [2, 1.5], "b": [7, 1.5], "c": [2, 4.5], "d": [7, 4.5]}
    nodes = [{"id": k, "pos": v} for k, v in pos.items()]
    edges = [{"u": "a", "v": "b"}, {"u": "c", "v": "d"}]
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    line = next(l for l in rg["lines"] if l["axis"] == "x" and len(l["walls"]) == 2)
    t = rg["pairs"][0]["walls"][0]["t"]
    moved = {"b": [8, 1.5]}                    # only the first pair's v moves by +1
    out = place_lines(rg, moved, "line")
    new = next(l for l in out["lines"] if l["id"] == line["id"])
    assert new["coordinate"] == pytest.approx(4 + 0.5 * (t * 1.0))
    outp = place_lines(rg, moved, "pair")
    segs = {s["wall"]: s["coordinate"] for s in outp["segments"]}
    assert segs["p0w0"] == pytest.approx(4 + t * 1.0) and segs["p1w0"] == pytest.approx(4.0)


def test_pair_mode_segments_move_independently():
    rg = _rg()
    out = place_lines(rg, {"b": [5.5, 2]}, "pair")
    ab, bc = _pair(rg, "a", "b"), _pair(rg, "b", "c")
    seg = {s["wall"]: s["coordinate"] for s in out["segments"]}
    assert seg[ab["id"]] == pytest.approx(3 + ab["t"] * 0.5)
    assert seg[bc["id"]] == pytest.approx(7 + (1 - bc["t"]) * 0.5)


def test_fixed_lines_do_not_move():
    rg = _rg()
    out = place_lines(rg, {"a": [0.5, 2], "c": [9.5, 2]}, "line")
    for l in out["lines"]:
        if l["fixed"]:
            src = next(x for x in rg["lines"] if x["id"] == l["id"])
            assert l["coordinate"] == src["coordinate"]


def test_order_warning_when_line_passes_neighbour():
    rg = _rg()
    out = place_lines(rg, {"a": [9.0, 2]}, "line")
    assert out["warnings"], "x3 should pass x7"
    flagged = {l["id"] for l in out["lines"] if l["violation"]}
    ab, bc = _pair(rg, "a", "b"), _pair(rg, "b", "c")
    assert {ab["line"], bc["line"]} <= flagged
    out_p = place_lines(rg, {"a": [9.0, 2]}, "pair")
    assert out_p["warnings"]
    assert any(s["violation"] for s in out_p["segments"])


def test_bad_mode():
    with pytest.raises(ValueError):
        place_lines(_rg(), {}, "nope")


def _wrap_rg(pos_ring=(2, 2)):
    """L-shaped room `l` wraps the rectangle `r` (x 4..8, y 0..4) on two sides.
    Shared walls: vertical x=4 (y 0..4) and horizontal y=4 (x 4..8)."""
    boundary = [[0, 0], [10, 0], [10, 8], [0, 8]]
    l_poly = [[0, 0], [4, 0], [4, 4], [8, 4], [8, 8], [0, 8]]
    r_poly = _rect(4, 0, 8, 4)
    nodes = [{"id": "l", "pos": [2.0, 4.0]}, {"id": "r", "pos": [6.0, 2.0]}]
    # x gap 4, y gap -2 (|2| = 25% of 8): both walls non-degenerate
    return build_relative_grid(nodes, {"l": l_poly, "r": r_poly}, [{"u": "l", "v": "r"}], boundary)


def test_two_walls_in_one_pair():
    rg = _wrap_rg()
    assert len(rg["pairs"]) == 1
    pair = rg["pairs"][0]
    assert len(pair["walls"]) == 2
    assert [w["id"] for w in pair["walls"]] == ["p0w0", "p0w1"]
    by_axis = {w["axis"]: w for w in pair["walls"]}
    assert by_axis["x"]["coord"] == pytest.approx(4.0)
    assert (by_axis["x"]["a0"], by_axis["x"]["a1"]) == pytest.approx((0.0, 4.0))
    assert by_axis["x"]["t"] == pytest.approx((4 - 2) / (6 - 2))
    assert by_axis["y"]["coord"] == pytest.approx(4.0)
    assert (by_axis["y"]["a0"], by_axis["y"]["a1"]) == pytest.approx((4.0, 8.0))
    assert by_axis["y"]["t"] == pytest.approx((4 - 4) / (2 - 4))
    # every wall is on a line that lists its id
    for w in pair["walls"]:
        ln = next(l for l in rg["lines"] if l["id"] == w["line"])
        assert w["id"] in ln["walls"]


@pytest.mark.parametrize("mode", ["line", "pair"])
def test_two_wall_pair_reproduces_and_moves(mode):
    rg = _wrap_rg()
    same = place_lines(rg, {n["id"]: n["pos"] for n in rg["nodes"]}, mode)
    for src, new in zip(rg["lines"], same["lines"]):
        assert new["coordinate"] == src["coordinate"]
    out = place_lines(rg, {"r": [7.0, 2.0]}, mode)      # r moves +1 in x
    wx = next(w for w in rg["pairs"][0]["walls"] if w["axis"] == "x")
    seg = next(s for s in out["segments"] if s["wall"] == wx["id"])
    assert seg["coordinate"] == pytest.approx(4 + wx["t"] * 1.0)


def test_collinear_pieces_merge_into_one_wall():
    """Room a has a notch edge split in two collinear edges against b: one wall."""
    a = [[0, 0], [4, 0], [4, 2], [4, 4], [0, 4]]        # x=4 edge as two collinear pieces
    b = _rect(4, 0, 10, 4)
    rg = build_relative_grid([{"id": "a", "pos": [2, 2]}, {"id": "b", "pos": [7, 2]}],
                             {"a": a, "b": b}, [{"u": "a", "v": "b"}], BOUNDARY)
    assert len(rg["pairs"][0]["walls"]) == 1
    w = rg["pairs"][0]["walls"][0]
    assert (w["a0"], w["a1"]) == pytest.approx((0.0, 4.0))


# ── Phase A2: remap_source_rooms and line_landing ─────────────────────────────

from packages.floorplan_core.relative_grid import line_landing, remap_source_rooms  # noqa: E402


def _placed(rg, shift, node="b"):
    """place_lines on `rg` with `node` moved by `shift` on x."""
    b = next(n for n in rg["nodes"] if n["id"] == node)
    return place_lines(rg, {node: [b["pos"][0] + shift, b["pos"][1]]}, "line")


def test_remap_identity_is_exact():
    nodes, rooms, edges = _plan()
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    out, rep = remap_source_rooms(rg, place_lines(rg, {}, "line"), rooms)
    assert rep["ok"] and rep["error"] is None
    assert out == rooms
    assert rep["moved"] == {"x": [], "y": []}


def test_remap_shift_moves_polygon_vertices_with_their_line():
    nodes, rooms, edges = _plan()
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    placed = _placed(rg, 0.5)          # b moves +0.5: lines x(3) and x(7) both ride on b (t = 0 and 1 partly)
    out, rep = remap_source_rooms(rg, placed, rooms)
    assert rep["ok"]
    new = {l["id"]: l["coordinate"] for l in placed["lines"]}
    src = {l["id"]: l["coordinate"] for l in rg["lines"]}
    moved = [i for i in new if abs(new[i] - src[i]) > 1e-9]
    assert moved, "a line must have moved"
    # every vertex that sat on a moved line sits on its new coordinate
    for i in moved:
        ln = next(l for l in rg["lines"] if l["id"] == i)
        ai = 0 if ln["axis"] == "x" else 1
        for k, poly in rooms.items():
            for p, q in zip(poly, out[k]):
                if abs(p[ai] - src[i]) < 1e-9:
                    assert abs(q[ai] - new[i]) < 1e-9
    # boundary ends stay
    xs = [p[0] for poly in out.values() for p in poly]
    assert min(xs) == 0 and max(xs) == 10
    # monotone: room a's right edge stays left of c's left edge
    assert max(p[0] for p in out["a"]) < min(p[0] for p in out["c"])


def test_remap_inversion_returns_error_and_no_rooms():
    nodes, rooms, edges = _plan()
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    placed = _placed(rg, 8.0, "a")     # a far to the right: x(3) rides to 7.6 and passes x(7)
    out, rep = remap_source_rooms(rg, placed, rooms)
    assert out is None
    assert rep["ok"] is False and "x" in rep["error"]


def test_line_landing_met_and_missed_on_a_synthetic_plan():
    nodes, rooms, edges = _plan()
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    placed = place_lines(rg, {}, "line")
    plan = {"rooms": [{"id": k, "polygon": v} for k, v in rooms.items()]}
    res = line_landing(rg, placed, plan, tol_mm=50.0, mm_per_unit=1000.0)
    free = [l for l in rg["lines"] if not l["fixed"]]
    assert {r["line"] for r in res} == {l["id"] for l in free}
    assert all(r["met"] and r["miss_mm"] == pytest.approx(0.0, abs=1e-6) for r in res)
    # every interior x wall moves 0.2 units: the x lines miss by 200 mm
    shifted = {k: [[p[0] + 0.2 if 0 < p[0] < 10 else p[0], p[1]] for p in v] for k, v in rooms.items()}
    plan2 = {"rooms": [{"id": k, "polygon": v} for k, v in shifted.items()]}
    res2 = line_landing(rg, placed, plan2, tol_mm=50.0, mm_per_unit=1000.0)
    xs = [r for r in res2 if r["axis"] == "x"]
    assert xs and all(not r["met"] for r in xs)
    assert max(r["miss_mm"] for r in xs) == pytest.approx(200.0, abs=1e-6)


# ── t_override (2026-11-17) ───────────────────────────────────────────────────

def test_t_override_single_wall_line_moves_exactly():
    rg = _rg()
    ab = _pair(rg, "a", "b")
    line = next(l for l in rg["lines"] if l["walls"] == [ab["id"]])
    t_new = 0.8
    for mode in ("line", "pair"):
        out = place_lines(rg, {}, mode, {ab["id"]: t_new})
        xu, xv = 1.5, 5.0
        want = xu + t_new * (xv - xu)
        got = next(l for l in out["lines"] if l["id"] == line["id"])["coordinate"]
        assert got == pytest.approx(want)
        seg = next(s for s in out["segments"] if s["wall"] == ab["id"])["coordinate"]
        assert seg == pytest.approx(want)
    # with moved nodes the override uses the current node positions
    out = place_lines(rg, {"a": [2.0, 2], "b": [6.0, 2]}, "line", {ab["id"]: 0.5})
    assert next(l for l in out["lines"] if l["id"] == line["id"])["coordinate"] == pytest.approx(4.0)


def test_t_override_shared_line_moves_by_the_mean():
    rooms = {"a": _rect(0, 0, 4, 3), "b": _rect(4, 0, 10, 3), "c": _rect(0, 3, 4, 6),
             "d": _rect(4, 3, 10, 6)}
    pos = {"a": [2, 1.5], "b": [7, 1.5], "c": [2, 4.5], "d": [7, 4.5]}
    nodes = [{"id": k, "pos": v} for k, v in pos.items()]
    edges = [{"u": "a", "v": "b"}, {"u": "c", "v": "d"}]
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    line = next(l for l in rg["lines"] if l["axis"] == "x" and len(l["walls"]) == 2)
    t0 = rg["pairs"][0]["walls"][0]["t"]
    t_new = t0 + 0.2
    out = place_lines(rg, {}, "line", {"p0w0": t_new})
    new = next(l for l in out["lines"] if l["id"] == line["id"])["coordinate"]
    w1 = 2 + t_new * 5                    # overridden wall: u + t' (v - u)
    assert new == pytest.approx((w1 + 4.0) / 2)
    outp = place_lines(rg, {}, "pair", {"p0w0": t_new})
    segs = {s["wall"]: s["coordinate"] for s in outp["segments"]}
    assert segs["p0w0"] == pytest.approx(w1) and segs["p1w0"] == pytest.approx(4.0)


def test_t_override_ignores_degenerate_and_fixed():
    nodes, rooms, edges = _plan()
    nodes[1]["pos"] = [1.8, 2]
    rg = build_relative_grid(nodes, rooms, edges, BOUNDARY)
    ab = _pair(rg, "a", "b")
    out = place_lines(rg, {}, "line", {ab["id"]: 0.9})
    for l, s in zip(out["lines"], rg["lines"]):
        assert l["coordinate"] == s["coordinate"]
