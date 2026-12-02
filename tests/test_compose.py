"""Plate composition record: requirements, slot status transitions, export round trip."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from packages.floor_plate_design import compose as C  # noqa: E402

SQ = [[0, 0], [9, 0], [9, 9], [0, 9]]  # plate metres


def unit(uid="u1", typ="2B1b"):
    return {"id": uid, "type": typ, "polygon": SQ, "entrance_point": [4.5, 0.0],
            "typed_edges": [{"edge_index": 0, "type": "facing_corridor"}, {"edge_index": 2, "type": "external"}],
            "area": 81.0}


def server_plan(pid=7):
    return {"id": pid, "retrieval": {"dist": 0.25, "mirror": False},
            "rooms": [{"id": "r_1", "type": 3, "source_type": 3, "label": "living", "polygon": SQ}]}


def gen_result(ok=True):
    return {
        "rooms": [{"id": "r_1/primary", "type": "living", "polygon": [[0, 0], [0.5, 0], [0.5, 0.5]]}],
        "edges": [{"u": "r_1/primary", "v": "r_2", "connection": 1}],
        "node_pos": {"r_1/primary": [0.25, 0.1]}, "room_edges": {}, "feasible": True, "report": {"coverage": 1.0},
        "sensors": {"summary": {"gates_pass": ok, "passed": 5 if ok else 3, "total": 7, "soft_score": 0.0},
                    "checks": [{"sensor": "reachability", "kind": "hard", "ok": ok, "detail": "x"},
                               {"sensor": "node_in_room", "kind": "soft", "ok": True, "detail": "y"}]},
    }


@pytest.mark.parametrize("typ,beds,baths", [("1B1b", 1, 1), ("2B1b", 2, 1), ("2B2b", 2, 2), ("3B2b", 3, 2),
                                           ("", 1, 1), ("studio", 1, 1)])
def test_requirements_per_type(typ, beds, baths):
    """Stage 2 rule 1: bedrooms and bathrooms from the type."""
    assert C.requirements_for({"type": typ}) == {
        "bedrooms": beds, "bathrooms": baths, "balcony": False, "study": False, "storage": False, "dining": False}


def test_requirements_unknown_type_defaults_to_one_bedroom():
    assert C.requirements_for({"type": "studio"})["bedrooms"] == 1
    assert C.requirements_for({})["balcony"] is False


def test_status_transitions():
    s = C.new_slot(unit())
    assert s.status == C.PENDING
    with pytest.raises(ValueError):
        C.mark_edited(s, {"rank": 2, "mirror": False}, {}, {}, None)  # pending -> edited not allowed
    C.mark_generated(s, [C.candidate_record(server_plan(), 1)], {"rank": 1, "mirror": False},
                     C.plan_record(gen_result(), server_plan()), C.DEFAULT_OPTIONS, gen_result()["sensors"])
    assert s.status == C.GENERATED and s.error is None
    with pytest.raises(ValueError):
        C.mark_failed(s, "late")  # generated -> failed not allowed
    C.mark_edited(s, {"rank": 2, "mirror": False}, s.plan, C.DEFAULT_OPTIONS, gen_result(False)["sensors"])
    assert s.status == C.EDITED and s.chosen["rank"] == 2
    C.mark_edited(s, {"rank": 3, "mirror": False}, s.plan, C.DEFAULT_OPTIONS, None)
    assert s.status == C.EDITED
    f = C.new_slot(unit("u2"))
    C.mark_failed(f, "boom")
    assert f.status == C.FAILED and f.error == "boom"
    C.mark_edited(f, {"rank": 1, "mirror": False}, {}, {}, None)  # failed -> edited allowed
    assert f.status == C.EDITED and f.error is None


def test_sensors_record_keeps_failing_only():
    rec = C.sensors_record(gen_result(False)["sensors"])
    assert [c["sensor"] for c in rec["failing"]] == ["reachability"]
    assert C.hard_fail(gen_result(False)["sensors"]) and not C.hard_fail(gen_result(True)["sensors"])


def test_source_type_tagging_follows_node_ids():
    rooms = C.tag_source_types([{"id": "r_1/primary", "type": "living"}, {"id": "zz", "type": "bath"}],
                               server_plan())
    assert rooms[0]["source_type"] == 3 and rooms[1]["source_type"] == "bath"


def test_compose_plate_continues_after_a_failure():
    asm = {"units": [unit("u1"), unit("u2", "1B1b")], "boundary": SQ}
    seen = []

    def retrieve(b, e, t, req, topn):
        seen.append((b, e, req, topn))
        if len(seen) == 2:
            raise RuntimeError("no index")
        return [server_plan(7), server_plan(8)]

    def generate(fp, b, e, t, req, opts):
        assert opts["source_grid"] and opts["expand_nodes"] and opts["core_placement"] is False
        return gen_result()

    comp = C.compose_plate(asm, retrieve, generate)
    assert comp.slots["u1"].status == C.GENERATED and comp.slots["u2"].status == C.FAILED
    assert comp.slots["u2"].error == "no index"
    assert seen[0][0][1] == [0.5, 0.0] and seen[0][1] == [0.25, 0.0] and seen[0][3] == 5
    assert seen[0][2] == {"bedrooms": 2, "bathrooms": 1, "balcony": False, "study": False, "storage": False, "dining": False}
    assert [c["rank"] for c in comp.slots["u1"].candidates] == [1, 2]
    ch = comp.slots["u1"].chosen
    assert (ch["rank"], ch["mirror"]) == (1, False)


def test_export_round_trip_and_metres():
    asm = {"units": [unit("u1")], "boundary": SQ}
    comp = C.compose_plate(asm, lambda *a: [server_plan()], lambda *a: gen_result())
    out = C.to_export(comp)
    back = json.loads(json.dumps(out))
    assert back == out
    room = back["slots"]["u1"]["plan"]["rooms"][0]
    assert room["polygon_m"][1] == [9.0, 0.0]  # 0.5 x 18
    assert back["slots"]["u1"]["plan"]["node_pos_m"]["r_1/primary"] == [4.5, 1.8]
    assert back["slots"]["u1"]["candidates"] == [{"plan_id": 7, "rank": 1, "dist": 0.25}]
    assert back["plate"]["units"][0]["id"] == "u1" and back["slots"]["u1"]["status"] == "generated"


def test_record_round_trip_keeps_state():
    asm = {"units": [unit("u1")], "boundary": SQ}
    comp = C.compose_plate(asm, lambda *a: [server_plan()], lambda *a: gen_result())
    rec = json.loads(json.dumps(C.to_record(comp)))
    again = C.from_record(rec)
    assert again.slots["u1"].status == C.GENERATED
    assert C.to_export(again) == C.to_export(comp)


def test_windows_travel_in_the_record_and_export_in_metres():
    gen = gen_result()
    gen["windows"] = [{"room": "r_1/primary", "edge_index": 0, "centre": [0.25, 0.0], "wall": [[0.0, 0.0], [0.5, 0.0]],
                       "width": 0.0003, "width_mm": 5400.0, "sill_mm": 0.0, "head_mm": 2400.0, "kind": "window"}]
    rec = C.plan_record(gen, server_plan())
    assert rec["windows"] == gen["windows"]
    out = C._plan_export(rec)
    w = out["windows_m"][0]
    assert w["centre"] == [4.5, 0.0] and w["wall"] == [[0.0, 0.0], [9.0, 0.0]]
    assert w["room"] == "r_1/primary" and w["sill_mm"] == 0.0 and w["head_mm"] == 2400.0
    assert C._plan_export(C.plan_record(gen_result(), server_plan()))["windows_m"] == []


def test_balcony_flag_reaches_retrieve_and_record_keeps_it():
    asm = {"units": [unit("u1"), unit("u2", "3B2b")], "boundary": SQ}
    seen_req, seen_opts = [], []

    def retrieve(b, e, t, req, topn):
        seen_req.append(req)
        return [server_plan(7)]

    def generate(fp, b, e, t, req, opts):
        seen_opts.append(dict(opts))
        return gen_result()

    comp = C.compose_plate(asm, retrieve, generate, balcony=True)
    assert all(r["balcony"] is True for r in seen_req) and len(seen_req) == 2
    assert all(s.requirements["balcony"] is True for s in comp.slots.values())
    assert comp.options["balcony"] is True
    assert all("balcony" not in o for o in seen_opts)  # generator options stay separate
    assert all("balcony" not in s.options for s in comp.slots.values())
    back = C.from_record(json.loads(json.dumps(C.to_record(comp))))
    assert back.options["balcony"] is True
    assert all(s.requirements["balcony"] is True for s in back.slots.values())
    off = C.compose_plate(asm, retrieve, generate)
    assert off.options["balcony"] is False and off.slots["u1"].requirements["balcony"] is False
    assert C.requirements_for({"type": "2B1b"}, balcony=True)["balcony"] is True


# -- best of the top candidates (1c, 2026-11-24) ------------------------------------------

def _compose_scored(scores):
    """Compose one unit; scores[i] = (gates_pass, passed) or an exception for rank i + 1."""
    tried = []

    def generate(fp, *a):
        i = fp["id"] - 1
        tried.append(i + 1)
        if isinstance(scores[i], Exception):
            raise scores[i]
        g, n = scores[i]
        r = gen_result(g)
        r["sensors"]["summary"].update(gates_pass=g, passed=n)
        r["node_pos"] = {"r_1/primary": [float(i), 0.0]}
        return r

    plans = [server_plan(i + 1) for i in range(len(scores))]
    s = C.compose_plate({"units": [unit()], "boundary": SQ}, lambda *a: plans, generate).slots["u1"]
    return s, tried


@pytest.mark.parametrize("scores,rank,tried", [
    ([(False, 5), (True, 6), (True, 6)], 2, [1, 2, 3]),    # better; tie goes to the lower rank
    ([(False, 6), (True, 5), (False, 6)], 2, [1, 2, 3]),   # gates before count
    ([(False, 5), (False, 5), (False, 5)], 1, [1, 2, 3]),  # all equal
    ([(True, 7), (True, 7), (True, 7)], 1, [1]),           # perfect: stop
    ([(False, 5), (True, 7), (True, 7)], 2, [1, 2]),
    ([(False, 5), (False, 4), (False, 4), (True, 7)], 1, [1, 2, 3]),  # rank 4 not tried
    ([RuntimeError("x"), (False, 4), (False, 3)], 2, [1, 2, 3]),
])
def test_best_candidate_kept(scores, rank, tried):
    s, seen = _compose_scored(scores)
    assert s.status == C.GENERATED and s.chosen["rank"] == rank and seen == tried
    assert [t["rank"] for t in s.chosen["trials"]] == tried
    assert s.chosen["reason"].startswith(f"rank {rank}")
    # plan and sensors are the chosen candidate's
    assert s.plan["node_pos"]["r_1/primary"][0] == float(rank - 1)
    assert s.sensors["summary"]["passed"] == scores[rank - 1][1]
    assert len(s.candidates) == len(scores)
    json.dumps(s.chosen)


def test_all_candidates_raise_fails_with_first_error():
    s, tried = _compose_scored([RuntimeError("first"), RuntimeError("b"), RuntimeError("c")])
    assert s.status == C.FAILED and s.error == "first" and tried == [1, 2, 3] and len(s.candidates) == 3


def test_no_sensor_result_ranks_last():
    assert C.realised_score(None) < C.realised_score({"summary": {"gates_pass": False, "passed": 0}})


# ── stage 2 rules 2 and 4 (2026-12-02) ───────────────────────────────────────

def rect_unit(w, d, ext=(2,)):
    """Rectangle w x d (m), facade on the edges in `ext` (edge 2 is the top, y = d)."""
    poly = [[0, 0], [w, 0], [w, d], [0, d]]
    return {"id": "u1", "type": "2B1b", "polygon": poly,
            "typed_edges": [{"edge_index": k, "type": "external" if k in ext else "shared_wall"} for k in range(4)]}


def l_unit(leg_w, deep_w):
    """L, counter-clockwise: a shallow leg (3.0 m deep, `leg_w` wide) beside a deep part (6.0 m, `deep_w`
    wide). Both top edges are external."""
    w = leg_w + deep_w
    # edges: 0 bottom, 1 right, 2 top of the deep part (y = 6), 3 step, 4 top of the shallow leg (y = 3), 5 left
    poly = [[0, 0], [w, 0], [w, 6], [leg_w, 6], [leg_w, 3], [0, 3]]
    return {"id": "u1", "type": "2B1b", "polygon": poly,
            "typed_edges": [{"edge_index": 2, "type": "external"}, {"edge_index": 4, "type": "external"}]}


def test_rule2_defaults_and_keys_retrieval_reads():
    req = C.requirements_for({"type": "2B2b"}, balcony=True)
    assert (req["study"], req["storage"], req["dining"]) == (False, False, False)
    from packages.floorplan_core.retrieval import _req_to_room_desc
    import numpy as np
    base = {"bedrooms": 2, "bathrooms": 2, "balcony": True}
    assert np.array_equal(_req_to_room_desc(base), _req_to_room_desc(req))


def test_gate_not_applied_when_plate_balcony_off():
    s = C.new_slot(rect_unit(6, 3.0, ext=(0,)), balcony=False)
    assert s.requirements["balcony"] is False and s.brief_notes == []


def test_gate_rectangle_5m_deep_passes():
    s = C.new_slot(rect_unit(6, 5.0), balcony=True)
    assert s.requirements["balcony"] is True and s.brief_notes == []


def test_gate_l_unit_shallow_leg_deep_stretch_passes():
    # top edge: 4.0 m over a 3.0 m deep leg (edge 4, y = 3), 3.0 m over the 6.0 m deep part (edge 2)
    s = C.new_slot(l_unit(4.0, 3.0), balcony=True)
    assert s.requirements["balcony"] is True and s.brief_notes == []


def test_gate_deep_stretch_narrower_than_gate_fails_with_reason():
    s = C.new_slot(l_unit(8.0, 2.0), balcony=True)  # deep part only 2.0 m wide
    assert s.requirements["balcony"] is False
    assert s.brief_notes == ["balcony off: 3.0 m deep"]


def test_gate_every_stretch_shallow_fails():
    s = C.new_slot(rect_unit(6, 4.0), balcony=True)
    assert s.requirements["balcony"] is False
    assert s.brief_notes == ["balcony off: 4.0 m deep"]


def test_gate_merges_collinear_external_edges():
    u = rect_unit(6, 5.0, ext=())
    u["polygon"] = [[0, 0], [6, 0], [6, 5], [3, 5], [0, 5]]  # top split in two 3.0 m edges
    u["typed_edges"] = [{"edge_index": 2, "type": "external"}, {"edge_index": 3, "type": "external"}]
    assert C.balcony_best_depth(u) == pytest.approx(5.0)
    assert C.balcony_best_depth(rect_unit(6, 5.0, ext=())) == 0.0


def test_record_round_trip_keeps_brief_notes():
    asm = {"units": [rect_unit(6, 4.0)], "boundary": SQ}
    comp = C.new_composed(asm, balcony=True)
    assert comp.slots["u1"].brief_notes
    back = C.from_record(json.loads(json.dumps(C.to_record(comp))))
    assert back.slots["u1"].brief_notes == comp.slots["u1"].brief_notes
    assert back.slots["u1"].requirements["balcony"] is False


# Rule 5, spare-area suggestion (target area of 2B1b is 65.0 m2 in assembler.PARAMS)
def area_unit(area, typ="2B1b", poly=True):
    u = {"id": "u1", "type": typ, "area": area}
    if poly:
        u["polygon"] = [[0, 0], [10, 0], [10, 7], [0, 7]]
    return u


@pytest.mark.parametrize("area,expected", [
    (65.0, None), (60.0, None), (67.9, None),
    (68.0, "+3 m\u00b2 above target: storage?"),
    (72.9, "+8 m\u00b2 above target: storage?"),
    (72.99, "+8 m\u00b2 above target: storage?"),
    (73.0, "+8 m\u00b2 above target: study?"),
    (80.4, "+15 m\u00b2 above target: study?"),
])
def test_rule5_thresholds(area, expected):
    # 72.9 is excess 7.9 (storage); 73.0 is excess 8.0 (study)
    assert C.spare_area_suggestion(area_unit(area)) == expected


def test_rule5_requirements_unchanged():
    for area in (65.0, 68.0, 73.0):
        plain = C.new_slot({"id": "u1", "type": "2B1b"}, balcony=True)
        s = C.new_slot(area_unit(area, poly=False), balcony=True)
        assert s.requirements == plain.requirements and s.brief_notes == []


def test_rule5_polygon_area_when_no_area_field():
    u = area_unit(None)
    u.pop("area")
    u["polygon"] = [[0, 0], [10, 0], [10, 7.5], [0, 7.5]]  # 75.0 m2: excess 10
    assert C.spare_area_suggestion(u) == "+10 m\u00b2 above target: study?"


def test_rule5_unknown_type_gives_none():
    assert C.spare_area_suggestion(area_unit(200.0, typ="studio")) is None
    assert C.new_slot(area_unit(200.0, typ=""), balcony=True).brief_suggestion is None


def test_rule5_record_round_trip_keeps_suggestion():
    asm = {"units": [area_unit(75.0)], "boundary": SQ}
    comp = C.new_composed(asm)
    assert comp.slots["u1"].brief_suggestion == "+10 m\u00b2 above target: study?"
    back = C.from_record(json.loads(json.dumps(C.to_record(comp))))
    assert back.slots["u1"].brief_suggestion == comp.slots["u1"].brief_suggestion


# ── stage 2 rule 3: per-unit brief edits ─────────────────────────────────────

def two_slot_plate(balcony=True):
    u2 = rect_unit(6, 4.0)
    u2["id"] = "u2"
    asm = {"units": [rect_unit(6, 4.0), u2], "boundary": SQ}
    return C.new_composed(asm, balcony=balcony)


def test_brief_edit_study_on_one_slot_only():
    comp = two_slot_plate(balcony=False)
    C.apply_brief_edit(comp.slots["u1"], {"study": True})
    assert comp.slots["u1"].requirements["study"] is True
    assert comp.slots["u2"].requirements["study"] is False
    assert comp.slots["u1"].requirements["storage"] is False and comp.slots["u1"].requirements["dining"] is False


def test_brief_edit_balcony_over_gate_note_and_back():
    comp = two_slot_plate(balcony=True)
    s = comp.slots["u1"]
    assert s.requirements["balcony"] is False and s.brief_notes == ["balcony off: 4.0 m deep"]
    C.apply_brief_edit(s, {"balcony": True})
    assert s.requirements["balcony"] is True
    assert s.brief_notes == ["balcony on by edit (gate: 4.0 m deep)"]
    C.apply_brief_edit(s, {"balcony": True, "study": True})  # idempotent
    assert s.brief_notes == ["balcony on by edit (gate: 4.0 m deep)"]
    C.apply_brief_edit(s, {"balcony": False})
    assert s.brief_notes == ["balcony off: 4.0 m deep"]
    assert comp.slots["u2"].brief_notes == ["balcony off: 4.0 m deep"]


def test_brief_edit_without_gate_note_leaves_notes():
    comp = two_slot_plate(balcony=False)
    C.apply_brief_edit(comp.slots["u1"], {"balcony": True})
    assert comp.slots["u1"].requirements["balcony"] is True and comp.slots["u1"].brief_notes == []


def test_brief_edit_round_trip_keeps_edits():
    comp = two_slot_plate(balcony=True)
    C.apply_brief_edit(comp.slots["u1"], {"balcony": True, "dining": True})
    back = C.from_record(json.loads(json.dumps(C.to_record(comp))))
    assert back.slots["u1"].requirements["balcony"] is True and back.slots["u1"].requirements["dining"] is True
    assert back.slots["u1"].brief_notes == ["balcony on by edit (gate: 4.0 m deep)"]
    assert back.slots["u2"].requirements["dining"] is False


def test_brief_edits_argument_edits_only_that_slot_and_reaches_retrieve():
    u2 = rect_unit(6, 5.0)
    u2["id"] = "u2"
    asm = {"units": [rect_unit(6, 5.0), u2], "boundary": SQ}
    seen = {}

    def retrieve(b, e, t, req, topn):
        seen[len(seen)] = dict(req)
        return [server_plan(7)]

    def generate(fp, b, e, t, req, opts):
        return gen_result()

    comp = C.new_composed(asm, balcony=False, brief_edits={"u1": {"study": True}, "zz": {"study": True}})
    assert comp.slots["u1"].requirements["study"] is True and comp.slots["u2"].requirements["study"] is False
    assert comp.slots["u1"].status == C.PENDING
    full = C.compose_plate(asm, retrieve, generate, balcony=True, brief_edits={"u1": {"study": True, "balcony": False}})
    assert seen[0]["study"] is True and seen[0]["balcony"] is False
    assert seen[1]["study"] is False and seen[1]["balcony"] is True
    assert full.slots["u1"].requirements["study"] is True and full.slots["u2"].requirements["study"] is False


def test_brief_edits_argument_rewrites_gate_note():
    comp = C.new_composed({"units": [rect_unit(6, 2.0)], "boundary": SQ}, balcony=True)
    off = comp.slots["u1"].brief_notes
    assert off and off[0].startswith("balcony off: ")
    comp2 = C.new_composed({"units": [rect_unit(6, 2.0)], "boundary": SQ}, balcony=True, brief_edits={"u1": {"balcony": True}})
    assert comp2.slots["u1"].brief_notes[0].startswith("balcony on by edit (gate: ")
    assert comp2.slots["u1"].requirements["balcony"] is True
