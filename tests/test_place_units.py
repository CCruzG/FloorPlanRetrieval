"""Placement for all units (2026-11-20). Brain tests use a fake runner (no index, no model).
The integration test composes test-plate-002 and places it (needs the index, boundary library
and RPlan data; skipped when absent)."""
import copy
import multiprocessing
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from packages.floor_plate_design import compose as C  # noqa: E402
from packages.floor_plate_design import place_units as PU  # noqa: E402

SQ = [[0, 0], [9, 0], [9, 9], [0, 9]]


def unit(uid):
    return {"id": uid, "type": "2B1b", "polygon": SQ, "entrance_point": [4.5, 0.0],
            "typed_edges": [{"edge_index": 0, "type": "facing_corridor"}], "area": 81.0}


def sensors(passed, gates=True):
    return {"summary": {"gates_pass": gates, "passed": passed, "total": 7, "soft_score": 0.0},
            "checks": [{"sensor": "min_room_size", "kind": "hard", "ok": passed == 7, "detail": "x"}]}


def gen_result(passed):
    return {"rooms": [{"id": "r_1", "type": "living", "polygon": [[0, 0], [.5, 0], [.5, .5]]}],
            "edges": [], "node_pos": {}, "room_edges": {}, "feasible": True, "report": {},
            "sensors": sensors(passed)}


def server_plan():
    return {"id": 7, "retrieval": {"dist": 0.1}, "rooms": [{"id": "r_1", "type": 3, "label": "living", "polygon": SQ}]}


def make_composed(statuses=("generated", "generated", "generated", "failed")):
    uids = [f"u{i + 1}" for i in range(len(statuses))]
    comp = C.new_composed({"units": [unit(u) for u in uids]})
    for u, st in zip(uids, statuses):
        slot = comp.slots[u]
        if st == "failed":
            C.mark_failed(slot, "retrieval returned no plans")
        else:
            C.mark_generated(slot, [C.candidate_record(server_plan(), 1)], {"rank": 1, "mirror": False},
                             C.plan_record(gen_result(3), server_plan()), C.DEFAULT_OPTIONS, sensors(3))
    return comp


def fake_runner(job):
    """u1 placed, u2 needs_model, u3 raises. Pure function of the job."""
    uid = job["unit_id"]
    assert job["base_inputs"]["boundary"][2] == [0.5, 0.5]  # unit polygon / 18
    assert job["limits"]["max_candidates"] == PU.MAX_CANDIDATES
    if uid == "u3":
        raise RuntimeError("boom")
    placed = uid == "u1"
    plan = {"rooms": [{"id": "r_1", "type": "living", "polygon": [[0, 0], [.25, 0], [.25, .25]]}],
            "edges": [], "node_pos": {}, "room_edges": {}, "feasible": True, "report": {}, "frame": None,
            "doors": [], "windows": []}
    return {"status": PU.PLACED if placed else PU.NEEDS_MODEL,
            "agent_status": "solved_by_search" if placed else "needs_model", "reason": "r",
            "steps": [{"tool": "set_line", "params": {}}] if placed else [], "n_rule_steps": 0,
            "sensors_before": {"passed": 3, "total": 7, "gates_pass": True},
            "sensors_after": {"passed": 7 if placed else 3, "total": 7, "gates_pass": True},
            "search": {"evaluated": 4, "exhausted": True}, "plan": plan,
            "sensors": sensors(7 if placed else 3)}


def test_status_rules():
    s = C.new_slot(unit("u1"))
    with pytest.raises(ValueError):
        C._move(s, C.PLACED)  # pending -> placed
    comp = make_composed(("generated", "failed"))
    with pytest.raises(ValueError):
        C._move(comp.slots["u2"], C.PLACED)  # failed -> placed
    C._move(comp.slots["u1"], C.PLACED)
    C._move(comp.slots["u1"], C.PLACED)
    C._move(comp.slots["u1"], C.EDITED)
    C._move(comp.slots["u1"], C.PLACED)


def test_statuses_error_and_pre_fix_plan():
    comp = make_composed()
    before = copy.deepcopy(comp.slots["u1"].plan)
    comp, rep = PU.place_units(comp, fake_runner, workers=1)
    rows = {r["unit_id"]: r for r in rep["units"]}
    assert rows["u1"]["status"] == "placed" and rows["u1"]["n_steps"] == 1
    assert rows["u1"]["sensors_before"]["passed"] == 3 and rows["u1"]["sensors_after"]["passed"] == 7
    assert rows["u2"]["status"] == "needs_model"
    assert rows["u3"]["status"] == "error" and "boom" in rows["u3"]["error"]
    assert rows["u4"]["status"] == "skipped"
    s = comp.slots
    assert s["u1"].status == C.PLACED and s["u1"].sensors["summary"]["passed"] == 7
    assert s["u1"].plan["rooms"][0]["polygon"][1] == [.25, 0]
    assert s["u1"].placement["pre_plan"] == before and s["u1"].placement["pre_sensors"]["summary"]["passed"] == 3
    assert s["u2"].status == C.GENERATED and s["u2"].plan == before  # unchanged
    assert s["u2"].placement["status"] == "needs_model"
    assert s["u3"].status == C.GENERATED and s["u3"].placement["status"] == "error"
    assert s["u4"].status == C.FAILED and s["u4"].placement is None
    assert rep["workers"] == 1 and rep["wall_s"] >= 0
    # placing again keeps the first pre-fix plan; the record round-trips; export drops the plan
    comp, _ = PU.place_units(C.from_record(C.to_record(comp)), fake_runner, workers=1)
    assert comp.slots["u1"].placement["pre_plan"] == before
    ex = C.to_export(comp)
    assert "pre_plan" not in ex["slots"]["u1"]["placement"] and ex["slots"]["u1"]["status"] == "placed"


def test_parallel_equals_serial():
    rec = C.to_record(make_composed())
    ctx = multiprocessing.get_context("fork")
    a, ra = PU.place_units(C.from_record(copy.deepcopy(rec)), fake_runner, workers=1)
    b, rb = PU.place_units(C.from_record(copy.deepcopy(rec)), fake_runner, workers=3, mp_context=ctx)
    assert rb["workers"] == 3
    assert C.to_record(a) == C.to_record(b)
    strip = lambda r: [{k: v for k, v in u.items() if k != "seconds"} for u in r["units"]]  # noqa: E731
    assert strip(ra) == strip(rb)


def test_default_workers():
    assert PU.default_workers(1) == 1
    assert 1 <= PU.default_workers(50) <= 50


# -- integration on test-plate-002 -----------------------------------------------------------

DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"
needs_data = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index, boundary library or RPlan data not available")


@pytest.fixture(scope="module")
def plate():
    import diag_place_units as D
    from diag_placement_rule import load_server
    S = load_server()
    return S, C.to_record(D.composed_plate(S))


@needs_data
def improved_runner(job):
    """u2 does not pass but improves: 5 -> 6 of 7, the failing checks a subset of before."""
    r = fake_runner(job)
    if job["unit_id"] == "u2":
        r["steps"] = [{"tool": "set_t", "params": {"wall": "w0", "t": 0.3}}]
        r["sensors_before"] = {"passed": 5, "total": 7, "gates_pass": False,
                               "failing": [{"sensor": "min_room_size"}, {"sensor": "room_depth"}]}
        r["sensors_after"] = {"passed": 6, "total": 7, "gates_pass": False,
                              "failing": [{"sensor": "room_depth"}]}
        r["sensors"] = sensors(6)
    return r


def test_improved_needs_model_keeps_the_better_plan():
    comp = make_composed()
    before = copy.deepcopy(comp.slots["u2"].plan)
    comp, rep = PU.place_units(comp, improved_runner, workers=1)
    rows = {r["unit_id"]: r for r in rep["units"]}
    assert rows["u2"]["status"] == "needs_model" and rows["u2"]["improved"] is True
    s = comp.slots["u2"]
    assert s.status == C.PLACED and s.plan != before and s.sensors["summary"]["passed"] == 6
    assert s.placement["improved"] is True and s.placement["pre_plan"] == before
    assert rows["u1"]["improved"] is False


def test_improved_needs_a_gain_and_no_new_failure():
    b = {"passed": 5, "failing": [{"sensor": "a"}, {"sensor": "b"}]}
    assert PU.improved(b, {"passed": 6, "failing": [{"sensor": "a"}]})
    assert not PU.improved(b, {"passed": 5, "failing": [{"sensor": "a"}, {"sensor": "b"}]})
    assert not PU.improved(b, {"passed": 6, "failing": [{"sensor": "c"}]})  # c passed before
    assert not PU.improved(None, b)


def test_plate_002_u2_placed(plate):
    S, rec = plate
    ctx = multiprocessing.get_context("fork")
    comp2, rep = PU.place_units(C.from_record(rec), workers=2, initializer=PU.warm_worker, mp_context=ctx)
    for u in rep["units"]:
        print(u["unit_id"], u["status"], u["sensors_before"], "->", u["sensors_after"],
              u["n_steps"], "steps", u["seconds"], "s")
    rows = {u["unit_id"]: u for u in rep["units"]}
    assert rows["u2"]["status"] == "placed"
    assert rows["u2"]["sensors_after"]["passed"] == rows["u2"]["sensors_after"]["total"]
    slot = comp2.slots["u2"]
    assert slot.status == C.PLACED and slot.sensors["summary"]["passed"] == slot.sensors["summary"]["total"]
    assert slot.placement["pre_plan"] and slot.plan["rooms"] and slot.plan["frame"]
    # the fixed plan differs from the generated one
    assert slot.plan != slot.placement["pre_plan"]
    # needs_model units keep their generated plan, unless the run improved it (2026-11-24)
    for uid, r in rows.items():
        if r["status"] == "needs_model" and not r["improved"]:
            assert comp2.slots[uid].status == C.GENERATED
            assert comp2.slots[uid].plan == C.from_record(rec).slots[uid].plan
    # the record goes through export (plate metres)
    assert C.to_export(comp2)["slots"]["u2"]["plan"]["rooms"]


@needs_data
def test_place_route(plate):
    S, rec = plate
    c = S.app.test_client()
    assert c.post("/compose_plate/place", json={}).status_code == 400
    assert c.post("/compose_plate/place", json={"record": rec, "workers": 0}).status_code == 400
    r = c.post("/compose_plate/place", json={"record": rec, "workers": 2})
    assert r.status_code == 200
    d = r.get_json()
    assert d["status"] == "ok" and d["workers"] == 2 and d["wall_s"] > 0
    rows = {u["unit_id"]: u for u in d["units"]}
    assert set(rows) == set(rec["slots"])
    assert all({"unit_id", "status", "sensors_before", "sensors_after", "steps", "seconds"} <= set(u)
               for u in d["units"])
    assert rows["u2"]["status"] == "placed" and d["record"]["slots"]["u2"]["status"] == "placed"
    # the returned record goes to export and massing
    assert c.post("/compose_plate/export", json={"record": d["record"]}).status_code == 200
    m = c.post("/compose_plate/massing", json={"record": d["record"], "storeys": 2, "floor_to_floor_m": 3.1})
    assert m.status_code == 200 and m.get_json()["prisms"]


# -- a single unit (unit_ids) ----------------------------------------------------------------

def test_single_unit_only_runs_that_unit():
    comp = make_composed(("generated", "generated", "generated"))
    comp, rep = PU.place_units(comp, lambda j: fake_runner({**j, "unit_id": "u1"}) if j["unit_id"] == "u2" else fake_runner(j),
                               workers=1, unit_ids=["u1"])
    assert [r["unit_id"] for r in rep["units"]] == ["u1"] and rep["units"][0]["status"] == "placed"
    assert comp.slots["u1"].status == C.PLACED
    for uid in ("u2", "u3"):
        assert comp.slots[uid].placement is None and comp.slots[uid].status == C.GENERATED
    with pytest.raises(ValueError):
        PU.place_units(comp, fake_runner, workers=1, unit_ids=["u9"])


def test_job_carries_start_info():
    """A generated slot starts from its candidate: no start steps, start.edit none."""
    comp = make_composed(("generated",))
    seen = {}

    def runner(job):
        seen.update(job)
        return fake_runner({**job, "unit_id": "u1"})
    PU.place_units(comp, runner, workers=1)
    assert seen["start_steps"] == [] and seen["start"]["edit"] == "none" and seen["start"]["carried"]


def test_edited_slot_with_connections_starts_from_them():
    """The connection edits of the Unit tab (slot.options) are base inputs of the fix."""
    comp = make_composed(("generated",))
    slot = comp.slots["u1"]
    slot.options = {**slot.options, "connections": [{"u": "r_1", "v": "r_2", "type": "door"}]}
    base = PU.base_inputs_for_slot(unit("u1"), slot)
    assert base["connections"] == [{"u": "r_1", "v": "r_2", "type": "door"}]


# -- starting from an edit (integration, test-plate-002) --------------------------------------

def _edited_slot(comp, uid, base, steps, swap=None, placement=None):
    """Set slot `uid` to the state base (+ swap) + steps, as the Unit tab leaves it (status edited)."""
    from packages.floorplan_core import graph_tools as G
    slot = comp.slots[uid]
    b = {**base, "swap": list(swap)} if swap else base
    out = G.run_steps(b, steps)
    assert out["stopped_at"] is None
    rank = int((slot.chosen or {}).get("rank") or 1)
    src = next(c["plan"] for c in slot.candidates if c["rank"] == rank)
    slot.plan = C.plan_record({**out["plan"], "room_edges": out["room_edges"]}, src)
    slot.sensors = C.sensors_record(out["sensors"])
    slot.status = C.EDITED
    slot.placement = placement
    return out


def _geom(plan):
    return PU._plan_sig(plan)


@needs_data
def test_unit_tab_swap_is_carried(plate):
    from packages.floorplan_core import graph_tools as G
    S, rec = plate
    comp = C.from_record(copy.deepcopy(rec))
    unit_ = next(u for u in comp.assembler["units"] if str(u["id"]) == "u2")
    base = PU.base_inputs_for_slot(unit_, comp.slots["u2"])
    ids = [r["id"] for r in base["fp"]["rooms"]]
    pair = None
    plain = _geom(G.run_steps(base, [])["plan"])
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            out = G.run_steps({**base, "swap": [a, b]}, [])
            if not PU._same_geometry(_geom(out["plan"]), plain):
                pair = [a, b]
                break
        if pair:
            break
    assert pair, "no swap changes the plan"
    _edited_slot(comp, "u2", base, [], swap=pair)
    before = copy.deepcopy(comp.slots["u2"].plan)
    comp, rep = PU.place_units(comp, workers=1, unit_ids=["u2"])
    pl = comp.slots["u2"].placement
    assert [r["unit_id"] for r in rep["units"]] == ["u2"]
    assert "start" in pl, pl
    assert pl["status"] != "error", pl
    assert pl["start"]["edit"] == "swap" and pl["start"]["carried"] and set(pl["start"]["swap"]) == set(pair)
    # a swapped plan often needs the model; either way the record says the swap was the start
    assert pl["status"] in ("placed", "needs_model")
    if pl["status"] == "placed":
        assert pl["pre_plan"] == before  # the edited plan is what the fix is compared with
        b = {**base, "swap": pl["start"]["swap"]}
        assert PU._reproduces(b, pl["steps"], _geom(comp.slots["u2"].plan))
        assert not PU._reproduces(base, pl["steps"], _geom(comp.slots["u2"].plan))
    else:
        assert comp.slots["u2"].plan == before and comp.slots["u2"].status == C.EDITED
    # the steps of the run are built on the swap: they replay under it without a stop
    b = {**base, "swap": pl["start"]["swap"]}
    assert G.run_steps(b, pl["steps"])["stopped_at"] is None


@needs_data
def test_earlier_steps_stay_in_the_final_steps(plate):
    from packages.floorplan_core import graph_tools as G
    S, rec = plate
    comp = C.from_record(copy.deepcopy(rec))
    unit_ = next(u for u in comp.assembler["units"] if str(u["id"]) == "u2")
    base = PU.base_inputs_for_slot(unit_, comp.slots["u2"])
    # a swap_rooms step made before (a previous placement's steps), then the slot is edited again
    names = {r["id"]: r for r in base["fp"]["rooms"]}
    swap_step = None
    ids = list(names)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            st = [{"tool": "swap_rooms", "params": {"a": a, "b": b}}]
            if G.run_steps(base, st)["stopped_at"] is None:
                swap_step = st
                break
        if swap_step:
            break
    assert swap_step
    pre = {"status": PU.PLACED, "steps": swap_step, "pre_plan": comp.slots["u2"].plan,
           "pre_sensors": comp.slots["u2"].sensors}
    _edited_slot(comp, "u2", base, swap_step, placement=pre)
    comp, rep = PU.place_units(comp, workers=1, unit_ids=["u2"])
    pl = comp.slots["u2"].placement
    assert pl["start"]["edit"] == "placement" and pl["start"]["n_start_steps"] == 1
    assert pl["steps"][0] == swap_step[0]
    assert pl["pre_plan"] == pre["pre_plan"]  # no new edit: the first pre-fix plan stays
    assert PU._reproduces(base, pl["steps"], _geom(comp.slots["u2"].plan))


@needs_data
def test_fix_again_is_stable_and_unreproducible_edit_is_reported(plate):
    S, rec = plate
    comp = C.from_record(copy.deepcopy(rec))
    comp, _ = PU.place_units(comp, workers=1, unit_ids=["u2"])
    first = copy.deepcopy(comp.slots["u2"].placement)
    assert first["status"] == "placed" and first["start"]["edit"] == "none"
    comp, _ = PU.place_units(comp, workers=1, unit_ids=["u2"])
    second = comp.slots["u2"].placement
    assert second["start"]["edit"] == "placement" and second["steps"] == first["steps"]
    # an edit nothing can rebuild: one room moved by hand
    slot = comp.slots["u2"]
    slot.plan = copy.deepcopy(slot.plan)
    slot.plan["rooms"][0]["polygon"] = [[x + 0.01, y] for x, y in slot.plan["rooms"][0]["polygon"]]
    slot.status = C.EDITED
    comp, _ = PU.place_units(comp, workers=1, unit_ids=["u2"])
    st = comp.slots["u2"].placement["start"]
    assert st["edit"] == "not_carried" and st["carried"] is False and st["note"]


@needs_data
def test_place_route_unit_ids(plate):
    S, rec = plate
    c = S.app.test_client()
    assert c.post("/compose_plate/place", json={"record": rec, "unit_ids": []}).status_code == 400
    assert c.post("/compose_plate/place", json={"record": rec, "unit_ids": "u2"}).status_code == 400
    assert c.post("/compose_plate/place", json={"record": rec, "unit_ids": ["u99"]}).status_code == 400
    r = c.post("/compose_plate/place", json={"record": rec, "unit_ids": ["u2"]})
    assert r.status_code == 200
    d = r.get_json()
    assert [u["unit_id"] for u in d["units"]] == ["u2"] and d["units"][0]["status"] == "placed"
    slots = d["record"]["slots"]
    assert slots["u2"]["status"] == "placed" and slots["u2"]["placement"]["pre_plan"]
    for uid in slots:
        if uid != "u2":
            assert slots[uid]["status"] == rec["slots"][uid]["status"] and slots[uid]["placement"] is None


# -- agent pass on a slot (A4, 2026-11-26) -----------------------------------------------

def test_apply_agent_kept_after_fix_leaves_the_plan():
    comp = make_composed(("generated",))
    slot = comp.slots["u1"]
    plan0, sens0, status0 = copy.deepcopy(slot.plan), copy.deepcopy(slot.sensors), slot.status
    tr = {"status": "needs_topology", "reason": "r", "steps": [], "model": "m",
          "transcript_path": "x.json",
          "agent_pass": {"kept": "after_fix", "sensors_before_fix": {"passed": 2, "total": 7},
                         "sensors_after_fix": {"passed": 3, "total": 7},
                         "sensors_final": {"passed": 3, "total": 7}}}
    PU.apply_agent(slot, {}, tr)
    assert slot.plan == plan0 and slot.sensors == sens0 and slot.status == status0
    assert slot.placement["agent"]["kept"] == "after_fix"
    assert slot.placement["agent"]["sensors_final"]["passed"] == 3


def test_agent_routes_reject_bad_bodies():
    sys.path.insert(0, str(REPO))
    from apps.api import server
    c = server.app.test_client()
    assert c.post("/compose_plate/agent", json={}).status_code == 400
    assert c.post("/compose_plate/agent", json={"mode": "x"}).status_code == 400
    assert c.post("/compose_plate/agent", json={"mode": "replay"}).status_code == 400
    assert c.post("/compose_plate/agent/recordings", json={}).status_code == 400
    rec = C.to_record(make_composed(("generated",)))
    r = c.post("/compose_plate/agent", json={"mode": "replay", "record": rec, "unit_id": "nope"})
    assert r.status_code == 400 and "unknown unit" in r.get_json()["error"]


# -- agent start (2026-11-26, dev/rules) -------------------------------------------------

def test_agent_starts_from_the_plan_after_fix_placement(plate):
    """The agent pass of a slot starts from the plan the slot shows after Fix placement (label-swap tier
    and hall cleanup included), never from an older fix: replaying agent_inputs' start steps gives
    the slot's plan and its check counts."""
    from packages.floorplan_core import graph_tools as G
    S, rec = plate
    comp = C.from_record(copy.deepcopy(rec))
    comp, _ = PU.place_units(comp, workers=1)
    units = {str(u["id"]): u for u in comp.assembler["units"]}
    checked = 0
    for uid, slot in comp.slots.items():
        if uid not in units or slot.status not in (C.PLACED, C.GENERATED) or not (slot.plan or {}).get("rooms"):
            continue
        base, ap, start = PU.agent_inputs(units[uid], slot)
        st = G.run_steps(base, ap["start_steps"])
        assert st["stopped_at"] is None
        assert PU._same_geometry(PU._plan_sig(st["plan"]), PU._plan_sig(slot.plan)), uid
        assert st["sensors"]["summary"]["passed"] == slot.sensors["summary"]["passed"], uid
        if slot.status == C.PLACED:
            assert ap["start_steps"] == slot.placement["steps"]
        checked += 1
    assert checked >= 1
