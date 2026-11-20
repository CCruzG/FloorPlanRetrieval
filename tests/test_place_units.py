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
    # needs_model units keep their generated plan
    for uid, r in rows.items():
        if r["status"] == "needs_model":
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
