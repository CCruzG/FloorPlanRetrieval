"""Project file (2026-11-26): save, validate, replay check. The brain tests use small fake records;
the sample test opens tests/fixtures/project_sample_007.p44.json (a saved test-plate-007 project)."""
import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from packages.floor_plate_design import compose as C  # noqa: E402
from packages.floor_plate_design import project_file as PF  # noqa: E402

SAMPLE = REPO / "tests" / "fixtures" / "project_sample_007.p44.json"
SQ = [[0, 0], [9, 0], [9, 9], [0, 9]]
PLATE = {"name": "p", "boundary_m": SQ, "main_entrance_m": [4, 0], "edge_types": [], "north_deg": 0,
         "street_edges": [0], "mix": {"1B1b": 1}, "layout": "rows", "balcony": False}


def record(status="pending"):
    u = {"id": "u1", "type": "2B1b", "polygon": SQ, "entrance_point": [4.5, 0.0], "typed_edges": [], "area": 81.0}
    comp = C.new_composed({"units": [u]})
    comp.slots["u1"].status = status
    return C.to_record(comp)


def test_roundtrip_plate_only():
    d = PF.to_project(PLATE, None, {"storeys": 4}, {"1": {"text": "ok"}}, {}, app_commit="abc")
    assert d["schema"] == "p44-project" and d["version"] == 1 and d["app_commit"] == "abc" and d["saved_at"]
    out = PF.from_project(json.loads(json.dumps(d)))
    assert out["plate"]["boundary_m"] == SQ and out["record"] is None and out["building"] == {"storeys": 4}


def test_roundtrip_with_record_keeps_slots_exactly():
    rec = record("pending")
    d = json.loads(json.dumps(PF.to_project(PLATE, rec, None, {}, {})))
    out = PF.from_project(d)
    assert out["record"]["slots"] == rec["slots"]
    assert out["record"]["assembler"] == rec["assembler"]
    assert out["index"]["u1"]["status"] == "pending"
    assert PF.to_project(PLATE, out["record"], None, {}, {}, saved_at="x")["slots"] == d["slots"]


@pytest.mark.parametrize("mut,msg", [
    (lambda d: d.update(schema="other"), "not a project file"),
    (lambda d: d.update(version=2), "newer version"),
    (lambda d: d.update(version="1"), "valid version"),
    (lambda d: d["plate"].update(boundary_m=[[0, 0]]), "outline"),
    (lambda d: d["plate"].update(layout="spiral"), "layout"),
    (lambda d: d["slots"]["u1"].update(status="bogus"), "status"),
    (lambda d: d["slots"].update(u9=copy.deepcopy(d["slots"]["u1"])), "not in the assembler"),
])
def test_rejects(mut, msg):
    d = json.loads(json.dumps(PF.to_project(PLATE, record(), None, {}, {})))
    mut(d)
    with pytest.raises(PF.ProjectError, match=msg):
        PF.from_project(d)


def test_rejects_non_object():
    with pytest.raises(PF.ProjectError):
        PF.from_project([1, 2])


def test_check_summary_and_compare():
    s = {"summary": {"passed": 5, "total": 7, "gates_pass": False}, "failing": [{"sensor": "b"}, {"sensor": "a"}]}
    c = PF.check_summary(s)
    assert c == {"passed": 5, "total": 7, "gates_pass": False, "failing": ["a", "b"]}
    assert PF.compare_checks(c, dict(c))["same"]
    d = dict(c, passed=6)
    assert not PF.compare_checks(c, d)["same"]
    assert PF.check_summary(None) is None


def test_replay_skips_unplaced_slots():
    rec = record("pending")
    r = PF.replay_slot(rec["assembler"]["units"][0], rec["slots"]["u1"])
    assert r["status"] == "skipped"


def sample():
    if not SAMPLE.exists():
        pytest.skip("sample project missing")
    return json.loads(SAMPLE.read_text())


def test_sample_opens():
    d = sample()
    out = PF.from_project(d)
    assert out["plate"]["layout"] == "circulation_first"
    assert out["record"] and len(out["record"]["slots"]) >= 2
    assert any(i["n_steps"] for i in out["index"].values())


def test_sample_replay_same_and_older_version_detected():
    d = sample()
    out = PF.from_project(d)
    units = {u["id"]: u for u in out["record"]["assembler"]["units"]}
    placed = [uid for uid, s in out["record"]["slots"].items() if s["status"] in ("placed", "edited") and (s.get("placement") or {}).get("steps")]
    assert placed, "sample has no slot with placement steps"
    uid = placed[0]
    slot = out["record"]["slots"][uid]
    assert PF.replay_slot(units[uid], slot)["status"] == "same"
    edited = copy.deepcopy(slot)
    edited["sensors"]["summary"]["passed"] -= 1
    r = PF.replay_slot(units[uid], edited)
    assert r["status"] == "differs" and r["now"]["passed"] == r["saved"]["passed"] + 1
