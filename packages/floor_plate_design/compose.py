"""Plate composition record (ARCHITECTURE.md, "Plate composition"). Pure functions, no Flask.

A ComposedPlate holds the assembler output plus one Slot per unit. A slot records what
was asked of retrieval (requirements), what came back (candidates), which candidate was
used (chosen), the generated plan, the generator options, the sensor result and a status.

Units: assembler output is in plate metres. Slot plans are kept in app units (normalised,
1 unit = METRES_PER_UNIT metres), the units /retrieve and /generate use. to_export()
converts plan geometry to plate metres.

Status transitions: pending -> generated | failed; generated | failed | edited | placed -> edited;
generated | edited | placed -> placed (placement fixed by rule and search, place_units.py).
"""
from __future__ import annotations

import re
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

METRES_PER_UNIT = 18.0

PENDING, GENERATED, FAILED, EDITED, PLACED = "pending", "generated", "failed", "edited", "placed"
STATUSES = (PENDING, GENERATED, FAILED, EDITED, PLACED)
_ALLOWED = {
    PENDING: {GENERATED, FAILED},
    GENERATED: {EDITED, PLACED},
    FAILED: {EDITED},
    EDITED: {EDITED, PLACED},
    PLACED: {EDITED, PLACED},
}

# Generator options used for every unit in a first pass (the app defaults, with the
# source grid and node expansion on; step-0 core placement off; realiser "relative" from
# 2026-11-18, "grid" is the generator's own).
DEFAULT_OPTIONS = {
    "area_lift": True,
    "core_block": True,
    "core_placement": False,
    "expand_nodes": True,
    "source_grid": True,
    "realiser": "relative",
}
TOPN = 5
# Candidates generated per unit in the first pass (plan item 1c, 2026-11-24). The one that
# realises best is kept. A safety net: it hides generator defects, it does not fix them.
TRIAL_N = 3


@dataclass
class Slot:
    unit_id: str
    requirements: Dict[str, Any]
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    # {rank, mirror}; after a first pass also `reason` and `trials` (compose_unit). A drill-down
    # edit replaces it, so a user's choice carries no trials.
    chosen: Optional[Dict[str, Any]] = None
    plan: Optional[Dict[str, Any]] = None
    options: Dict[str, Any] = field(default_factory=dict)
    sensors: Optional[Dict[str, Any]] = None
    status: str = PENDING
    error: Optional[str] = None
    # Result of the last placement run (place_units.py): status placed | needs_model | error,
    # steps, sensors before and after, and, once placed, the pre-fix plan and sensors.
    placement: Optional[Dict[str, Any]] = None
    # Why a brief rule changed the requirements (rule 4: "balcony off: 4.0 m deep").
    brief_notes: List[str] = field(default_factory=list)
    # Rule 5 advice ("+9 m² above target: study?"). Does not change the requirements.
    brief_suggestion: Optional[str] = None


@dataclass
class ComposedPlate:
    assembler: Dict[str, Any]
    slots: Dict[str, Slot]
    options: Dict[str, Any]
    created: str


# ── requirements ─────────────────────────────────────────────────────────────

def type_counts(t: Any) -> tuple:
    """(bedrooms, bathrooms) from a unit type "<n>B<m>b" ("2B2b" -> (2, 2)); (1, 1) when it does not parse.
    Stage 2 rule 1 (2026-12-01)."""
    m = re.fullmatch(r"(\d+)B(\d+)b", str(t or ""))
    return (int(m.group(1)), int(m.group(2))) if m else (1, 1)


# Rule 4, balcony gate (stage 2, 2026-12-02). PROVISIONAL values, to be reviewed.
BALCONY_GATE_WIDTH_M = 2.4   # provisional: narrowest external stretch that can carry a balcony
BALCONY_DEPTH_M = 1.2        # provisional: balcony depth
BALCONY_ROOM_MIN_M = 3.0     # provisional: minimum room depth behind the balcony
BALCONY_MIN_UNIT_DEPTH_M = BALCONY_DEPTH_M + BALCONY_ROOM_MIN_M  # 4.2 m
_GATE_STEP_M = 0.1           # sample spacing along a facade


def _signed_area(poly) -> float:
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                     for i in range(len(poly)))


def _ray_depth(p, n, poly) -> float:
    """Distance from point p along unit vector n to the first polygon edge it meets (0 when none)."""
    best = None
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        den = n[0] * ey - n[1] * ex
        if abs(den) < 1e-12:
            continue
        wx, wy = a[0] - p[0], a[1] - p[1]
        t = (wx * ey - wy * ex) / den
        u = (wx * n[1] - wy * n[0]) / den
        if t > 1e-6 and -1e-9 <= u <= 1 + 1e-9 and (best is None or t < best):
            best = t
    return best or 0.0


def _external_runs(poly, typed_edges):
    """Runs of consecutive collinear external edges, as lists of (start, end) points."""
    ext = {int(e["edge_index"]) for e in typed_edges or [] if e.get("type") == "external"}
    n = len(poly)
    edges = [(poly[k], poly[(k + 1) % n]) if k in ext else None for k in range(n)]

    def cont(e1, e2):
        d1 = (e1[1][0] - e1[0][0], e1[1][1] - e1[0][1])
        d2 = (e2[1][0] - e2[0][0], e2[1][1] - e2[0][1])
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        return abs(cross) < 1e-6 * max(1.0, math.hypot(*d1) * math.hypot(*d2)) and d1[0] * d2[0] + d1[1] * d2[1] > 0

    # start at an edge that does not continue the previous one, so a run never wraps
    start = next((k for k in range(n) if edges[k] and not (edges[k - 1] and cont(edges[k - 1], edges[k]))), None)
    if start is None:
        return []
    runs, cur = [], []
    for j in range(n):
        e = edges[(start + j) % n]
        if e is None:
            if cur:
                runs.append(cur)
            cur = []
        elif cur and cont(cur[-1], e):
            cur.append(e)
        else:
            if cur:
                runs.append(cur)
            cur = [e]
    if cur:
        runs.append(cur)
    return runs


def balcony_best_depth(unit: Dict[str, Any]) -> float:
    """Best depth (m) a balcony stretch can reach on this unit: the largest D such that some stretch of an
    external facade, at least BALCONY_GATE_WIDTH_M wide, has unit depth >= D everywhere along it.
    Depth at a point = distance from the facade, inward and perpendicular, to where that ray leaves the
    unit polygon. Method: sampled. Each run of collinear external edges is cut into cells of
    _GATE_STEP_M (0.1 m); the depth is taken at each cell midpoint; a stretch is a window of
    consecutive cells covering the gate width, and its depth is the window minimum. Exact for
    orthogonal units when step edges sit on the 0.1 m grid, and within 0.1 m of the width otherwise.
    Returns 0.0 when the unit has no external stretch that wide."""
    poly = [tuple(map(float, q[:2])) for q in unit.get("polygon") or []]
    if len(poly) < 3:
        return 0.0
    sign = 1.0 if _signed_area(poly) > 0 else -1.0
    need = int(math.ceil(BALCONY_GATE_WIDTH_M / _GATE_STEP_M - 1e-9))
    best = 0.0
    for run in _external_runs(poly, unit.get("typed_edges")):
        depths = []
        for a, b in run:
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length < 1e-9:
                continue
            d = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
            nrm = (-d[1] * sign, d[0] * sign)  # inward: left of a CCW ring, right of a CW ring
            cells = max(1, int(round(length / _GATE_STEP_M)))
            for c in range(cells):
                t = (c + 0.5) * length / cells
                depths.append(_ray_depth((a[0] + d[0] * t, a[1] + d[1] * t), nrm, poly))
        for i in range(0, len(depths) - need + 1):
            best = max(best, min(depths[i:i + need]))
    return best


def brief_for(unit: Dict[str, Any], balcony: bool = False) -> tuple:
    """(requirements, brief_notes) for an assembled unit.
    Rule 1: bedrooms and bathrooms from the type ("2B2b" -> 2 and 2).
    Rule 2 (2026-12-02): balcony from the plate setting; study, storage and dining False
    (the key names `_req_to_room_desc` reads; a missing key and False give the same descriptor).
    Rule 4 (2026-12-02): when the plate balcony is on, turn the slot's balcony off unless an external
    stretch at least BALCONY_GATE_WIDTH_M wide is at least BALCONY_MIN_UNIT_DEPTH_M deep everywhere
    (see balcony_best_depth); the reason goes in the notes. A unit with no polygon is not gated."""
    bedrooms, bathrooms = type_counts(unit.get("type"))
    req = {"bedrooms": bedrooms, "bathrooms": bathrooms, "balcony": bool(balcony),
           "study": False, "storage": False, "dining": False}
    notes: List[str] = []
    if balcony and unit.get("polygon"):
        best = balcony_best_depth(unit)
        if best < BALCONY_MIN_UNIT_DEPTH_M - 1e-6:
            req["balcony"] = False
            notes.append(f"balcony off: {math.floor(best * 10 + 1e-9) / 10:.1f} m deep")
    return req, notes


# Rule 5, spare-area suggestion (stage 2, 2026-12-02). PROVISIONAL values, to be reviewed.
SPARE_STUDY_M2 = 8.0    # provisional: excess over target area at or above this suggests a study
SPARE_STORAGE_M2 = 3.0  # provisional: excess at or above this (and below the study value) suggests storage


def spare_area_suggestion(unit: Dict[str, Any]) -> Optional[str]:
    """Advice only. Excess = unit area minus the assembler's target area for its type
    (`assembler.PARAMS["types"][type]["target_area"]`). Area = the unit's `area` field, else the polygon
    area. Excess >= SPARE_STUDY_M2: "+N m² above target: study?"; >= SPARE_STORAGE_M2: "... storage?";
    else, an unknown type or an unknown area: None. N is the excess rounded to the nearest m²."""
    from packages.floor_plate_design.assembler import PARAMS
    spec = PARAMS["types"].get(str(unit.get("type") or ""))
    if not spec:
        return None
    area = unit.get("area")
    if area is None:
        poly = unit.get("polygon") or []
        if len(poly) < 3:
            return None
        area = abs(_signed_area([tuple(map(float, q[:2])) for q in poly]))
    excess = float(area) - float(spec["target_area"])
    if excess >= SPARE_STUDY_M2 - 1e-9:
        use = "study"
    elif excess >= SPARE_STORAGE_M2 - 1e-9:
        use = "storage"
    else:
        return None
    return f"+{int(math.floor(excess + 0.5))} m\u00b2 above target: {use}?"


def requirements_for(unit: Dict[str, Any], balcony: bool = False) -> Dict[str, Any]:
    """Retrieval requirements for an assembled unit (rules 1, 2 and 4 of stage 2; see brief_for)."""
    return brief_for(unit, balcony)[0]


# ── slots ────────────────────────────────────────────────────────────────────

def new_slot(unit: Dict[str, Any], balcony: bool = False) -> Slot:
    req, notes = brief_for(unit, balcony)
    return Slot(unit_id=str(unit["id"]), requirements=req, brief_notes=notes,
                brief_suggestion=spare_area_suggestion(unit))


_EDIT_FLAGS = ("balcony", "study", "storage", "dining")
_GATE_OFF = "balcony off: "
_GATE_ON_PRE = "balcony on by edit (gate: "


def apply_brief_edit(slot: Slot, edits: Dict[str, Any]) -> Slot:
    """Stage 2 rule 3: a per-unit brief edit. Merges `edits` (bedrooms, bathrooms, balcony, study,
    storage, dining) into slot.requirements; other slots are untouched. Keeps the rule 4 gate note
    honest, from the note text alone: balcony on while the note reads "balcony off: 4.0 m deep"
    gives "balcony on by edit (gate: 4.0 m deep)"; balcony off again restores the first form.
    Does not change the slot status (mark_edited, or the browser write-back, does that)."""
    req = dict(slot.requirements or {})
    for k in ("bedrooms", "bathrooms"):
        if k in edits and edits[k] is not None:
            req[k] = int(edits[k])
    for k in _EDIT_FLAGS:
        if k in edits and edits[k] is not None:
            req[k] = bool(edits[k])
    slot.requirements = req
    on = bool(req.get("balcony"))
    notes = []
    for n in slot.brief_notes:
        if on and n.startswith(_GATE_OFF):
            n = f"{_GATE_ON_PRE}{n[len(_GATE_OFF):]})"
        elif not on and n.startswith(_GATE_ON_PRE) and n.endswith(")"):
            n = f"{_GATE_OFF}{n[len(_GATE_ON_PRE):-1]}"
        notes.append(n)
    slot.brief_notes = notes
    return slot


def _move(slot: Slot, status: str) -> None:
    if status not in _ALLOWED.get(slot.status, set()):
        raise ValueError(f"slot {slot.unit_id}: cannot go from {slot.status} to {status}")
    slot.status = status


def sensors_record(sensors: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Summary and failing checks of a run_sensors result."""
    if not isinstance(sensors, dict):
        return None
    checks = sensors.get("checks")
    failing = [c for c in checks if isinstance(c, dict) and not c.get("ok") and not c.get("skipped")] \
        if isinstance(checks, list) else []
    return {"summary": sensors.get("summary") or {}, "failing": failing}


def hard_fail(sensors: Optional[Dict[str, Any]]) -> bool:
    """True when a hard sensor fails (summary.gates_pass false)."""
    s = (sensors or {}).get("summary") or {}
    return s.get("gates_pass") is False


def candidate_record(plan: Dict[str, Any], rank: int) -> Dict[str, Any]:
    """One retrieved plan as a candidate. `plan` is the server plan (kept for the result cards)."""
    ret = plan.get("retrieval") or {}
    pid = plan.get("id")
    if pid is None:
        pid = ret.get("source_id")
    return {"plan_id": pid, "rank": rank, "dist": ret.get("dist"), "plan": plan}


def tag_source_types(rooms: List[Dict[str, Any]], source_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Copy `source_type` (the numeric colour key) from the retrieved plan onto generated
    rooms by id; node ids ("r_2/primary") take their source room's type."""
    by_id = {str(r.get("id")): r.get("source_type", r.get("type")) for r in source_plan.get("rooms", [])}
    out = []
    for rm in rooms:
        rid = str(rm.get("id"))
        st = by_id.get(rid, by_id.get(rid.split("/")[0], rm.get("type")))
        out.append({**rm, "source_type": st})
    return out


def plan_record(generated: Dict[str, Any], source_plan: Dict[str, Any]) -> Dict[str, Any]:
    """The part of a generate result a slot keeps (app units)."""
    return {
        "rooms": tag_source_types(generated.get("rooms", []), source_plan),
        "edges": generated.get("edges", []),
        "node_pos": generated.get("node_pos", {}),
        "doors": generated.get("doors", []),
        "door_syms": generated.get("door_syms", []),
        "windows": generated.get("windows", []),
        "frame": generated.get("frame"),
        "room_edges": generated.get("room_edges", {}),
        "feasible": generated.get("feasible"),
        "report": generated.get("report", {}),
    }


def mark_generated(slot: Slot, candidates, chosen, plan, options, sensors) -> Slot:
    _move(slot, GENERATED)
    slot.candidates, slot.chosen, slot.plan = list(candidates), dict(chosen), plan
    slot.options, slot.sensors, slot.error = dict(options), sensors_record(sensors), None
    return slot


def mark_failed(slot: Slot, error: str, candidates=None) -> Slot:
    _move(slot, FAILED)
    slot.error = str(error)
    if candidates is not None:
        slot.candidates = list(candidates)
    return slot


def mark_edited(slot: Slot, chosen, plan, options, sensors, candidates=None) -> Slot:
    """Drill-down result written back to the slot."""
    _move(slot, EDITED)
    slot.chosen, slot.plan = dict(chosen), plan
    slot.options, slot.sensors, slot.error = dict(options), sensors_record(sensors), None
    if candidates is not None:
        slot.candidates = list(candidates)
    return slot


# ── composition ──────────────────────────────────────────────────────────────

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_composed(assembler: Dict[str, Any], options: Optional[Dict[str, Any]] = None,
                 created: Optional[str] = None, balcony: bool = False,
                 brief_edits: Optional[Dict[str, Dict[str, Any]]] = None) -> ComposedPlate:
    """`balcony` goes to every slot's requirements and is kept in `options["balcony"]` so the
    record carries it. compose_unit passes `options` to the generator, so the key is dropped
    there (generator options and requirements stay separate).
    `brief_edits` ({unit_id: flags}) are per-unit edits made before any slot existed (stage 2 rule 3).
    Each goes through apply_brief_edit on its own slot; ids with no unit are ignored. The slot stays pending."""
    opts = {**DEFAULT_OPTIONS, **(options or {}), "balcony": bool(balcony)}
    slots = {str(u["id"]): new_slot(u, balcony) for u in assembler.get("units", [])}
    for uid, edits in (brief_edits or {}).items():
        if str(uid) in slots:
            apply_brief_edit(slots[str(uid)], edits)
    return ComposedPlate(assembler=assembler, slots=slots, options=opts, created=created or now_iso())


def realised_score(sensors: Optional[Dict[str, Any]]) -> tuple:
    """(gates_pass, sensors passed) of a run_sensors result or sensors_record; higher is better.
    No sensor result scores below any result. Ties go to the lower rank (best_trial)."""
    s = (sensors or {}).get("summary") if isinstance(sensors, dict) else None
    if not s:
        return (False, -1)
    return (s.get("gates_pass") is True, int(s.get("passed") or 0))


def _perfect(sensors: Optional[Dict[str, Any]]) -> bool:
    s = (sensors or {}).get("summary") or {}
    return bool(s.get("gates_pass")) and bool(s.get("total")) and s.get("passed") == s.get("total")


def best_trial(trials: List[tuple]) -> tuple:
    """Best of [(rank, source, generated)]: gates_pass, then sensors passed, then rank."""
    return max(trials, key=lambda t: (*realised_score(t[2].get("sensors")), -t[0]))


def _trial_record(rank: int, plan_id: Any, gen: Optional[Dict[str, Any]], error: Optional[str] = None):
    rec = sensors_record((gen or {}).get("sensors")) or {}
    s = rec.get("summary") or {}
    return {"rank": rank, "plan_id": plan_id, "gates_pass": s.get("gates_pass"),
            "passed": s.get("passed"), "total": s.get("total"),
            "failing": [c.get("sensor") for c in rec.get("failing") or []], "error": error}


def _choice_reason(rank: int, trials: List[Dict[str, Any]]) -> str:
    """One line: why this rank was kept."""
    t = {x["rank"]: x for x in trials}
    if len(trials) == 1 and not t[rank]["error"]:
        return f"rank {rank}: passes every sensor" if t[rank]["total"] and t[rank]["passed"] == t[rank]["total"] \
            else f"rank {rank}: only candidate"

    def say(x):
        if x["error"]:
            return f"rank {x['rank']} failed"
        hard = "" if x["gates_pass"] else ", hard fail"
        return f"rank {x['rank']} {x['passed']}/{x['total']}{hard}"
    others = "; ".join(say(x) for x in trials if x["rank"] != rank)
    return f"{say(t[rank])}, over {others}"


def compose_unit(unit: Dict[str, Any], slot: Slot, options: Dict[str, Any],
                 retrieve: Callable[..., List[Dict[str, Any]]],
                 generate: Callable[..., Dict[str, Any]]) -> Slot:
    """Fill one slot. retrieve(boundary, entrance, typed_edges, requirements, topn) -> plans;
    generate(fp, boundary, entrance, typed_edges, requirements, options) -> dict with
    rooms, edges, node_pos, room_edges, feasible, report, sensors. Both work in app units.
    The top TRIAL_N candidates are generated and the one that realises best is kept (best_trial);
    generation stops at a candidate that passes every sensor, which no later rank can beat.
    `chosen` records the rank, the reason and every trial. A candidate that raises is recorded and
    skipped; the slot fails when all of them raise. No exception is re-raised."""
    k = METRES_PER_UNIT
    boundary = [[x / k, y / k] for x, y in unit["polygon"]]
    ent = unit.get("entrance_point")
    entrance = [ent[0] / k, ent[1] / k] if ent else None
    typed = unit.get("typed_edges") or []
    cands: List[Dict[str, Any]] = []
    try:
        plans = retrieve(boundary, entrance, typed, slot.requirements, TOPN)
        if not plans:
            raise ValueError("retrieval returned no plans")
        cands = [candidate_record(p, i + 1) for i, p in enumerate(plans)]
        trials, records, first_error = [], [], None
        for c in cands[:TRIAL_N]:
            rank, source = c["rank"], c["plan"]
            try:
                gen = generate(source, boundary, entrance, typed, slot.requirements, options)
            except Exception as exc:  # one candidate failing must not stop the others
                first_error = first_error or exc
                records.append(_trial_record(rank, c["plan_id"], None, str(exc) or type(exc).__name__))
                continue
            trials.append((rank, source, gen))
            records.append(_trial_record(rank, c["plan_id"], gen))
            if _perfect(gen.get("sensors")):
                break
        if not trials:
            raise first_error
        rank, source, gen = best_trial(trials)
        chosen = {"rank": rank, "mirror": False, "reason": _choice_reason(rank, records), "trials": records}
        mark_generated(slot, cands, chosen, plan_record(gen, source), options, gen.get("sensors"))
    except Exception as exc:  # one unit failing must not stop the others
        mark_failed(slot, str(exc) or type(exc).__name__, cands or None)
    return slot


def compose_plate(assembler: Dict[str, Any], retrieve, generate,
                  options: Optional[Dict[str, Any]] = None, balcony: bool = False,
                  brief_edits: Optional[Dict[str, Dict[str, Any]]] = None) -> ComposedPlate:
    composed = new_composed(assembler, options, balcony=balcony, brief_edits=brief_edits)
    gen_opts = {k: v for k, v in composed.options.items() if k != "balcony"}
    for u in assembler.get("units", []):
        compose_unit(u, composed.slots[str(u["id"])], gen_opts, retrieve, generate)
    return composed


# ── serialisation ────────────────────────────────────────────────────────────

def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if hasattr(v, "item"):  # numpy scalar
        return _jsonable(v.item())
    if hasattr(v, "tolist"):
        return _jsonable(v.tolist())
    return str(v)


def _m(pt) -> List[float]:
    return [pt[0] * METRES_PER_UNIT, pt[1] * METRES_PER_UNIT]


def slot_to_dict(slot: Slot, full: bool = True) -> Dict[str, Any]:
    """Slot as a JSON-safe dict in app units. full=True keeps the candidates' plans."""
    d = {
        "unit_id": slot.unit_id, "requirements": slot.requirements,
        "candidates": [c if full else {k: v for k, v in c.items() if k != "plan"} for c in slot.candidates],
        "chosen": slot.chosen, "plan": slot.plan, "options": slot.options,
        "sensors": slot.sensors, "status": slot.status, "error": slot.error,
        "placement": slot.placement, "brief_notes": list(slot.brief_notes),
        "brief_suggestion": slot.brief_suggestion,
    }
    return _jsonable(d)


def to_record(composed: ComposedPlate) -> Dict[str, Any]:
    """The record sent to the browser (app units, candidates carry their plans)."""
    return _jsonable({
        "assembler": composed.assembler, "options": composed.options, "created": composed.created,
        "slots": {uid: slot_to_dict(s, True) for uid, s in composed.slots.items()},
    })


def from_record(rec: Dict[str, Any]) -> ComposedPlate:
    """Rebuild a ComposedPlate from to_record() output (the browser sends it back, edited)."""
    slots = {}
    for uid, d in (rec.get("slots") or {}).items():
        status = d.get("status", PENDING)
        if status not in STATUSES:
            raise ValueError(f"slot {uid}: unknown status {status!r}")
        slots[str(uid)] = Slot(
            unit_id=str(d.get("unit_id", uid)), requirements=d.get("requirements") or {},
            candidates=list(d.get("candidates") or []), chosen=d.get("chosen"), plan=d.get("plan"),
            options=d.get("options") or {}, sensors=d.get("sensors"), status=status, error=d.get("error"),
            placement=d.get("placement"), brief_notes=list(d.get("brief_notes") or []),
            brief_suggestion=d.get("brief_suggestion"))
    return ComposedPlate(assembler=rec.get("assembler") or {}, slots=slots,
                         options=rec.get("options") or {}, created=rec.get("created") or now_iso())


def _plan_export(plan: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not plan:
        return None
    return {
        "rooms": [{
            "id": r.get("id"), "label": r.get("label"), "type": r.get("type"),
            "source_type": r.get("source_type"),
            "polygon_m": [_m(p) for p in r.get("polygon", [])],
        } for r in plan.get("rooms", [])],
        "edges": plan.get("edges", []),
        "node_pos_m": {k: _m(v) for k, v in (plan.get("node_pos") or {}).items()
                       if isinstance(v, (list, tuple)) and len(v) >= 2},
        "doors_m": [{**{k: d.get(k) for k in ("u", "v", "kind", "width_mm", "segment_mm")},
                     "centre": _m(d["centre"]), "wall": [_m(q) for q in d.get("wall", [])]}
                    for d in plan.get("doors", []) if d.get("centre")],
        "windows_m": [{**{k: w.get(k) for k in ("room", "edge_index", "width_mm", "sill_mm", "head_mm", "kind")},
                       "centre": _m(w["centre"]), "wall": [_m(q) for q in w.get("wall", [])]}
                      for w in plan.get("windows", []) if w.get("centre")],
        "feasible": plan.get("feasible"),
        "report": plan.get("report", {}),
    }


def _placement_export(pl: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The placement record without the pre-fix plan (a plan in app units)."""
    return {k: v for k, v in pl.items() if k != "pre_plan"} if pl else None


def to_export(composed: ComposedPlate) -> Dict[str, Any]:
    """JSON-safe export. Room polygons and node positions are in plate metres
    (normalised x METRES_PER_UNIT). Candidates keep plan id, rank and distance only."""
    slots = {}
    for uid, s in composed.slots.items():
        slots[uid] = {
            "unit_id": s.unit_id, "requirements": s.requirements,
            "candidates": [{k: c.get(k) for k in ("plan_id", "rank", "dist")} for c in s.candidates],
            "chosen": s.chosen, "plan": _plan_export(s.plan), "options": s.options,
            "sensors": s.sensors, "status": s.status, "error": s.error,
            "placement": _placement_export(s.placement),
        }
    return _jsonable({
        "created": composed.created, "options": composed.options,
        "plate": composed.assembler, "slots": slots,
        "units": "metres (plate frame, y down)",
    })
