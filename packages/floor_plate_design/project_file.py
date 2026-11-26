"""Project file (2026-11-26). Pure functions, no Flask, no file access.

A project is one floor plate and everything derived from it, saved as one JSON file
(`<plate name>-<YYYY-MM-DD-HHMM>.p44.json`). Layout of the file (version 1):

  schema "p44-project", version 1, app_commit, saved_at
  plate      outline (boundary_m, plate metres, y down), main_entrance_m, edge_types, north_deg,
             street_edges, mix, layout (rows | circulation_first), balcony, realiser, name, notes, plate_id
  building   storeys, floor_to_floor_m, max_height_m (settings only; the 3D building is rebuilt on demand)
  steps      the chip text of the four plate steps (not 4: the building is not saved)
  assembler  the assembler result (units, corridors, cores, metrics); null for a plate that was not assembled
  slots      per unit, compose.slot_to_dict: requirements, candidates (with plans), chosen, plan,
             options, sensors, status, error, placement (steps, sensors before and after, agent info).
             The base inputs of a replay are rebuilt from the unit (assembler) and the slot
             (place_units.base_inputs_for_slot), so they are not stored twice.
  index      per unit, a readable summary: status, plan_id, rank, n_steps, step names, check
             (passed, total, gates_pass, failing sensor names), agent (status, kept, recording)
  agent_runs per unit, the last agent run as the browser got it (diagnosis, steps with why, checks)
  options    the composed record's options (realiser, generator flags, main entrance, storeys)
  created    the composed record's creation stamp

Renders and images are left out. `from_project` validates and returns the pieces; `replay_slot`
rebuilds a slot's result from its steps and `compare_checks` says whether the check summary
still matches the saved one.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from . import compose as C

SCHEMA = "p44-project"
VERSION = 1
LAYOUTS = ("rows", "circulation_first")


class ProjectError(ValueError):
    """The file cannot be opened; the message is shown to the user."""


# -- summaries ---------------------------------------------------------------------------

def check_summary(sensors: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Check summary of a slot's `sensors` record ({summary, failing}) or of a graph_tools
    summary ({passed, total, gates_pass, failing: [{sensor}]}): passed, total, gates_pass and
    the sorted names of the failing sensors. None when there are no sensors."""
    if not isinstance(sensors, dict):
        return None
    s = sensors.get("summary") if isinstance(sensors.get("summary"), dict) else sensors
    if "passed" not in s and "total" not in s:
        return None
    names = sorted({str(f.get("sensor")) for f in (sensors.get("failing") or []) if isinstance(f, dict)})
    return {"passed": s.get("passed"), "total": s.get("total"), "gates_pass": s.get("gates_pass"),
            "failing": names}


def compare_checks(saved: Optional[Dict[str, Any]], now: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """-> {same, saved, now}. Both are check_summary results (or None)."""
    return {"same": saved == now, "saved": saved, "now": now}


def _slot_index(slot: Dict[str, Any]) -> Dict[str, Any]:
    pl = slot.get("placement") or {}
    steps = pl.get("steps") or []
    chosen = slot.get("chosen") or {}
    rank = chosen.get("rank")
    cand = next((c for c in slot.get("candidates") or [] if c.get("rank") == rank), None) or {}
    ag = pl.get("agent") or None
    tp = (ag or {}).get("transcript_path")
    return {
        "status": slot.get("status"),
        "plan_id": cand.get("plan_id", cand.get("id", (cand.get("plan") or {}).get("id"))),
        "rank": rank,
        "n_steps": len(steps),
        "steps": [str((s or {}).get("tool")) for s in steps],
        "check": check_summary(slot.get("sensors")),
        "agent": ({"status": ag.get("status"), "kept": ag.get("kept"), "recording": os.path.basename(tp) if tp else None,
                   "n_steps": ag.get("n_steps")} if ag else None),
    }


# -- save --------------------------------------------------------------------------------

def to_project(plate: Dict[str, Any], record: Optional[Dict[str, Any]] = None,
               building: Optional[Dict[str, Any]] = None, steps: Optional[Dict[str, Any]] = None,
               agent_runs: Optional[Dict[str, Any]] = None, app_commit: str = "",
               saved_at: Optional[str] = None) -> Dict[str, Any]:
    """Project dict from the plate fields, the composed record (or None), the building settings,
    the step chips and the agent runs. The record is JSON-sanitised (compose._jsonable)."""
    rec = record if isinstance(record, dict) else None
    slots = {}
    if rec:
        slots = {str(uid): s for uid, s in (rec.get("slots") or {}).items()}
    out = {
        "schema": SCHEMA, "version": VERSION, "app_commit": app_commit or "",
        "saved_at": saved_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "plate": dict(plate or {}),
        "building": dict(building or {}),
        "steps": dict(steps or {}),
        "assembler": (rec or {}).get("assembler") if rec else (plate or {}).get("assembler"),
        "options": (rec or {}).get("options") or {},
        "created": (rec or {}).get("created"),
        "slots": slots,
        "index": {uid: _slot_index(s) for uid, s in slots.items()},
        "agent_runs": dict(agent_runs or {}),
    }
    out["plate"].pop("assembler", None)
    return C._jsonable(out)


# -- open --------------------------------------------------------------------------------

def from_project(data: Any) -> Dict[str, Any]:
    """Validate a project dict. -> {plate, building, steps, record (or None), agent_runs, index,
    app_commit, saved_at, version}. `record` is the composed record to send back to the routes.
    Raises ProjectError with a message for the user."""
    if not isinstance(data, dict):
        raise ProjectError("this is not a project file (the content is not a JSON object)")
    if data.get("schema") != SCHEMA:
        raise ProjectError(f"this is not a project file (schema is {data.get('schema')!r}, expected {SCHEMA!r})")
    v = data.get("version")
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ProjectError(f"the project file has no valid version ({v!r})")
    if v > VERSION:
        raise ProjectError(f"this project was saved by a newer version of the app (file version {v}, "
                           f"this app opens up to version {VERSION}); update the app to open it")
    plate = data.get("plate")
    if not isinstance(plate, dict):
        raise ProjectError("the project file has no plate")
    b = plate.get("boundary_m")
    if (not isinstance(b, list) or len(b) < 3
            or not all(isinstance(p, (list, tuple)) and len(p) == 2
                       and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in p) for p in b)):
        raise ProjectError("the plate outline is missing or not a list of at least three [x, y] points")
    if plate.get("layout") is not None and plate["layout"] not in LAYOUTS:
        raise ProjectError(f"unknown plate layout {plate['layout']!r}")
    asm = data.get("assembler")
    slots = data.get("slots") or {}
    if not isinstance(slots, dict):
        raise ProjectError("slots must be an object")
    record = None
    if asm is not None:
        if not isinstance(asm, dict) or not isinstance(asm.get("units"), list):
            raise ProjectError("the assembler result is damaged (no unit list)")
        ids = {str(u.get("id")) for u in asm["units"] if isinstance(u, dict)}
        extra = sorted(set(slots) - ids)
        if extra:
            raise ProjectError(f"slots for units that are not in the assembler result: {', '.join(extra)}")
        for uid, s in slots.items():
            if not isinstance(s, dict) or s.get("status") not in C.STATUSES:
                raise ProjectError(f"slot {uid}: unknown or missing status")
        record = {"assembler": asm, "options": data.get("options") or {}, "created": data.get("created"),
                  "slots": slots} if slots else None
        if record:
            try:
                C.from_record(record)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ProjectError(f"the composed record is damaged: {exc}") from exc
    elif slots:
        raise ProjectError("the project has slots but no assembler result")
    return {"plate": plate, "assembler": asm, "building": data.get("building") or {},
            "steps": data.get("steps") or {}, "record": record,
            "agent_runs": data.get("agent_runs") or {}, "index": data.get("index") or {},
            "app_commit": data.get("app_commit"), "saved_at": data.get("saved_at"), "version": v}


# -- replay ------------------------------------------------------------------------------

def replay_slot(unit: Dict[str, Any], slot_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild one slot's result from its steps and compare its check summary with the saved one.
    -> {status: same | differs | skipped, reason?, saved, now}. Placed slots replay the steps of
    their placement (the agent's steps without the access guard, as place_units.apply_agent does);
    an edited slot replays from the state place_units.start_for_slot can rebuild; generated slots
    and edits that cannot be rebuilt are skipped. Imports the placement modules on first use."""
    from packages.floorplan_core import graph_tools as G
    from . import place_units as PU
    slot = C.from_record({"slots": {slot_dict.get("unit_id", "?"): slot_dict}}).slots[slot_dict.get("unit_id", "?")]
    saved = check_summary(slot.sensors)
    if slot.status in (C.PENDING, C.FAILED) or not slot.plan:
        return {"status": "skipped", "reason": "no plan", "saved": saved, "now": None}
    try:
        pl = slot.placement or {}
        if slot.status == C.PLACED and PU._wrote_plan(pl) and pl.get("steps"):
            base = PU.base_inputs_for_slot(unit, slot)
            swap = (pl.get("start") or {}).get("swap")
            if swap:
                base = {**base, "swap": list(swap)}
            steps = [dict(s) for s in pl["steps"]]
            guard = (pl.get("agent") or {}).get("kept") != "agent"
        elif slot.status == C.EDITED:
            base, steps, start = PU.start_for_slot(unit, slot)
            if not start.get("carried", True) or not steps:
                return {"status": "skipped", "reason": "edit without steps", "saved": saved, "now": None}
            guard = True
        else:
            return {"status": "skipped", "reason": "no steps to replay", "saved": saved, "now": None}
        out = G.run_steps(base, steps, access_guard=guard)
    except Exception as exc:  # noqa: BLE001 - a replay that cannot run is a difference, not a crash
        return {"status": "differs", "reason": f"replay failed: {exc}", "saved": saved, "now": None}
    if out["stopped_at"] is not None:
        return {"status": "differs", "reason": f"step {out['stopped_at'] + 1} is rejected now", "saved": saved, "now": None}
    now = check_summary({"summary": out["sensors"]["summary"],
                         "failing": [c for c in out["sensors"]["checks"] if not c.get("ok") and not c.get("skipped")]})
    cmp = compare_checks(saved, now)
    return {"status": "same" if cmp["same"] else "differs", "saved": saved, "now": now}
