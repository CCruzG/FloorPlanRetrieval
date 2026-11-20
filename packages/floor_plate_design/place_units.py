"""Placement for all units of a composed plate (ARCHITECTURE.md, "Placement for all units").

Brain, pure: no Flask, no model call. `place_units(composed, runner)` builds the agent base
inputs of each generated slot, runs `runner(job)` per unit (serial or in a process pool),
and writes each result into its slot. The default runner, `run_unit`, is the rule and the
search of the placement agent (`placement_agent.run_no_model`); a slot whose search does not
pass keeps its plan and records `needs_model`.

Slot after a run (slot.placement): {status: placed | needs_model | error, agent_status, reason,
steps, n_rule_steps, sensors_before, sensors_after, search, error}; a placed slot also keeps
`pre_plan` and `pre_sensors` (the plan and sensors before the fix). Timing is not stored in the
record, so serial and parallel runs give the same record; it is in the report.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Dict, List, Optional

from . import compose as C

# Limits per unit. The candidate count ends a search, not the clock, so a result does not
# depend on machine load; the time budget is a guard only.
MAX_CANDIDATES = 40
TIME_BUDGET_S = 60.0
MAX_DEPTH = 2
LIMITS = {"max_candidates": MAX_CANDIDATES, "time_budget_s": TIME_BUDGET_S, "max_depth": MAX_DEPTH}

PLACED, NEEDS_MODEL, ERROR = "placed", "needs_model", "error"
GENERATOR_KEYS = ("area_lift", "core_block", "expand_nodes", "source_grid")


# -- inputs ---------------------------------------------------------------------------

def base_inputs_for_slot(unit: Dict[str, Any], slot: C.Slot) -> Dict[str, Any]:
    """Agent base inputs of one slot, as server._graph_base_inputs builds them for a request:
    chosen candidate plan, unit polygon and entrance in app units, typed edges, requirements,
    generator options. Raises ValueError when the slot cannot be placed."""
    k = C.METRES_PER_UNIT
    if slot.status in (C.PENDING, C.FAILED) or not slot.plan:
        raise ValueError(f"slot {slot.unit_id} has no generated plan")
    if (slot.options or {}).get("realiser", "relative") != "relative":
        raise ValueError("placement runs on the relative realiser")
    rank = int((slot.chosen or {}).get("rank") or 1)
    cand = next((c for c in slot.candidates if c.get("rank") == rank), None)
    fp = (cand or {}).get("plan")
    if not isinstance(fp, dict) or not fp.get("rooms"):
        raise ValueError(f"slot {slot.unit_id}: the chosen candidate (rank {rank}) has no plan")
    ent = unit.get("entrance_point")
    if not ent:
        raise ValueError(f"unit {slot.unit_id} has no entrance")
    opts = slot.options or {}
    return {
        "fp": fp,
        "boundary": [[x / k, y / k] for x, y in unit["polygon"]],
        "entrance_point": [ent[0] / k, ent[1] / k],
        "typed_edges": unit.get("typed_edges") or [],
        "requirements": slot.requirements,
        "swap": None, "mm_per_unit": None,
        "area_lift": opts.get("area_lift", True), "core_block": opts.get("core_block", True),
        "connections": None, "precedence": None, "node_pos": None, "t_override": None,
        "expand_nodes": opts.get("expand_nodes"),
        "source_grid": opts.get("source_grid") or False,
    }


# -- the per-unit runner (rule and search, no model) -----------------------------------

def run_unit(job: Dict[str, Any]) -> Dict[str, Any]:
    """job = {unit_id, base_inputs, limits}. -> result dict (JSON-safe). Runs in a worker."""
    from packages.floorplan_core import placement_agent as PA
    tr, S = PA.run_no_model(job["base_inputs"], case=job["unit_id"],
                            search_opts=job.get("limits") or LIMITS)
    st = tr["status"]
    state = S.state
    plan = dict(state["plan"])
    report = dict(plan.get("report") or {})
    report["connections_applied"] = state["connections_applied"]
    report["realiser"] = "relative"
    plan["report"] = report
    plan["room_edges"] = state["room_edges"]
    sr = tr.get("search") or {}
    reason = tr.get("reason")
    if st == "solved_by_search":  # the transcript reason carries the wall time; the record must not
        reason = f"search: {sr.get('evaluated')} states, {len(tr['steps']) - len(((tr.get('rule') or {}).get('steps')) or [])} search step(s)"
    return C._jsonable({
        "status": PLACED if st in ("no_handover", "solved_by_search") else NEEDS_MODEL,
        "agent_status": st, "reason": reason,
        "steps": tr["steps"], "n_rule_steps": tr["n_rule_steps"],
        "sensors_before": (tr.get("rule") or {}).get("sensors_before") or PA._summary(state["sensors"]),
        "sensors_after": tr["final_sensors"],
        "search": {"evaluated": sr.get("evaluated"), "exhausted": sr.get("exhausted")} if sr else None,
        "plan": plan, "sensors": state["sensors"],
    })


def warm_worker() -> None:
    """Pool initializer: import the placement modules once per worker."""
    from packages.floorplan_core import (graph_tools, placement_agent,  # noqa: F401
                                         placement_search, topo_sensors)


# -- writing a result into a slot -------------------------------------------------------

def apply_result(slot: C.Slot, result: Dict[str, Any]) -> C.Slot:
    """Write one runner result into the slot (see module doc)."""
    if result.get("error"):
        slot.placement = {"status": ERROR, "error": result["error"]}
        return slot
    rec = {k: result.get(k) for k in ("agent_status", "reason", "steps", "n_rule_steps",
                                      "sensors_before", "sensors_after", "search")}
    if result["status"] == PLACED:
        prev = slot.placement if (slot.placement or {}).get("status") == PLACED else None
        rank = int((slot.chosen or {}).get("rank") or 1)
        source = next((c.get("plan") for c in slot.candidates if c.get("rank") == rank), None) or {}
        rec.update(status=PLACED,
                   pre_plan=prev["pre_plan"] if prev else slot.plan,
                   pre_sensors=prev["pre_sensors"] if prev else slot.sensors)
        C._move(slot, C.PLACED)
        slot.plan = C.plan_record(result["plan"], source)
        slot.sensors = C.sensors_record(result["sensors"])
        slot.error = None
    else:
        rec["status"] = NEEDS_MODEL
    slot.placement = C._jsonable(rec)
    return slot


# -- running the units ------------------------------------------------------------------

def _timed(runner: Callable, job: Dict[str, Any]):
    """Top-level (picklable). -> (result, seconds); an exception becomes {"error": ...}."""
    t0 = time.perf_counter()
    try:
        res = runner(job)
    except Exception as exc:  # noqa: BLE001 - one unit failing must not stop the others
        res = {"error": f"{type(exc).__name__}: {exc}"}
    return res, round(time.perf_counter() - t0, 3)


def default_workers(n_units: int) -> int:
    return max(1, min(n_units, (os.cpu_count() or 2) - 1))


def place_units(composed: C.ComposedPlate, runner: Callable = run_unit,
                workers: Optional[int] = None, limits: Optional[Dict[str, Any]] = None,
                initializer: Optional[Callable] = None, initargs: tuple = (),
                mp_context: Any = None):
    """Fix the placement of every unit with a generated plan. `runner(job) -> result` is
    injected (picklable when workers > 1). workers None: min(units, cpu_count - 1); 1: serial,
    in this process. Modifies `composed` and returns (composed, report). The report is
    {units: [{unit_id, status, sensors_before, sensors_after, steps, n_steps, seconds, error,
    reason}], wall_s, workers}. A unit that raises is recorded with its error; others continue."""
    units = {str(u["id"]): u for u in composed.assembler.get("units", [])}
    jobs, rows = {}, {}
    for uid, slot in composed.slots.items():
        try:
            if uid not in units:
                raise ValueError(f"slot {uid} has no assembled unit")
            jobs[uid] = {"unit_id": uid, "base_inputs": base_inputs_for_slot(units[uid], slot),
                         "limits": dict(limits or LIMITS)}
        except ValueError as exc:
            rows[uid] = ({"error": str(exc)}, 0.0)
            if slot.status in (C.PENDING, C.FAILED):
                rows[uid] = None  # nothing to place: reported as skipped
    n = workers if workers else default_workers(len(jobs))
    n = max(1, min(int(n), max(1, len(jobs))))
    t0 = time.perf_counter()
    done: Dict[str, Any] = {}
    if n == 1 or len(jobs) <= 1:
        n = 1
        for uid, job in jobs.items():
            done[uid] = _timed(runner, job)
    else:
        try:
            with ProcessPoolExecutor(max_workers=n, mp_context=mp_context,
                                     initializer=initializer, initargs=initargs) as ex:
                futs = {uid: ex.submit(_timed, runner, job) for uid, job in jobs.items()}
                for uid, f in futs.items():
                    try:
                        done[uid] = f.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        done[uid] = ({"error": f"{type(exc).__name__}: {exc}"}, 0.0)
        except BrokenProcessPool:  # a worker died: finish the rest in this process
            for uid, job in jobs.items():
                if uid not in done:
                    done[uid] = _timed(runner, job)
    wall = round(time.perf_counter() - t0, 3)
    report_units: List[Dict[str, Any]] = []
    for uid, slot in composed.slots.items():
        if uid in done:
            res, secs = done[uid]
        elif rows.get(uid):
            res, secs = rows[uid]
        else:
            report_units.append({"unit_id": uid, "status": "skipped", "sensors_before": None,
                                 "sensors_after": None, "steps": [], "n_steps": 0, "seconds": 0.0,
                                 "error": f"slot is {slot.status}", "reason": None})
            continue
        try:
            apply_result(slot, res)
        except Exception as exc:  # noqa: BLE001 - e.g. a result missing a key
            slot.placement = {"status": ERROR, "error": f"{type(exc).__name__}: {exc}"}
        pl = slot.placement or {}
        report_units.append({
            "unit_id": uid, "status": pl.get("status"),
            "sensors_before": pl.get("sensors_before"), "sensors_after": pl.get("sensors_after"),
            "steps": pl.get("steps") or [], "n_steps": len(pl.get("steps") or []),
            "seconds": secs, "error": pl.get("error"), "reason": pl.get("reason"),
        })
    return composed, {"units": report_units, "wall_s": wall, "workers": n}
