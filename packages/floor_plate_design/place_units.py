"""Placement for all units of a composed plate (ARCHITECTURE.md, "Placement for all units").

Brain, pure: no Flask, no model call. `place_units(composed, runner)` builds the agent base
inputs of each generated slot, runs `runner(job)` per unit (serial or in a process pool),
and writes each result into its slot. The default runner, `run_unit`, is the rule and the
search of the placement agent (`placement_agent.run_no_model`). A slot whose search does not
pass records `needs_model`. It keeps its plan, unless the run improved it (2026-11-24): more
checks pass and no check that passed before fails. Then the improved plan is written as a
placed plan would be (slot status placed, `pre_plan` kept), and `placement.improved` is true.

Slot after a run (slot.placement): {status: placed | needs_model | error, agent_status, reason,
steps, n_rule_steps, sensors_before, sensors_after, search, error, improved}; a placed or
improved slot also keeps `pre_plan` and `pre_sensors` (the plan and sensors before the fix). Timing is not stored in the
record, so serial and parallel runs give the same record; it is in the report.

A run starts from the slot's current state (`start_for_slot`): the chosen candidate with the slot's
connection edits as base inputs, plus either the steps of an earlier placement or a swap made in the
Unit tab, whichever reproduces the slot's plan exactly. A plan that none of them reproduces is not
carried: the run starts from the candidate and `placement.start.carried` is false.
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
        "connections": [dict(c) for c in opts.get("connections") or []] or None,
        "precedence": [dict(c) for c in opts.get("precedence") or []] or None,
        "node_pos": None, "t_override": None,
        "expand_nodes": opts.get("expand_nodes"),
        "source_grid": opts.get("source_grid") or False,
    }


# -- the state a run starts from --------------------------------------------------------

_TOL = 1e-4  # app units (18 m per unit): 2 mm


def _plan_sig(plan: Dict[str, Any]) -> Dict[str, Any]:
    """room id -> (label, polygon). The label is part of it: swap_rooms moves labels, not walls."""
    return {str(r.get("id")): (str(r.get("type")), r.get("polygon") or []) for r in (plan or {}).get("rooms") or []}


def _same_geometry(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if a.keys() != b.keys():
        return False
    for k in a:
        if a[k][0] != b[k][0] or len(a[k][1]) != len(b[k][1]):
            return False
        for p, q in zip(a[k][1], b[k][1]):
            if abs(p[0] - q[0]) > _TOL or abs(p[1] - q[1]) > _TOL:
                return False
    return True


def _reproduces(base: Dict[str, Any], steps: List[Dict[str, Any]], target: Dict[str, Any]) -> bool:
    """True when the base inputs and steps realise the target room geometry."""
    from packages.floorplan_core import graph_tools as G
    try:
        out = G.run_steps(base, steps)
    except Exception:  # noqa: BLE001 - a start that cannot run is not a match
        return False
    return out["stopped_at"] is None and _same_geometry(_plan_sig(out["plan"]), target)


def start_for_slot(unit: Dict[str, Any], slot: C.Slot):
    """-> (base_inputs, start_steps, start). The state a placement run builds on.
    A generated slot starts from its candidate. An edited or placed slot starts from its plan when
    the plan can be rebuilt from the base inputs (candidate, generator options, connection edits)
    plus one of: no extra edit; the steps of an earlier placement (with its swap); a swap of two
    rooms made in the Unit tab. The geometry must match the slot's plan, so the start is checked
    by replay. Otherwise the run starts from the candidate and `carried` is false.
    start = {edit: none | placement | swap | not_carried, carried, swap, n_start_steps, note}."""
    base = base_inputs_for_slot(unit, slot)
    start = {"edit": "none", "carried": True, "swap": None, "n_start_steps": 0, "note": None}
    if slot.status not in (C.EDITED, C.PLACED) or not (slot.plan or {}).get("rooms"):
        return base, [], start
    target = _plan_sig(slot.plan)
    if _reproduces(base, [], target):
        return base, [], start
    pl = slot.placement or {}
    if _wrote_plan(pl) and pl.get("steps"):
        prev_swap = ((pl.get("start") or {}).get("swap")) or None
        b = {**base, "swap": list(prev_swap)} if prev_swap else base
        steps = [dict(x) for x in pl["steps"]]
        if _reproduces(b, steps, target):
            return b, steps, {**start, "edit": "placement", "swap": prev_swap, "n_start_steps": len(steps)}
    ids = [str(r.get("id")) for r in (base["fp"].get("rooms") or [])]
    for i, a in enumerate(ids):
        for c in ids[i + 1:]:
            b = {**base, "swap": [a, c]}
            if _reproduces(b, [], target):
                return b, [], {**start, "edit": "swap", "swap": [a, c]}
    start.update(edit="not_carried", carried=False,
                 note="the plan could not be rebuilt from the candidate, the options and a swap or earlier "
                      "steps; the fix starts from the candidate")
    return base, [], start


# -- the per-unit runner (rule and search, no model) -----------------------------------

def run_unit(job: Dict[str, Any]) -> Dict[str, Any]:
    """job = {unit_id, base_inputs, limits, start_steps?, start?}. -> result dict (JSON-safe). Runs in a worker."""
    from packages.floorplan_core import placement_agent as PA
    tr, S = PA.run_no_model(job["base_inputs"], case=job["unit_id"],
                            search_opts=job.get("limits") or LIMITS,
                            start_steps=job.get("start_steps"))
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
        "search": {"evaluated": sr.get("evaluated"), "exhausted": sr.get("exhausted"), "wall_s": sr.get("wall_s")} if sr else None,
        "hall_cleanup": tr.get("hall_cleanup"),
        "label_swap": sr.get("label_swap"),
        "audit": PA.audit_of(state, job["base_inputs"]),
        "plan": plan, "sensors": state["sensors"], "start": job.get("start"),
    })


def warm_worker() -> None:
    """Pool initializer: import the placement modules once per worker."""
    from packages.floorplan_core import (graph_tools, placement_agent,  # noqa: F401
                                         placement_search, topo_sensors)


# -- writing a result into a slot -------------------------------------------------------

def _wrote_plan(pl: Optional[Dict[str, Any]]) -> bool:
    """True when a placement record wrote its plan into the slot (placed, or improved)."""
    pl = pl or {}
    return pl.get("status") == PLACED or bool(pl.get("improved"))


def improved(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]]) -> bool:
    """A run that does not pass still counts when more checks pass, no check that passed
    before fails and no room size gets worse (sensor summaries with `passed` and `failing` [{sensor}])."""
    if not before or not after:
        return False
    from packages.floorplan_core.graph_tools import size_worse
    names = lambda s: {f.get("sensor") for f in s.get("failing") or []}  # noqa: E731
    return (after.get("passed") or 0) > (before.get("passed") or 0) and names(after) <= names(before) \
        and not size_worse(before.get("shortfalls"), after.get("shortfalls"))


def apply_result(slot: C.Slot, result: Dict[str, Any]) -> C.Slot:
    """Write one runner result into the slot (see module doc)."""
    if result.get("error"):
        slot.placement = {"status": ERROR, "error": result["error"]}
        return slot
    rec = {k: result.get(k) for k in ("agent_status", "reason", "steps", "n_rule_steps",
                                      "sensors_before", "sensors_after", "search", "start",
                                      "label_swap", "audit")}
    better = result["status"] != PLACED and improved(result.get("sensors_before"), result.get("sensors_after"))
    if result["status"] == PLACED or better:
        prev = slot.placement if _wrote_plan(slot.placement) else None
        rank = int((slot.chosen or {}).get("rank") or 1)
        source = next((c.get("plan") for c in slot.candidates if c.get("rank") == rank), None) or {}
        # pre_plan is kept across re-runs while the plan is the earlier fix; after an edit made
        # since, it is the edited plan (the state this fix started from).
        if prev is not None and slot.status != C.PLACED and (result.get("start") or {}).get("edit") != "placement":
            prev = None
        rec.update(status=PLACED if not better else NEEDS_MODEL, improved=better,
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


# -- the agent pass on one slot (A1/A4, 2026-11-26) --------------------------------------

def agent_inputs(unit: Dict[str, Any], slot: C.Slot):
    """-> (base_inputs, agent_pass, start). The agent pass of one slot starts from the slot's plan
    as it is (after the fix), with the sensors before the fix for the brief. Raises ValueError when
    the slot's plan cannot be rebuilt from its steps (the agent needs steps to build on)."""
    base, start_steps, start = start_for_slot(unit, slot)
    if not start.get("carried", True):
        raise ValueError("the plan has an edit the agent cannot build on; run fix placement first")
    pl = slot.placement or {}
    before = pl.get("sensors_before") if _wrote_plan(pl) else None
    return base, {"start_steps": start_steps, "before_sensors": before}, start


def apply_agent(slot: C.Slot, base: Dict[str, Any], tr: Dict[str, Any]) -> C.Slot:
    """Write the state an agent pass kept into the slot. `tr`: transcript of the pass (steps are the
    full list, the plan after the fix first; `agent_pass.kept` is "agent" or "after_fix"). Kept
    after_fix: the plan stays, only `placement.agent` is set. Kept agent: the plan and sensors are
    the agent's state; `pre_plan` and `pre_sensors` stay the state before the fix; `placement.steps`
    are all steps, so a later fix or pass rebuilds the plan from them. The slot is `placed` when the
    state passes every check, else it keeps `needs_model` with `improved` true."""
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as PA
    ap = tr.get("agent_pass") or {}
    info = {"status": tr.get("status"), "reason": tr.get("reason"), "kept": ap.get("kept"),
            "transcript_path": tr.get("transcript_path"), "model": tr.get("model"),
            "sensors_before_fix": ap.get("sensors_before_fix"),
            "sensors_after_fix": ap.get("sensors_after_fix"),
            "sensors_final": ap.get("sensors_final"), "n_steps": len(tr.get("steps") or [])}
    pl = dict(slot.placement or {})
    if ap.get("kept") != "agent":
        pl["agent"] = C._jsonable(info)
        slot.placement = pl
        return slot
    state = G.run_steps(base, tr["steps"], access_guard=False)       # agent pass: guarded per sequence, not per step
    if state["stopped_at"] is not None:
        raise ValueError("the agent's steps do not rebuild on this unit")
    plan = dict(state["plan"])
    report = dict(plan.get("report") or {})
    report["connections_applied"] = state["connections_applied"]
    report["realiser"] = "relative"
    plan["report"] = report
    plan["room_edges"] = state["room_edges"]
    final = PA._summary(state["sensors"])
    passed = final["passed"] == final["total"]
    prev = pl if _wrote_plan(pl) else None
    rank = int((slot.chosen or {}).get("rank") or 1)
    source = next((c.get("plan") for c in slot.candidates if c.get("rank") == rank), None) or {}
    pre_plan = prev["pre_plan"] if prev and prev.get("pre_plan") else slot.plan
    pre_sensors = prev["pre_sensors"] if prev and prev.get("pre_sensors") else slot.sensors
    pl.update(status=PLACED if passed else NEEDS_MODEL, improved=not passed, agent_status=tr.get("status"),
              reason=tr.get("reason"), steps=tr["steps"], n_rule_steps=tr.get("n_rule_steps", 0),
              sensors_after=final, pre_plan=pre_plan, pre_sensors=pre_sensors, agent=C._jsonable(info))
    pl.setdefault("sensors_before", ap.get("sensors_before_fix"))
    if slot.status != C.PLACED:
        C._move(slot, C.PLACED)
    slot.plan = C.plan_record(plan, source)
    slot.sensors = C.sensors_record(state["sensors"])
    slot.error = None
    slot.placement = C._jsonable(pl)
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
                mp_context: Any = None, unit_ids: Optional[List[str]] = None):
    """Fix the placement of every unit with a generated plan. `runner(job) -> result` is
    injected (picklable when workers > 1). workers None: min(units, cpu_count - 1); 1: serial,
    in this process. Modifies `composed` and returns (composed, report). The report is
    {units: [{unit_id, status, sensors_before, sensors_after, steps, n_steps, seconds, error,
    reason, start}], wall_s, workers}. A unit that raises is recorded with its error; others continue.
    `unit_ids`: run only these units (ValueError on an unknown id); None runs every unit. Each
    unit starts from its current state (`start_for_slot`)."""
    units = {str(u["id"]): u for u in composed.assembler.get("units", [])}
    only = None
    if unit_ids is not None:
        only = [str(x) for x in unit_ids]
        unknown = [x for x in only if x not in composed.slots]
        if unknown:
            raise ValueError(f"unknown unit id: {', '.join(unknown)}")
    jobs, rows = {}, {}
    for uid, slot in composed.slots.items():
        if only is not None and uid not in only:
            continue
        try:
            if uid not in units:
                raise ValueError(f"slot {uid} has no assembled unit")
            base, start_steps, start = start_for_slot(units[uid], slot)
            jobs[uid] = {"unit_id": uid, "base_inputs": base, "limits": dict(limits or LIMITS),
                         "start_steps": start_steps, "start": start}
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
        if only is not None and uid not in only:
            continue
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
            "unit_id": uid, "status": pl.get("status"), "improved": bool(pl.get("improved")),
            "sensors_before": pl.get("sensors_before"), "sensors_after": pl.get("sensors_after"),
            "steps": pl.get("steps") or [], "n_steps": len(pl.get("steps") or []),
            "seconds": secs, "error": pl.get("error"), "reason": pl.get("reason"),
            "start": pl.get("start"),
        })
    return composed, {"units": report_units, "wall_s": wall, "workers": n}
