"""Placement agent loop (C4, 2026-11-19). Brain: no network, no anthropic import.

`run(base_inputs, model, budget=None, with_image=True, use_rule=True, case=None, out_dir=None)
-> transcript dict`. `model(system, messages, tools) -> response` is injected; the response is
an Anthropic Messages dict: {"content": [text | tool_use blocks], "stop_reason", "usage"}.
State = the list of accepted steps (the rule's steps first); `run_steps` replays it.
`replay(base_inputs, transcript) -> sensors` reproduces the final sensors.
"""
import base64
import copy
import datetime
import hashlib
import json
import time
from pathlib import Path

from . import graph_tools as G
from .placement_digest import DIGEST_VERSION, circulation_m2, observe_digest
from .placement_render import RENDER_VERSION, render_placement
from .placement_rule import rule_pass

TRANSCRIPT_VERSION = 1
PROMPT_VERSION = "p4"
MARGIN_M = 0.10
# 1 mm tolerance: below the precision of the realised geometry (decision 2026-11-20).
MARGIN_TOL_M = 0.001
DEFAULT_BUDGET = {"max_tool_calls": 16, "max_bad_calls": 8, "max_input_tokens": 150_000}

SYSTEM_PROMPT = """You repair the room placement of one apartment unit. You work on a Spec (rooms as nodes, walls between them) through tools. After each step the harness realises the plan and runs the sensors.

Goal, in order:
1. Clear the failing checks.
2. Leave no passing check broken when you finish.
3. Give every room a min_room_size margin of at least 0.10 m (min side minus min edge).
4. Keep circulation (hallways and circulation space) as small as possible. Do not make a room smaller to enlarge circulation unless the larger circulation enables a door (shared wall of at least 0.9 m) or an adjacency.
5. Keep the rooms of an open-plan group (kitchen, living, dining) next to each other. Prefer a direct open edge between the kitchen and the living or dining room over a link through a hallway. If a swap brings them together, make it, then resize with set_line or set_t.
6. Use the fewest steps.
7. If the fix needs a change the tools cannot make, stop with finish status needs_topology and name the change. Do not finish with a deficit moved from one room to another.

Checks are judged when you finish, not after each step. A step may break a check if a later step repairs it. A swap_rooms that leaves a room too small is a valid first step: the room then appears as failing, with line targets, and set_line can enlarge it. If you propose a swap or a combination of tools as the fix, try it before you stop. Stop with needs_topology only when no sequence of the tools can work, and say which sequences you tried.

Sensors (all judge the realised plan):
- reachability: every room can be reached from the entry room through doors or open edges.
- access_typed: each subject room (for example a bedroom or bathroom) has a door to a transit room (hallway or living).
- entrance_valid: the entry room is a transit room.
- daylight: every habitable room, or a room in its open-plan group, has a light intake: an external wall contact of at least 0.8 m, or a lit balcony wall opened by a door or open edge.
- room_depth: habitable room depth to the nearest light intake is at most 6.75 m (9 m for an open group with a kitchen and a living or dining room).
- min_room_size: each room fits a square of its min edge and has usable area of at least its min area. Minimums in m2 and m: living 15, 3.0; master bedroom 12, 3.0; bedroom 9, 3.0; kitchen 6, 2.4; dining 8, 2.4; bathroom 3.5, 1.5; hallway 2, 0.9; storage 1.5, 0.9; balcony 4, 1.2. A kitchen open to the living room is judged jointly with it: the open component needs the living minimum plus 5 m2, and the kitchen alone needs 3.5 m2. Its width minimum is 1.2 m only when the open wall lies along a long side of the kitchen, covers at least 60% of that side and is at least 1.8 m long; otherwise it stays 2.4 m. An open wall under 1.2 m does not count as open for this rule. An open-plan group is judged on the label's full minimum.
- node_in_room (soft): each node lies inside its own room.
The observation lists min side as the shorter side of the room bounding box. The sensor uses the fitted square, so a bounding box margin is a guide, not the verdict. Read the failing checks first.

Tools. Each call is one step. A rejected step changes nothing; you may try another. Positions and wall coordinates are in Spec units; metres = units times m_per_unit.
- move_node: moves one node inside the boundary. Walls keep their t and follow the node. Boundary, adjacencies, labels and other nodes stay.
- set_line: moves one line to a coordinate in metres. Every non-degenerate wall of the line moves with it, so this is the way to move a line. The digest gives, per candidate line, the current coordinate, the allowed range, a target for the failing room and a limit for each other room on the line (bbox estimates). Use the target and the limits to pick a value in one step. Do not probe with small moves. The sensor is the verdict, so check the result.
- set_t: sets t of one wall. Use it only to move a single wall. The wall keeps its axis and its two nodes. Nodes do not move. Walls of one line sit at one coordinate.
- swap_rooms: exchanges the labels of two rooms. Ids, positions, adjacencies and walls stay. Hallway and storage nodes keep their labels. Minimums follow the new label. A bedroom or bathroom label turns open edges into doors; each door needs a shared wall of at least 0.9 m.
- set_adjacency: adds or removes one adjacency. It sets no connection type. The entry room keeps at least one adjacency.
- set_connection: changes the type (wall, door, open) of an existing adjacency. Nothing else changes. A door needs a shared wall of at least 0.9 m. An open edge between kitchen, living and dining needs 1.2 m. Bedrooms and bathrooms cannot be open.
- undo_last: drops your last accepted step. It cannot drop the rule's steps.
- finish: ends the run with status solved, stuck or needs_topology and a reason. The harness checks a solved claim. A failing check, or a room margin under 0.10 m, marks the claim false.

Every call needs a why: one sentence that gives the reason for the call.

No tool edits the boundary, the entrance, edge types or room demands. Budget: 16 tool calls; at most 8 of them undo_last or rejected. Each result shows the new state, checks fixed and broken, the circulation area and its change from the start, and the plan image."""


# -- helpers ---------------------------------------------------------------------------

def _summary(sensors):
    return G._summary(sensors)


def _check_ok(sensors):
    return {c["sensor"]: bool(c["ok"]) for c in sensors["checks"]}


def _delta(before, after):
    b, a = _check_ok(before), _check_ok(after)
    fixed = sorted(k for k in a if a[k] and not b.get(k, True))
    broken = sorted(k for k in a if not a[k] and b.get(k, False))
    return fixed, broken


def room_margins(obs):
    """Per-room min_room_size margins from the observation: min side minus min edge (m) and
    area minus min area (m2). Group area is used for a primary node of an open-plan group."""
    out = {}
    for rid, r in sorted(obs["rooms"].items()):
        if not r.get("realised"):
            continue
        side = None
        if r.get("min_side_m") is not None and r.get("min_edge_m") is not None:
            side = round(r["min_side_m"] - r["min_edge_m"], 4)
        basis = r.get("group_area_m2") if r.get("group_area_m2") is not None else r.get("area_m2")
        area = None
        if basis is not None and r.get("min_area_m2") is not None:
            area = round(basis - r["min_area_m2"], 4)
        if side is not None or area is not None:
            out[rid] = {"side_margin_m": side, "area_margin_m2": area}
    return out


def _group_square_fits(plan, obs, rid, edge_m, spec=None):
    """True when a square of edge_m fits in the union of the room's open-plan group (the
    polygon the min_room_size sensor tests for a "/primary" node). A living group joined to a
    kitchen by an open edge (Spec connection 2) adds the kitchen's group, as the sensor's
    living + open-kitchen component does. Plan units."""
    from shapely.geometry import Polygon as SPoly
    from shapely.ops import unary_union
    from .topo_sensors import _usable_parts

    def base(x):
        return str(x).split("/", 1)[0]

    bases = {base(rid)}
    if spec is not None and (obs["rooms"][rid].get("label") == "living"):
        labels = {str(n["id"]): n.get("label") for n in spec.get("nodes") or []}
        for e in spec.get("adjacencies") or []:
            if e.get("connection") != 2:
                continue
            u, v = str(e["u"]), str(e["v"])
            for a, b in ((u, v), (v, u)):
                if base(a) == base(rid) and labels.get(b) == "kitchen":
                    bases.add(base(b))
    polys = [SPoly(r["polygon"]) for r in plan.get("rooms") or []
             if base(r["id"]) in bases and r.get("polygon") and len(r["polygon"]) >= 3]
    if not polys:
        return False
    g = unary_union(polys).buffer(0)
    if g.geom_type != "Polygon":
        g = max(g.geoms, key=lambda x: x.area)
    return bool(_usable_parts(list(g.exterior.coords)[:-1], edge_m / obs["units"]["m_per_unit"]))


def _tight_rooms(obs, limit=MARGIN_M, plan=None, spec=None):
    """Rooms whose side margin is under `limit`. The margin is the bbox side minus min edge,
    except for a "/primary" node of an open-plan group when `plan` is given: the sensor judges
    the group union, so the check is whether a square of min edge + limit fits in that union
    (decision 2026-11-20; the bbox margin read false deficits on 001b)."""
    out = {}
    for rid, m in room_margins(obs).items():
        if m["side_margin_m"] is None or m["side_margin_m"] >= limit - MARGIN_TOL_M:
            continue
        r = obs["rooms"][rid] if plan is not None else {}
        if (plan is not None and rid.endswith("/primary") and r.get("group_area_m2") is not None
                and r.get("min_edge_m") is not None
                and _group_square_fits(plan, obs, rid, r["min_edge_m"] + limit - MARGIN_TOL_M,
                                       spec)):
            continue
        out[rid] = m
    return out


def _input_hash(base_inputs):
    blob = json.dumps(base_inputs, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


WHY = {"type": "string", "description": "One sentence: the reason for this call."}


def _with_why(schema):
    sch = copy.deepcopy(schema)
    sch["properties"] = {**sch.get("properties", {}), "why": WHY}
    sch["required"] = list(sch.get("required", [])) + ["why"]
    return sch


def _split_why(params):
    """-> (params without `why`, why or None)."""
    params = params if isinstance(params, dict) else {}
    why = params.get("why")
    return {k: v for k, v in params.items() if k != "why"}, (None if why is None else str(why))


def _tools():
    out = [{"name": s["name"], "description": s["description"], "input_schema": s["params"]}
           for s in G.schemas()]
    out.append({"name": "undo_last",
                "description": "Drop the last accepted step. Rule steps cannot be dropped.",
                "input_schema": {"type": "object", "properties": {}, "required": []}})
    out.append({"name": "finish",
                "description": "End the run. status: solved, stuck or needs_topology. reason: "
                               "one or two sentences. rooms: node ids the reason concerns.",
                "input_schema": {"type": "object", "properties": {
                    "status": {"type": "string", "enum": ["solved", "stuck", "needs_topology"]},
                    "reason": {"type": "string"},
                    "rooms": {"type": "array", "items": {"type": "string"}}},
                    "required": ["status", "reason"]}})
    for t in out:
        t["input_schema"] = _with_why(t["input_schema"])
    return out


def _compact(obj, limit=1500):
    s = json.dumps(obj, default=str, separators=(",", ":"))
    return s if len(s) <= limit else s[:limit] + "...(cut)"


def _png_block(png):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode()}}


def _state_text(state, handover=None, start_circ=None):
    obs = state["observation"]
    return observe_digest(obs, handover, state["spec"], start_circ_m2=start_circ)


def _image(state, case):
    return render_placement(state["plan"], state["spec"], state["observation"], case=case)


# -- the loop --------------------------------------------------------------------------

def run(base_inputs, model, budget=None, with_image=True, use_rule=True, case=None,
        out_dir=None, model_name=None):
    t0 = time.perf_counter()
    bud = dict(DEFAULT_BUDGET)
    bud.update(budget or {})
    fp = base_inputs.get("fp") or {}
    tr = {
        "version": TRANSCRIPT_VERSION,
        "model": model_name or getattr(model, "name", None) or "scripted",
        "prompt_version": PROMPT_VERSION, "digest_version": DIGEST_VERSION,
        "render_version": RENDER_VERSION,
        "inputs": {"case": case, "plan_id": fp.get("id", fp.get("plan_id")),
                   "rank": base_inputs.get("rank"), "input_hash": _input_hash(base_inputs),
                   "with_image": with_image, "use_rule": use_rule, "budget": bud},
        "rule": None, "initial": None, "turns": [], "steps": [], "n_rule_steps": 0,
        "final_sensors": None, "status": None, "reason": None, "finish": None,
        "checks_fixed": [], "checks_broken": [], "claimed_solved_false": False,
        "model_steps_attempted": [], "reverted": False,
        "input_tokens": 0, "output_tokens": 0, "wall_time_s": None,
    }
    images = []  # (name, bytes), written at the end when out_dir is set

    def add_image(png, tag):
        if png is None:
            return None
        name = f"img{len(images):02d}_{tag}.png"
        images.append((name, png))
        return name

    steps, handover, rule_sensors = [], None, None
    if use_rule:
        rp = rule_pass(base_inputs)
        steps, handover = [dict(s) for s in rp["steps"]], rp["handover"]
        tr["rule"] = {"steps": rp["steps"], "handover": handover,
                      "sensors_before": rp["sensors_before"], "sensors_after": rp["sensors_after"]}
    tr["n_rule_steps"] = len(steps)
    n_rule = len(steps)
    state = G.run_steps(base_inputs, steps)
    start_state = state
    start_sensors = state["sensors"]
    start_circ = circulation_m2(state["observation"])
    tr["steps"] = steps

    def finish_run(status, reason):
        nonlocal state
        tr["status"], tr["reason"] = status, reason
        tr["model_steps_attempted"] = [dict(x) for x in steps[n_rule:]]
        # Only a solved finish keeps the model's state; any other stop returns the rule's state.
        if status != "solved" and len(steps) > n_rule:
            tr["reverted"] = True
            del steps[n_rule:]
            state = start_state
        tr["steps"] = list(steps)
        tr["final_sensors"] = _summary(state["sensors"])
        fx, bk = _delta(start_sensors, state["sensors"])
        tr["checks_fixed"], tr["checks_broken"] = fx, bk
        tr["wall_time_s"] = round(time.perf_counter() - t0, 3)
        if out_dir is not None:
            _write(tr, images, out_dir, case)
        else:  # no files written: image names would point nowhere
            if tr.get("initial"):
                tr["initial"]["image"] = None
            for t in tr["turns"]:
                for r in t["results"]:
                    r["image"] = None
        return tr

    if use_rule and handover is None:
        return finish_run("no_handover", "rule pass left no failing check")

    digest = _state_text(state, handover, start_circ)
    first = [{"type": "text", "text": _first_text(handover, digest, n_rule)}]
    img_name = None
    if with_image:
        png = _image(state, case)
        img_name = add_image(png, "start")
        first.append(_png_block(png))
    tr["initial"] = {"digest": digest, "image": img_name}
    messages = [{"role": "user", "content": first}]
    tools = _tools()
    calls = bad = 0

    while True:
        if tr["input_tokens"] >= bud["max_input_tokens"]:
            return finish_run("budget", f"input tokens {tr['input_tokens']} reached the limit")
        try:
            resp = model(SYSTEM_PROMPT, messages, tools)
        except Exception as exc:  # noqa: BLE001 - any model failure ends the run
            return finish_run("model_error", f"{type(exc).__name__}: {exc}")
        usage = resp.get("usage") or {}
        tr["input_tokens"] += int(usage.get("input_tokens") or 0)
        tr["output_tokens"] += int(usage.get("output_tokens") or 0)
        content = resp.get("content") or []
        text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        uses = [b for b in content if b.get("type") == "tool_use"]
        turn = {"n": len(tr["turns"]), "text": text, "stop_reason": resp.get("stop_reason"),
                "tool_calls": [{"id": u.get("id"), "name": u.get("name"),
                                "input": _split_why(u.get("input"))[0],
                                "why": _split_why(u.get("input"))[1]} for u in uses],
                "results": []}
        tr["turns"].append(turn)
        if not uses:
            return finish_run("no_tool_call", "the model replied without a tool call")
        messages.append({"role": "assistant", "content": content})
        results = []
        ended = None
        for u in uses:
            calls += 1
            name = u.get("name")
            params, why_call = _split_why(u.get("input"))
            res = {"id": u.get("id"), "tool": name, "why": why_call, "accepted": False,
                   "summary": None, "image": None}
            turn["results"].append(res)
            block = {"type": "tool_result", "tool_use_id": u.get("id")}
            if name == "finish":
                st = params.get("status")
                if st not in ("solved", "stuck", "needs_topology"):
                    bad += 1
                    res["summary"] = "error: status must be solved, stuck or needs_topology"
                    block.update(is_error=True, content=[{"type": "text", "text": res["summary"]}])
                else:
                    res.update(accepted=True, summary=f"finish {st}")
                    tr["finish"] = {"status": st, "reason": params.get("reason"),
                                    "rooms": params.get("rooms") or []}
                    ended = (st, str(params.get("reason") or ""))
                    break
            elif name == "undo_last":
                if len(steps) <= n_rule:
                    bad += 1
                    res["summary"] = "error: no agent step to undo (rule steps stay)"
                    block.update(is_error=True, content=[{"type": "text", "text": res["summary"]}])
                else:
                    bad += 1
                    dropped = steps.pop()
                    new = G.run_steps(base_inputs, steps)
                    fx, bk = _delta(state["sensors"], new["sensors"])
                    state = new
                    res.update(accepted=True, summary=f"undid {dropped['tool']} "
                               f"{_compact(dropped.get('params'), 200)}")
                    block.update(content=_ok_content(state, handover=None, lead=res["summary"],
                                                     fixed=fx, broken=bk, case=case,
                                                     with_image=with_image, res=res,
                                                     add_image=add_image, changes=None,
                                                     warnings=None, start_circ=start_circ))
            else:
                step = {"tool": name, "params": params}
                why = None  # rejection reason (the model's `why` is why_call)
                try:
                    new = G.run_steps(base_inputs, steps + [step])
                    if new["stopped_at"] is not None:
                        why = new["log"][-1].get("rejected") or "rejected"
                except Exception as exc:  # noqa: BLE001 - malformed params
                    why = f"invalid step: {type(exc).__name__}: {exc}"
                if why is not None:
                    bad += 1
                    res["summary"] = f"rejected: {why}"
                    block.update(is_error=True, content=[{"type": "text", "text": f"Rejected: {why}. "
                                                          "The state is unchanged."}])
                else:
                    fx, bk = _delta(state["sensors"], new["sensors"])
                    entry = new["log"][-1]
                    state = new
                    steps.append(step)
                    res.update(accepted=True, summary=f"{name} accepted; fixed {fx}; broken {bk}")
                    block.update(content=_ok_content(state, handover=None, lead="Step accepted.",
                                                     fixed=fx, broken=bk, case=case,
                                                     with_image=with_image, res=res,
                                                     add_image=add_image,
                                                     changes=entry.get("changes"),
                                                     warnings=entry.get("warnings"),
                                                     start_circ=start_circ))
            results.append(block)
            if calls >= bud["max_tool_calls"] or bad > bud["max_bad_calls"]:
                break
        if ended:
            st, reason = ended
            if st == "solved":
                fails = _summary(state["sensors"])["failing"]
                tight = _tight_rooms(state["observation"], plan=state["plan"], spec=state["spec"])
                if fails or tight:
                    tr["claimed_solved_false"] = True
                    tr["finish"]["check"] = {"failing": fails, "rooms_under_margin": tight}
            return finish_run(st, reason)
        if calls >= bud["max_tool_calls"]:
            return finish_run("budget", f"{calls} tool calls")
        if bad > bud["max_bad_calls"]:
            return finish_run("budget", f"{bad} undo_last or rejected calls")
        messages.append({"role": "user", "content": results})


def _first_text(handover, digest, n_rule):
    head = (f"The rule pass applied {n_rule} step(s) before you. Its handover is below."
            if n_rule or handover else "No rule pass ran. State is the unit as generated.")
    ho = "Handover: none." if handover is None else "Handover: " + _compact(handover, 2500)
    return f"{head}\n{ho}\n\nCurrent state:\n{digest}"


def _ok_content(state, handover, lead, fixed, broken, case, with_image, res, add_image,
                changes, warnings, start_circ=None):
    s = _summary(state["sensors"])
    lines = [lead]
    if changes:
        lines.append("Changes: " + _compact(changes))
    if warnings:
        lines.append("Warnings: " + _compact(warnings, 400))
    lines.append(f"Sensors {s['passed']}/{s['total']} passed. Checks fixed: {fixed or 'none'}. "
                 f"Checks broken: {broken or 'none'}.")
    circ = circulation_m2(state["observation"])
    if start_circ is not None:
        lines.append(f"Circulation {circ:g} m2; change from start {circ - start_circ:+.2f} m2.")
    tight = _tight_rooms(state["observation"], plan=state["plan"], spec=state["spec"])
    if tight:
        lines.append("Rooms with side margin under 0.10 m: " + ", ".join(
            f"{r} {m['side_margin_m']:+.2f} m" for r, m in tight.items()))
    lines.append("Current state:\n" + _state_text(state, handover, start_circ))
    blocks = [{"type": "text", "text": "\n".join(lines)}]
    if with_image:
        png = _image(state, case)
        res["image"] = add_image(png, f"s{len(state['log'])}")
        blocks.append(_png_block(png))
    return blocks


def _write(tr, images, out_dir, case):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    date = datetime.date.today().isoformat()
    stem = f"{date}_{case or 'run'}"
    n = 1
    while (out / f"{stem}_{n}.json").exists():
        n += 1
    prefix = f"{stem}_{n}_"
    for name, png in images:
        (out / (prefix + name)).write_bytes(png)

    def fix(v):
        return None if v is None else prefix + v

    if tr.get("initial"):
        tr["initial"]["image"] = fix(tr["initial"]["image"])
    for t in tr["turns"]:
        for r in t["results"]:
            r["image"] = fix(r["image"])
    tr["transcript_path"] = str(out / f"{stem}_{n}.json")
    (out / f"{stem}_{n}.json").write_text(json.dumps(tr, indent=2, default=str))


def replay(base_inputs, transcript):
    """Replay the transcript's accepted steps. -> sensors summary (same shape as
    transcript["final_sensors"]). No model call."""
    return _summary(G.run_steps(base_inputs, transcript["steps"])["sensors"])
