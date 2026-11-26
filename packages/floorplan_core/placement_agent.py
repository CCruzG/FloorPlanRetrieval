"""Placement agent loop (C4, 2026-11-19). Brain: no network, no anthropic import.

`run(base_inputs, model, budget=None, with_image=True, use_rule=True, case=None, out_dir=None,
model_name=None, use_search=True) -> transcript dict`. After the rule pass, a handover starts
placement_search.search; a passing candidate ends the run as `solved_by_search` with no model call. `model(system, messages, tools) -> response` is injected; the response is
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
PROMPT_VERSION = "p11"
MARGIN_M = 0.10
# 1 mm tolerance: below the precision of the realised geometry (decision 2026-11-20).
MARGIN_TOL_M = 0.001
# Search time budget per unit (2026-11-20): 001b needs about 19 states at 0.25-0.5 s each.
SEARCH_BUDGET_S = 15.0
DEFAULT_BUDGET = {"max_tool_calls": 16, "max_bad_calls": 8, "max_input_tokens": 150_000}

SYSTEM_PROMPT = """You repair the room placement of one apartment unit. You work on a Spec (rooms as nodes, walls between them) through tools. After each step the harness realises the plan and runs the sensors.

Diagnose first. Your first call is diagnose {essential, improvements, plan}; the harness refuses every edit tool until it is made. The state opens with a programme audit: unit area against the type target, each room's area and share of the unit against its norm, ratio notes (BAL/LIV, KIT/LIV, BED/MBED) and rooms with area to give. Read it before anything else. essential: what must change for the programme to fit and the failing checks to pass, each with its likely cause (a room whose label does not suit its cell, a room too large or too small for its cell, a missing opening, a door that needs a wall). improvements: what would be better but is not needed (regularise a space, an oversized room, an awkward shape, a ratio note). plan: the sequences you will try, essential first. Notes and ratios are outside the pass count; act on them after the checks pass, or when one is the cause of a failure.

Goal, in order:
1. Clear the failing checks.
2. Leave no passing check broken when you finish.
3. Give every room a min_room_size margin of at least 0.10 m (min side minus min edge).
4. Keep circulation (hallways and circulation space) as small as possible. Do not shrink a room to enlarge circulation unless that enables a door or an adjacency.
5. Keep the rooms of an open-plan group (kitchen, living, dining) next to each other. A room's nodes (r_0/primary, r_0/circ1, r_0/nook0) are one room; its /circ nodes are its circulation arms. Prefer an open edge from the kitchen to the living or dining room's primary node over an edge to one of its circulation arms. If a swap brings them together, make it, then resize with set_line or set_t.
6. Use the fewest steps.
7. If the fix needs a change the tools cannot make, stop with finish status needs_topology and name the change. Do not finish with a deficit moved from one room to another.

Checks are judged when you finish, not after each step. A step may break a check if a later step repairs it. Access is judged per sequence: the steps between two of finish, restore, undo_last and check (the first starts at your start state). Inside a sequence a step may leave a room unreachable (walk, reachability), for example a move made before the door that serves the new place. At its end, any room that was reachable at its start and is not now drops the whole sequence, and the harness says why. Repair access before you end a sequence. A swap_rooms that leaves a room too small is a valid first step: it then appears as failing, with line targets for set_line. If you propose a swap or a combination of tools as the fix, try it before you stop. Stop with needs_topology only when no sequence of the tools can work, and say which sequences you tried.

Sensors (all judge the realised plan):
- programme: every room of the retrieved plan is still there.
- reachability: every room can be reached from the entry room through doors or open edges.
- access_typed: each subject room (e.g. bedroom, bathroom) has a door to a transit room (hallway or living).
- entrance_valid: the entry room is a transit room.
- daylight: every habitable room, or a room in its open-plan group, has a light intake: an external wall contact of at least 0.8 m, or a lit balcony wall opened by a door or open edge.
- room_depth: at least 60% of each habitable room lies within 6.75 m of its nearest light intake (9 m for an open group with a kitchen and a living or dining room).
- min_room_size: each room fits a square of its min edge and has usable area of at least its min area. Minimums in m2 and m: living 15, 3.0; master bedroom 12, 3.0; bedroom 9, 3.0; kitchen 6, 2.4; dining 8, 2.4; bathroom 3.5, 1.5; hallway 2, 0.9; storage 1.5, 0.9; balcony 4, 1.2. A kitchen open to the living room is judged jointly with it: the open component needs the living minimum plus 5 m2, and the kitchen alone needs 3.5 m2. Its width minimum drops from 2.4 m to 1.2 m only when the open wall covers at least 60% of a long side and is at least 1.8 m long. An open wall under 1.2 m does not count as open for this rule. An open-plan group is judged on the label's full minimum.
- kitchen_ratio: the kitchen's area is at most 0.5 of the living room's (hall arms of the living room included). Swapping kitchen and living labels does not fix a small kitchen.
- kitchen_access: no bedroom, study or bathroom has a door or open edge onto a kitchen. Fix: a door to an adjacent hallway or living room, then wall for the kitchen door (set_connection, twice).
Min side in the observation is the shorter bounding box side; the sensor uses the fitted square.

Tools. Each call is one step. A step that drops a room, or pushes a node out of its own room, is rejected. Positions and wall coordinates are in Spec units; metres = units times m_per_unit.
- move_node: moves one node inside the boundary. Walls keep their t and follow the node. Boundary, adjacencies, labels and other nodes stay.
- set_line: moves one line to a coordinate in metres. Every non-degenerate wall of the line moves with it, so this is the way to move a line. The digest gives each line's coordinate, range and targets; pick a value from them.
- set_t: sets t of one wall (0.02 to 0.98). Nodes do not move.
- swap_rooms: exchanges the labels of two rooms. Ids, positions, adjacencies and walls stay. Hallway and storage nodes keep their labels. Minimums follow the new label. A bedroom or bathroom label turns open edges into doors; each door needs a shared wall of at least 0.9 m.
- set_adjacency: adds or removes one adjacency (no connection type).
- set_connection: changes the type (wall, door, open) of an existing adjacency. A door needs a shared wall of at least 0.9 m. An open edge between kitchen, living and dining needs 1.2 m. Bedrooms and bathrooms cannot be open.
- assign_cell: gives one grid cell from a neighbour to a room that is too small or too narrow. The digest lists the cells.
- move_node_to_cell: moves a node to a grid cell that holds no node (the digest lists them). The node goes to the cell centre and its room keeps only that cell; its other cells go to a neighbouring room (freed_to, else the smallest failing room, else the longest shared edge). Lines keep their coordinates. A new contact is a wall: open it with set_connection. Not for the entry room or a room of several nodes. Use it when a room sits in the wrong place and lines cannot fix it.
- split_cell: adds a free line through one cell (axis x = vertical at x = at_m metres, y = horizontal), at least 0.9 m from both sides of the cell. It crosses the whole plan; every cell it crosses splits in two and each half keeps its owner. to = a neighbour that takes the half without a node.
- check: ends the sequence and runs the sensors. It changes nothing unless access fails (then the sequence is dropped); the next sequence starts from this state.
- undo_last: drops your last accepted step. It cannot drop the rule's steps.
- restore: goes back to a saved state: before_fix (the plan before Fix placement), after_fix (the plan you started from) or best (the best state so far: more checks pass than after_fix, none newly failing, no room size worse; else after_fix). Use it to start a different sequence.
- finish: ends the run with status solved, stuck or needs_topology and a reason. The harness checks a solved claim. A failing check, or a room margin under 0.10 m, marks the claim false.

Depth. The harness refuses finish with needs_topology or stuck until you have tried two different sequences, at least one that swaps rooms or moves a node (move_node or move_node_to_cell) and then moves a line. At most two refusals. A solved claim with a room under 0.10 m gets one refusal. At the end the harness keeps the best state; if none beats the plan after the fix, that plan stays.

Every call needs a why: one sentence. No tool edits the boundary, the entrance, edge types or room demands. Budget: 16 tool calls; at most 8 of them undo_last or rejected. Each result shows the new state, the checks fixed and broken, and the plan image."""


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


def beats(base, s):
    """True when the sensor summary `s` is better than `base` (summaries with passed, failing
    [{sensor}], shortfalls): more checks pass, no check that failed before-not fails newly (the failing
    names are a subset of base's), no room size worse (graph_tools.size_worse). The keep-best rule
    (A1) and the entrance swap of the search use it."""
    names = lambda x: {f["sensor"] for f in x["failing"]}  # noqa: E731
    return (s["passed"] > base["passed"] and names(s) <= names(base)
            and not G.size_worse(base.get("shortfalls"), s.get("shortfalls")))


def min_side_margin(obs):
    """The smallest side margin (m) over the realised rooms, or None."""
    vals = [m["side_margin_m"] for m in room_margins(obs).values() if m["side_margin_m"] is not None]
    return min(vals) if vals else None


def margin_note(state):
    """{room id: side margin m} of the rooms under 0.10 m in `state` (a run_steps result)."""
    return {r: m["side_margin_m"] for r, m in _tight_rooms(
        state["observation"], plan=state["plan"], spec=state["spec"]).items()}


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
    out.append({"name": "diagnose",
                "description": "First call of the run. Name what must change (essential, with the likely "
                               "cause of each failing check), what would only be better (improvements) "
                               "and the sequences you will try (plan). Edit tools are refused until it is "
                               "made.",
                "input_schema": {"type": "object", "properties": {
                    "essential": {"type": "array", "items": {"type": "string"}},
                    "improvements": {"type": "array", "items": {"type": "string"}},
                    "plan": {"type": "array", "items": {"type": "string"}}},
                    "required": ["essential", "improvements", "plan"]}})
    out.append({"name": "undo_last",
                "description": "Drop the last accepted step. Rule steps cannot be dropped.",
                "input_schema": {"type": "object", "properties": {}, "required": []}})
    out.append({"name": "restore",
                "description": "Go back to a saved state: before_fix (the plan before Fix "
                               "placement), after_fix (the plan you started from) or best (the best "
                               "state so far, else after_fix). Agent pass only.",
                "input_schema": {"type": "object", "properties": {
                    "to": {"type": "string", "enum": ["before_fix", "after_fix", "best"]}},
                    "required": ["to"]}})
    out.append({"name": "check",
                "description": "End the current sequence: run the sensors and judge access. A room that was "
                               "reachable when the sequence started and is not now drops the whole "
                               "sequence. No change otherwise. Agent pass only.",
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


def _state_text(state, handover=None, start_circ=None, requirements=None):
    obs = state["observation"]
    return observe_digest(obs, handover, state["spec"], start_circ_m2=start_circ,
                          requirements=requirements)


def audit_of(state, base_inputs):
    """The programme audit (placement_audit) of a run_steps state."""
    from .placement_audit import programme_audit
    return programme_audit(state["observation"], state["spec"], base_inputs.get("requirements") or {})


def _image(state, case):
    return render_placement(state["plan"], state["spec"], state["observation"], case=case)


# -- the session -----------------------------------------------------------------------

class Session:
    """Loop state of one run: inputs, accepted steps, budget counters, transcript, images.
    `run` drives it with a model; the MCP server (tools/placement_mcp_server.py) drives it
    with tool calls from the Claude Code CLI."""

    def __init__(self, base_inputs, budget=None, with_image=True, use_rule=True, case=None,
                 out_dir=None, model_name=None, use_search=True, search_opts=None,
                 start_steps=None, agent_pass=None):
        # agent_pass (2026-11-26, A1): {"start_steps": steps of the plan after the fix,
        # "before_sensors": sensor summary before the fix}. The run starts from the after-fix
        # plan with no rule and no search (the fix already ran both), and at the end keeps the
        # best state (`keep_best`) instead of reverting.
        self.agent_pass = dict(agent_pass) if agent_pass else None
        # A2 (2026-11-26): depth rules, only in an agent pass (`enforce_depth` false turns them off)
        self.enforce = bool(self.agent_pass) and self.agent_pass.get("enforce_depth", True)
        self.seq_steps, self.seq_state = [], None     # the state the current sequence started from
        self.terminals = []        # step lists (tuples of signatures) left by undo_last or restore
        self.depth_refusals = 0
        self.margin_refused = False
        self.after_fix_steps = []
        self.floor = 0             # steps below this index cannot be undone
        self.cands = []  # (steps, sensors summary) after each accepted step
        self.t0 = time.perf_counter()
        self.start_steps = [dict(s) for s in (start_steps or [])]  # edits the run builds on
        self.search_opts = dict(search_opts or {})
        self.base_inputs, self.with_image, self.use_rule = base_inputs, with_image, use_rule
        self.use_search = use_search
        self.case, self.out_dir = case, out_dir
        self.bud = dict(DEFAULT_BUDGET)
        self.bud.update(budget or {})
        fp = base_inputs.get("fp") or {}
        self.tr = {
            "version": TRANSCRIPT_VERSION,
            "model": model_name or "scripted",
            "prompt_version": PROMPT_VERSION, "digest_version": DIGEST_VERSION,
            "render_version": RENDER_VERSION,
            "inputs": {"case": case, "plan_id": fp.get("id", fp.get("plan_id")),
                       "rank": base_inputs.get("rank"), "input_hash": _input_hash(base_inputs),
                       "with_image": with_image, "use_rule": use_rule,
                       "use_search": use_search, "budget": self.bud},
            "rule": None, "search": None, "initial": None, "turns": [], "steps": [], "n_rule_steps": 0,
            "final_sensors": None, "status": None, "reason": None, "finish": None,
            "checks_fixed": [], "checks_broken": [], "claimed_solved_false": False,
            "model_steps_attempted": [], "reverted": False,
            "input_tokens": 0, "output_tokens": 0, "wall_time_s": None,
        }
        self.images = []  # (name, bytes), written at the end when out_dir is set
        self.steps, self.handover = [], None
        self.calls = self.bad = 0
        self.ended = None  # (status, reason) once finish was accepted
        self.done = False  # transcript closed
        self.n_rule = 0
        self.state = self.start_state = self.start_sensors = self.start_circ = None

    def add_image(self, png, tag):
        if png is None:
            return None
        name = f"img{len(self.images):02d}_{tag}.png"
        self.images.append((name, png))
        return name

    def start(self):
        """Rule pass. -> first message content (text + PNG), or None when the run ended with
        no model call (status no_handover or solved_by_search); the transcript is then in `self.tr`."""
        tr = self.tr
        if self.agent_pass:
            return self._start_agent_pass()
        if self.use_rule:
            rp = rule_pass(self.base_inputs, steps=self.start_steps or None)
            self.steps, self.handover = [dict(s) for s in rp["steps"]], rp["handover"]
            tr["rule"] = {"steps": rp["steps"], "handover": self.handover,
                          "sensors_before": rp["sensors_before"],
                          "sensors_after": rp["sensors_after"]}
        self.n_rule = tr["n_rule_steps"] = len(self.steps)
        self.state = G.run_steps(self.base_inputs, self.steps)
        self.start_state = self.state
        self.start_sensors = self.state["sensors"]
        self.start_circ = circulation_m2(self.state["observation"])
        tr["steps"] = self.steps
        if self.use_rule and self.handover is None:
            self.finish_run("no_handover", "rule pass left no failing check")
            return None
        found = ""
        if self.use_rule and self.use_search:
            from .placement_search import search
            opts = {"time_budget_s": SEARCH_BUDGET_S, **self.search_opts}
            res = search(self.base_inputs, self.steps, **opts)
            best = res["best"]
            self.search_result = res
            tr["search"] = {"evaluated": res["evaluated"], "wall_s": res["wall_s"],
                            "exhausted": res["exhausted"], "label_swap": res.get("label_swap"),
                            "top": [{"steps": c["steps"], "score": c["score"],
                                     "passes": c["passes"]} for c in res["candidates"][:3]]}
            if best is not None and best["passes"]:
                tr["search"]["solved"] = True
                self.steps = self.steps + [dict(s) for s in best["steps"]]
                self.n_rule = tr["n_rule_steps"] = len(self.steps)  # steps made in code
                self.state = self.start_state = G.run_steps(self.base_inputs, self.steps)
                tr["steps"] = self.steps
                self.finish_run("solved_by_search", f"search: {res['evaluated']} states in "
                                f"{res['wall_s']} s, {len(best['steps'])} step(s)")
                return None
            found = _search_text(res)
        tr["audit"] = {"start": audit_of(self.state, self.base_inputs)}
        digest = _state_text(self.state, self.handover, self.start_circ,
                             self.base_inputs.get("requirements") or {})
        first = [{"type": "text", "text": _first_text(self.handover, digest, self.n_rule, found)}]
        img_name = None
        if self.with_image:
            png = _image(self.state, self.case)
            img_name = self.add_image(png, "start")
            first.append(_png_block(png))
        tr["initial"] = {"digest": digest, "image": img_name}
        return first

    def _start_agent_pass(self):
        """A1: start from the plan after the fix (no rule, no search). -> first message content,
        or None when nothing fails (status no_handover)."""
        tr, ap = self.tr, self.agent_pass
        steps0 = [dict(s) for s in ap.get("start_steps") or []]
        rp = rule_pass(self.base_inputs, steps=steps0, max_rounds=0)  # handover only: no step added
        self.steps, self.handover = steps0, rp["handover"]
        before_sum = ap.get("before_sensors") or rp["sensors_before"]
        tr["rule"] = {"steps": steps0, "handover": self.handover, "sensors_before": before_sum,
                      "sensors_after": rp["sensors_after"]}
        self.n_rule = tr["n_rule_steps"] = len(steps0)
        self.after_fix_steps, self.floor = [dict(x) for x in steps0], len(steps0)
        self.state = self.start_state = self._run(self.steps)
        self._begin_sequence()
        self.start_sensors = self.state["sensors"]
        self.start_circ = circulation_m2(self.state["observation"])
        tr["steps"] = self.steps
        tr["agent_pass"] = {"sensors_before_fix": before_sum,
                            "sensors_after_fix": _summary(self.start_sensors),
                            "kept": None, "sensors_final": None}
        if self.handover is None:
            self.finish_run("no_handover", "the plan after the fix has no failing check")
            return None
        from .placement_audit import audit_text
        audit = audit_of(self.state, self.base_inputs)
        tr["audit"] = {"start": audit}
        atext = audit_text(audit)
        digest = _state_text(self.state, self.handover, self.start_circ)   # the audit leads the message
        first = [{"type": "text", "text": atext + "\n" + _first_text_pass(
            self.handover, digest, steps0, before_sum, tr["agent_pass"]["sensors_after_fix"])}]
        digest = atext + "\n" + digest
        before_img = after_img = None
        if self.with_image:
            before_state = G.run_steps(self.base_inputs, [])
            png0 = _image(before_state, self.case)
            before_img = self.add_image(png0, "before_fix")
            png1 = _image(self.state, self.case)
            after_img = self.add_image(png1, "start")
            first += [_png_block(png0), _png_block(png1)]
        tr["initial"] = {"digest": digest, "image": after_img, "before_image": before_img}
        tr["agent_pass"]["start_s"] = round(time.perf_counter() - self.t0, 3)
        return first

    def _run(self, steps):
        """run_steps for this session: in an agent pass the access guard is off; the state is judged at
        the end of a sequence (`_end_sequence`)."""
        return G.run_steps(self.base_inputs, steps, access_guard=not self.agent_pass)

    def _begin_sequence(self):
        self.seq_steps = [dict(x) for x in self.steps]
        self.seq_state = self.state

    def _end_sequence(self):
        """Agent pass (Camilo 2026-11-26): the access guard judges the state at the end of a sequence, not
        each step. A sequence ends at finish, restore, undo_last or check. A room that was reachable
        (walk, reachability) at the start of the sequence and is not now makes the harness drop the whole
        sequence. -> the sentence that says so, or None. The caller starts the next sequence."""
        if not self.agent_pass or self.seq_state is None:
            return None
        why = G.access_regression(self.seq_state["sensors"], self.state["sensors"])
        if not why:
            return None
        n = len(self.steps) - len(self.seq_steps)
        self.steps, self.state = [dict(x) for x in self.seq_steps], self.seq_state
        self.tr.setdefault("sequence_reverts", []).append({"dropped_steps": n, "why": why})
        return (f"The sequence is reverted ({n} step(s) dropped): {why} at its end. "
                f"The state is the one the sequence started from.")

    def _best_cand(self):
        """The best state so far that beats the plan after the fix, or None: most checks passing;
        ties go to the larger smallest side margin (a margin never blocks a state, 2026-11-26),
        then to fewer steps. Candidates: (steps, sensors summary, smallest side margin)."""
        base = _summary(self.start_sensors)
        best = None
        for c in self.cands:
            steps, s = c[0], c[1]
            m = c[2] if len(c) > 2 and c[2] is not None else -99.0
            if not beats(base, s):
                continue
            key = (-s["passed"], -m, len(steps))
            if best is None or key < best[0]:
                best = (key, steps, s)
        return None if best is None else (best[1], best[2])

    def _keep_best(self):
        """The state to return (A1): `_best_cand`, else the plan after the fix.
        -> "agent" | "after_fix"."""
        best = self._best_cand()
        if best is None:
            self.steps = [dict(x) for x in self.after_fix_steps]
            self.state = self.start_state
            return "after_fix"
        self.steps = [dict(x) for x in best[0]]
        self.state = self._run(self.steps)
        return "agent"

    # -- A2: depth rules ---------------------------------------------------------------

    def _agent_steps(self):
        """Steps after the common prefix with the plan after the fix."""
        n = 0
        for a, b in zip(self.steps, self.after_fix_steps):
            if a != b:
                break
            n += 1
        return self.steps[n:]

    @staticmethod
    def _sig(step):
        return json.dumps({"tool": step.get("tool"), "params": step.get("params")}, sort_keys=True,
                          default=str)

    def _close_sequence(self):
        seq = tuple(self._sig(x) for x in self._agent_steps())
        if seq and seq not in self.terminals:
            self.terminals.append(seq)

    def _depth_problem(self):
        """None when two different sequences were tried, one with swap_rooms, move_node or
        move_node_to_cell followed by set_line; else the sentence that names what is untried."""
        seqs = list(self.terminals)
        cur = tuple(self._sig(x) for x in self._agent_steps())
        if cur and cur not in seqs:
            seqs.append(cur)
        deep = False
        for seq in seqs:
            tools = [json.loads(x)["tool"] for x in seq]
            for i, t in enumerate(tools):
                if t in ("swap_rooms", "move_node", "move_node_to_cell") and "set_line" in tools[i + 1:]:
                    deep = True
        miss = []
        if len(seqs) < 2:
            miss.append(f"{len(seqs)} sequence(s) tried; a second, different sequence is untried "
                        f"(undo_last or restore, then another set of steps)")
        if not deep:
            miss.append("no sequence with swap_rooms, move_node or move_node_to_cell followed by set_line")
        return "; ".join(miss) or None

    def new_turn(self, text="", stop_reason=None, tool_calls=None):
        turn = {"n": len(self.tr["turns"]), "text": text, "stop_reason": stop_reason,
                "tool_calls": tool_calls or [], "results": []}
        self.tr["turns"].append(turn)
        return turn

    def call(self, name, params, why_call=None, call_id=None, turn=None):
        """One tool call. -> {"content": [blocks], "is_error": True} (is_error only on error).
        Sets `self.ended` on an accepted finish. Without `turn`, a one-call turn is added."""
        params = dict(params or {})
        if turn is None:
            turn = self.new_turn(tool_calls=[{"id": call_id, "name": name, "input": params,
                                              "why": why_call}])
        self.calls += 1
        res = {"id": call_id, "tool": name, "why": why_call, "accepted": False,
               "summary": None, "image": None}
        turn["results"].append(res)
        block = {}

        def err(text, summary=None):
            res["summary"] = summary or text
            block.update(is_error=True, content=[{"type": "text", "text": text}])

        EDIT_FREE = ("diagnose", "undo_last", "restore", "check")
        if name == "diagnose":
            ess, imp, plan = (params.get(k) for k in ("essential", "improvements", "plan"))
            ok = (isinstance(ess, list) and ess and isinstance(imp, list) and isinstance(plan, list) and plan
                  and all(isinstance(x, str) for x in ess + imp + plan))
            if not ok:
                self.bad += 1
                err("error: diagnose needs essential (non-empty list of strings), improvements (list) "
                    "and plan (non-empty list of strings)")
            else:
                d = {"essential": ess, "improvements": imp, "plan": plan}
                self.tr["diagnosis"] = d
                self.tr.setdefault("diagnoses", []).append(d)
                res.update(accepted=True, summary="diagnose recorded")
                block.update(content=[{"type": "text", "text": "Diagnosis recorded. Edit tools are open."}])
        elif self.enforce and name not in EDIT_FREE and not self.tr.get("diagnosis"):
            self.tr.setdefault("refusals", []).append({"kind": "diagnose", "text": name})
            err("Refused: call diagnose {essential, improvements, plan} first. No edit tool or finish "
                "is accepted before it.", f"refused {name}: diagnose first")
        elif name == "finish":
            reverted = self._end_sequence()
            st = params.get("status")
            prob = self._depth_problem() if st in ("stuck", "needs_topology") else None
            tight = None
            if self.enforce and st == "solved" and not self.margin_refused:
                tight = _tight_rooms(self.state["observation"], plan=self.state["plan"],
                                     spec=self.state["spec"])
            if st not in ("solved", "stuck", "needs_topology"):
                self.bad += 1
                err("error: status must be solved, stuck or needs_topology")
            elif self.enforce and prob and self.depth_refusals < 2:
                self.depth_refusals += 1
                self.tr.setdefault("refusals", []).append({"kind": "depth", "text": prob})
                err(f"Refused ({self.depth_refusals} of 2): {st} needs more tries. Untried: {prob}. "
                    f"Try that, or restore a saved state and try another sequence.",
                    f"refused finish {st}: {prob}")
            elif tight:
                self.margin_refused = True
                txt = ", ".join(f"{r} {m['side_margin_m']:+.2f} m" for r, m in tight.items())
                self.tr.setdefault("refusals", []).append({"kind": "margin", "text": txt})
                err(f"Refused (once): solved with rooms under the 0.10 m margin: {txt}. Fix them, or "
                    f"finish again to accept.", f"refused finish solved: {txt}")
            else:
                res.update(accepted=True, summary=f"finish {st}")
                self.tr["finish"] = {"status": st, "reason": params.get("reason"),
                                     "rooms": params.get("rooms") or []}
                self.ended = (st, str(params.get("reason") or ""))
                block.update(content=[{"type": "text", "text": f"finish {st} recorded"
                                       + (f". {reverted}" if reverted else "")}])
        elif name == "undo_last":
            if len(self.steps) <= (self.floor if self.agent_pass else self.n_rule):
                self.bad += 1
                err("error: no agent step to undo (rule steps stay)")
            else:
                self.bad += 1
                self._close_sequence()
                reverted = self._end_sequence()
                if reverted:                      # the whole sequence is gone: nothing left to undo
                    res.update(accepted=True, summary="undo_last: sequence reverted")
                    block.update(content=self._ok(reverted, [], [], res, None, None))
                    self._begin_sequence()
                    return block
                dropped = self.steps.pop()
                new = self._run(self.steps)
                fx, bk = _delta(self.state["sensors"], new["sensors"])
                self.state = new
                self._begin_sequence()
                res.update(accepted=True, summary=f"undid {dropped['tool']} "
                           f"{_compact(dropped.get('params'), 200)}")
                block.update(content=self._ok(res["summary"], fx, bk, res, None, None))
        elif name == "check":
            if not self.agent_pass:
                self.bad += 1
                err("error: check is for the agent pass only")
            else:
                reverted = self._end_sequence()
                self._begin_sequence()
                res.update(accepted=True, summary="check: sequence reverted" if reverted else "check")
                block.update(content=self._ok(reverted or "Check: no room lost access in this sequence. "
                                              "A new sequence starts from this state.", [], [], res, None, None))
        elif name == "restore":
            self.bad += 1
            to = params.get("to")
            if not self.agent_pass or to not in ("before_fix", "after_fix", "best"):
                err("error: restore needs `to`: before_fix, after_fix or best (agent pass only)")
            else:
                self._close_sequence()
                reverted = self._end_sequence()
                best = self._best_cand() if to == "best" else None
                if to == "before_fix":
                    steps, self.floor = [], 0
                elif to == "best" and best is not None:
                    steps, self.floor = [dict(x) for x in best[0]], self.n_rule
                else:
                    steps, self.floor = [dict(x) for x in self.after_fix_steps], self.n_rule
                new = self._run(steps)
                fx, bk = _delta(self.state["sensors"], new["sensors"])
                self.state, self.steps = new, steps
                self._begin_sequence()
                note = " (no state beats after_fix yet: restored after_fix)" if to == "best" and best is None else ""
                res.update(accepted=True, summary=f"restore {to}{note}")
                block.update(content=self._ok((reverted + " " if reverted else "") + res["summary"],
                                              fx, bk, res, None, None))
        else:
            step = {"tool": name, "params": params}
            why = None  # rejection reason (the model's `why` is why_call)
            try:
                new = self._run(self.steps + [step])
                if new["stopped_at"] is not None:
                    why = new["log"][-1].get("rejected") or "rejected"
            except Exception as exc:  # noqa: BLE001 - malformed params
                why = f"invalid step: {type(exc).__name__}: {exc}"
            if why is not None:
                self.bad += 1
                err(f"Rejected: {why}. The state is unchanged.", f"rejected: {why}")
            else:
                fx, bk = _delta(self.state["sensors"], new["sensors"])
                entry = new["log"][-1]
                self.state = new
                self.steps.append(step)
                self.cands.append(([dict(x) for x in self.steps], _summary(new["sensors"]),
                                   min_side_margin(new["observation"])))
                res.update(accepted=True, summary=f"{name} accepted; fixed {fx}; broken {bk}")
                lead = "Step accepted."
                if self.agent_pass and self.seq_state is not None:
                    pend = G.access_regression(self.seq_state["sensors"], new["sensors"])
                    if pend:
                        lead += (f" Open: {pend}. Repair it before the sequence ends (finish, restore, "
                                 f"undo_last or check), or the harness drops the sequence.")
                block.update(content=self._ok(lead, fx, bk, res,
                                              entry.get("changes"), entry.get("warnings")))
        return block

    def _ok(self, lead, fixed, broken, res, changes, warnings):
        return _ok_content(self.state, handover=None, lead=lead, fixed=fixed, broken=broken,
                           case=self.case, with_image=self.with_image, res=res,
                           add_image=self.add_image, changes=changes, warnings=warnings,
                           start_circ=self.start_circ,
                           requirements=self.base_inputs.get("requirements") or {})

    def limit(self):
        """-> (status, reason) when a call or bad-call limit is reached, else None."""
        if self.calls >= self.bud["max_tool_calls"]:
            return "budget", f"{self.calls} tool calls"
        if self.bad > self.bud["max_bad_calls"]:
            return "budget", f"{self.bad} undo_last or rejected calls"
        return None

    def finish_run(self, status, reason):
        tr = self.tr
        if self.done:
            return tr
        self.done = True
        if status == "solved" and tr.get("finish"):  # the harness checks a solved claim
            fails = _summary(self.state["sensors"])["failing"]
            tight = _tight_rooms(self.state["observation"], plan=self.state["plan"],
                                 spec=self.state["spec"])
            if fails or tight:
                tr["claimed_solved_false"] = True
                tr["finish"]["check"] = {"failing": fails, "rooms_under_margin": tight}
        steps, n_rule = self.steps, self.n_rule
        tr["status"], tr["reason"] = status, reason
        tr["model_steps_attempted"] = [dict(x) for x in steps[n_rule:]]
        if self.agent_pass and status != "no_handover":
            # A1: the best state replaces the revert.
            attempted = bool(self.cands)
            kept = self._keep_best()
            steps = self.steps
            tr["reverted"] = bool(attempted and kept == "after_fix")
            tr["agent_pass"]["kept"] = kept
            tr["agent_pass"]["sensors_final"] = _summary(self.state["sensors"])
            tr["agent_pass"]["rooms_under_margin"] = margin_note(self.state)
            tr.setdefault("audit", {})["final"] = audit_of(self.state, self.base_inputs)
        # Only a solved finish keeps the model's state; any other stop returns the rule's state.
        elif status != "solved" and len(steps) > n_rule:
            tr["reverted"] = True
            del steps[n_rule:]
            self.state = self.start_state
        tr["steps"] = list(steps)
        tr["final_sensors"] = _summary(self.state["sensors"])
        fx, bk = _delta(self.start_sensors, self.state["sensors"])
        tr["checks_fixed"], tr["checks_broken"] = fx, bk
        tr["wall_time_s"] = round(time.perf_counter() - self.t0, 3)
        if self.out_dir is not None:
            _write(tr, self.images, self.out_dir, self.case)
        else:  # no files written: image names would point nowhere
            if tr.get("initial"):
                tr["initial"]["image"] = None
            for t in tr["turns"]:
                for r in t["results"]:
                    r["image"] = None
        return tr


# -- the loop --------------------------------------------------------------------------

def best_partial(res):
    """The first search candidate (best score first) that passes more checks than the search's
    start state, breaks none and makes no room size worse (graph_tools.size_worse), or None."""
    if not res:
        return None

    def names(s):
        return {f["sensor"] for f in s["failing"]}
    s0 = res["start"]["sensors"]
    for c in res["candidates"]:
        s = c["sensors"]
        if s["passed"] > s0["passed"] and names(s) <= names(s0) and not G.size_worse(
                s0.get("shortfalls"), s.get("shortfalls")):
            return c
    return None


def run_no_model(base_inputs, case=None, search_opts=None, with_image=False, start_steps=None):
    """Rule and search, no model call (2026-11-20). -> (transcript, session). Status: no_handover
    (the rule left nothing failing), solved_by_search, or needs_model (the search did not pass).
    On needs_model the state is the best partial search result that improves on the rule's state
    (2026-11-24): more checks pass and no check that passed fails; else the rule's state. `search_opts` goes to placement_search.search (max_candidates,
    time_budget_s, max_depth). `start_steps`: steps already on the plan (edits); the rule starts
    from them and they head the returned steps. `session.state` holds the final plan, sensors and room_edges."""
    S = Session(base_inputs, with_image=with_image, case=case, use_search=True,
                search_opts=search_opts, start_steps=start_steps)
    first = S.start()
    if first is not None:
        part = best_partial(getattr(S, "search_result", None))
        why = "rule and search left a failing check; no model call"
        if part is not None:
            S.steps = S.steps + [dict(s) for s in part["steps"]]
            S.n_rule = S.tr["n_rule_steps"] = len(S.steps)   # steps made in code
            S.state = G.run_steps(base_inputs, S.steps)
            S.tr["steps"] = S.steps
            S.tr["search"]["partial"] = [dict(s) for s in part["steps"]]
            why += f"; best partial search result kept ({len(part['steps'])} step(s))"
        S.finish_run("needs_model", why)
    _hall_cleanup(S, base_inputs)
    return S.tr, S


def _hall_cleanup(S, base_inputs):
    """Hall cleanup pass (2026-11-25) after the rule and the search, on a passing unit too: absorb
    excess hall parts into the living or dining room they are open to (placement_search.hall_cleanup).
    Updates the session state, the steps and the transcript fields that name them; the status stays."""
    from .placement_search import hall_cleanup
    tr = S.tr
    steps, st, info = hall_cleanup(base_inputs, list(S.steps))
    tr["hall_cleanup"] = info
    if not info["kept"]:
        return
    S.steps = steps
    S.state = st
    S.n_rule = tr["n_rule_steps"] = len(steps)
    tr["steps"] = list(steps)
    tr["final_sensors"] = _summary(st["sensors"])
    tr["checks_fixed"], tr["checks_broken"] = _delta(S.start_sensors, st["sensors"])


def run(base_inputs, model, budget=None, with_image=True, use_rule=True, case=None,
        out_dir=None, model_name=None, use_search=True, search_opts=None, agent_pass=None):
    """`model=None`: rule and search only (status needs_model when the search does not pass).
    `agent_pass`: see Session (start from the plan after the fix, keep the best state)."""
    if model is None:
        return run_no_model(base_inputs, case, search_opts, with_image)[0]
    S = Session(base_inputs, budget, with_image, use_rule, case, out_dir,
                model_name or getattr(model, "name", None), use_search, search_opts,
                agent_pass=agent_pass)
    tr, bud = S.tr, S.bud
    first = S.start()
    if first is None:
        return tr
    messages = [{"role": "user", "content": first}]
    tools = _tools()

    while True:
        if tr["input_tokens"] >= bud["max_input_tokens"]:
            return S.finish_run("budget", f"input tokens {tr['input_tokens']} reached the limit")
        try:
            resp = model(SYSTEM_PROMPT, messages, tools)
        except Exception as exc:  # noqa: BLE001 - any model failure ends the run
            return S.finish_run("model_error", f"{type(exc).__name__}: {exc}")
        usage = resp.get("usage") or {}
        tr["input_tokens"] += int(usage.get("input_tokens") or 0)
        tr["output_tokens"] += int(usage.get("output_tokens") or 0)
        content = resp.get("content") or []
        text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        uses = [b for b in content if b.get("type") == "tool_use"]
        turn = S.new_turn(text, resp.get("stop_reason"),
                          [{"id": u.get("id"), "name": u.get("name"),
                            "input": _split_why(u.get("input"))[0],
                            "why": _split_why(u.get("input"))[1]} for u in uses])
        if not uses:
            return S.finish_run("no_tool_call", "the model replied without a tool call")
        messages.append({"role": "assistant", "content": content})
        results = []
        for u in uses:
            params, why_call = _split_why(u.get("input"))
            block = S.call(u.get("name"), params, why_call, call_id=u.get("id"), turn=turn)
            if S.ended:
                break
            block["type"], block["tool_use_id"] = "tool_result", u.get("id")
            results.append(block)
            if S.limit():
                break
        if S.ended:
            return S.finish_run(*S.ended)
        lim = S.limit()
        if lim:
            return S.finish_run(*lim)
        messages.append({"role": "user", "content": results})


def _first_text(handover, digest, n_rule, search_text=""):
    head = (f"The rule pass applied {n_rule} step(s) before you. Its handover is below."
            if n_rule or handover else "No rule pass ran. State is the unit as generated.")
    ho = "Handover: none." if handover is None else "Handover: " + _compact(handover, 2500)
    extra = f"\n\n{search_text}" if search_text else ""
    return f"{head}\n{ho}{extra}\n\nCurrent state:\n{digest}"


def _first_text_pass(handover, digest, fix_steps, before, after):
    def fails(x):
        return "; ".join(f"{f['sensor']} ({', '.join(f.get('failing_rooms') or [])})"
                         for f in x.get("failing") or []) or "none"
    head = (f"Fix placement (rule and search, no model) ran before you and applied {len(fix_steps)} "
            f"step(s). Plan before the fix: {before['passed']}/{before['total']} checks pass; "
            f"failing: {fails(before)}. Plan after the fix: {after['passed']}/{after['total']} pass; "
            f"failing: {fails(after)}. You start from the plan after the fix; the search already "
            f"ran, so do not expect a quick fix from it. The harness keeps the best state at the "
            f"end: more checks pass than after the fix, no check that passed now fails, no room "
            f"size worse. If none of your states qualifies, the plan after the fix stays. "
            f"Image 1 is the plan before the fix, image 2 the plan after it.")
    ho = "Handover: " + _compact(handover, 2500)
    return f"{head}\n{ho}\n\nCurrent state (after the fix):\n{digest}"


def _search_text(res):
    """Search results for the first message: the top 3 candidates that beat the start state.
    A candidate is a step list from the current state; you may build on it."""
    top = [c for c in res["candidates"] if c.get("improves")][:3]
    head = (f"Search results: code tried {res['evaluated']} step sequences of up to 2 moves "
            f"(each followed by the rule's repair) in {res['wall_s']} s; none passes all checks "
            f"with every room at margin 0.10 m.")
    if not top:
        return head + " None improves on the current state."
    lines = [head + " Best candidates (not applied; you may build on them):"]
    for i, c in enumerate(top, 1):
        sc = c["score"]
        fail = "; ".join(n for n in c["notes"] if n.startswith(("failing", "under margin"))) or "none"
        lines.append(f"{i}. steps {_compact(c['steps'], 900)}\n   sensors {sc['sensors_passed']}/"
                     f"{sc['sensors_total']}, gates_pass {str(sc['gates_pass']).lower()}, "
                     f"circulation {sc['circulation_m2']:g} m2; still failing: {fail}")
    return "\n".join(lines)


def _ok_content(state, handover, lead, fixed, broken, case, with_image, res, add_image,
                changes, warnings, start_circ=None, requirements=None):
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
    lines.append("Current state:\n" + _state_text(state, handover, start_circ, requirements))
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
    return _summary(G.run_steps(base_inputs, transcript["steps"],
                                access_guard=not transcript.get("agent_pass"))["sensors"])
