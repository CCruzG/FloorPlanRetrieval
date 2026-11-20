"""Rooms judged independently, direct adjacency by node (2026-11-20). Measurement only.

Proposed sensor rule, wrapped inside this script (topo_sensors.py is not edited):
  R1 min_room_size: a /primary node is judged on its own polygon, not its id-prefix group; the
     living + open-kitchen joint judgement needs a direct open edge between the two primary (or
     sole) nodes; a link through a hallway or /circ node does not count.
  R2 daylight: a habitable room passes with its own intake, or a direct open edge to a habitable
     room with its own intake. Hallway, corridor and /circ nodes pass nothing. One hop.
  R3 room_depth: a room with its own intake is judged alone. One without is judged (its own
     polygon) against the intakes of the habitable rooms directly joined to it by an open edge.
     The 9 m limit applies only when a kitchen and a living or dining room in that set share
     an open edge directly.
The current run_sensors result is returned unchanged; the proposed verdicts are computed beside it
from the same context and recorded.

  PYTHONHASHSEED=0 .venv/bin/python tools/diag_independent_rooms.py [--n 300] [--cpsat 0]
Output: data/outputs/diagnostics/independent_rooms_2026-11-20.md (+ .json)
"""
import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["REALISER"] = "grid"          # as gate_all.ENV: the placement gate pins the grid realiser
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import numpy as np  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import LineString, Polygon as SPoly  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from packages.floorplan_core import topo_sensors as T  # noqa: E402

OUT_MD = REPO / "data/outputs/diagnostics/independent_rooms_2026-11-20.md"
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
RULES = {"R1": "min_room_size", "R2": "daylight", "R3": "room_depth"}
LIVING_DINING = {"living", "living_room", "dining"}


# -- node helpers ----------------------------------------------------------------------

def transit_node(rid):
    """Hallway arm / circ node of a node-expanded plan: any slash id that is not /primary."""
    return isinstance(rid, str) and "/" in rid and not rid.endswith("/primary")


def habitable_ids(ctx):
    lab = ctx["label_by_id"]
    return [r for r in lab if lab[r] in T.HABITABLE and not transit_node(r)]


def open_neighbours(ctx, hab):
    """{room: set of habitable rooms directly joined by an open edge}. Edges to hallway or /circ
    nodes are not followed (those nodes are not in `hab`)."""
    hs = set(hab)
    nb = {r: set() for r in hab}
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if u in hs and v in hs and u != v and T._is_open_edge(ctx, e, u, v):
            nb[u].add(v)
            nb[v].add(u)
    return nb


# -- R2 daylight -----------------------------------------------------------------------

def alt_daylight(ctx):
    ink = T._balcony_intakes(ctx)
    hab = habitable_ids(ctx)
    nb = open_neighbours(ctx, hab)

    def own(r):
        bw = max((ed.get("width_m", 0.0) for ed in T._external_edges(ctx, r)), default=0.0)
        iw = max((math.hypot(s[0][0] - s[1][0], s[0][1] - s[1][1]) for s in ink.get(r, [])), default=0.0)
        return bw >= T.WINDOW_MIN_WIDTH_M or iw > 0

    lit = {r: own(r) for r in hab}
    failing = [r for r in hab if not (lit[r] or any(lit[n] for n in nb[r]))]
    return {"ok": not failing, "failing_rooms": failing}


# -- R3 room depth ---------------------------------------------------------------------

def _depth_alt_unit(ctx, judged, windows, limit_m):
    """Uncovered area (m2) of the judged room's own polygon beyond limit_m of the nearest intake."""
    k = ctx["mm"] / 1000.0
    poly = SPoly([(x * k, y * k) for x, y in ctx["poly_by_id"][judged]]).buffer(0)
    tg = [LineString(s) for s in windows]
    cover = unary_union([g.buffer(limit_m, 64) for g in tg])
    return poly.difference(cover).area


def alt_depth(ctx):
    boundary = ctx["target_boundary"]
    if not boundary or len(boundary) < 3:
        return {"ok": True, "failing_rooms": []}
    segs = T._own_segments(ctx)
    ink = T._balcony_intakes(ctx)
    lab = ctx["label_by_id"]
    hab = [r for r in habitable_ids(ctx) if r in ctx["poly_by_id"]]
    nb = open_neighbours(ctx, hab)
    win = {r: list(segs.get(r, [])) + list(ink.get(r, [])) for r in hab}
    failing = []
    for r in hab:
        if win[r]:
            w, limit = win[r], T.DEPTH_SINGLE_MM / 1000.0
        else:
            w = [s for n in nb[r] for s in win[n]]
            if not w:
                continue                                  # daylight owns it
            group = {r} | nb[r]
            ldk = any(lab[a] == "kitchen" and lab[b] in LIVING_DINING
                      for a in group for b in nb[a] if b in group)
            limit = (T.DEPTH_OPENPLAN_LDK_MM if ldk else T.DEPTH_SINGLE_MM) / 1000.0
        if _depth_alt_unit(ctx, r, w, limit) > 0.01:
            failing.append(r)
    return {"ok": not failing, "failing_rooms": failing}


# -- R1 min room size: the module's own source, three substitutions -------------------------

def _build_alt_min():
    ns = dict(T.__dict__)
    ns["_transit_node"] = transit_node
    src_links = inspect.getsource(T._open_kitchen_links).replace(
        "def _open_kitchen_links", "def _alt_links")
    old = "        if not _is_open_edge(ctx, e, u, v):\n            continue\n"
    assert src_links.count(old) == 1
    src_links = src_links.replace(old, old + "        if _transit_node(u) or _transit_node(v):\n            continue\n")
    src = inspect.getsource(T.check_min_room_size)
    subs = [("links = _open_kitchen_links(ctx, groups)", "links = _alt_links(ctx, groups)"),
            ("mem = groups.get(base) or [base]", "mem = [primary_of.get(base, base)]"),
            ('members = groups[rid.split("/", 1)[0]]', "members = [rid]")]
    for a, b in subs:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    exec(src_links, ns)
    exec(src, ns)
    return ns["check_min_room_size"]


ALT_MIN = _build_alt_min()



# -- variant 2 (2026-11-20): a /circ arm belongs to its own room ----------------------------
# Room = id-prefix group. Separate hallway room = group whose primary/sole node is a hallway or
# corridor. Directly joined = any node of one room shares an open edge with any node of the other.
# R1' equals the current check: _open_kitchen_links already pairs kitchen and living GROUPS by a
# direct open edge between any of their nodes and never follows a hallway room, so it is run as is.

def group_map(ctx):
    g = {}
    for rid in ctx["label_by_id"]:
        g.setdefault(T._group_base(rid), []).append(rid)
    return g


def group_label(ctx, base, groups):
    ids = groups[base]
    for cand in (base, base + "/primary"):
        if cand in ids:
            return ctx["label_by_id"].get(cand)
    return None


def separate_hallways(ctx):
    gm = group_map(ctx)
    return [b for b in gm if group_label(ctx, b, gm) in ("hallway", "corridor")]


def v2_rooms(ctx):
    gm = group_map(ctx)
    hab = [b for b in gm if group_label(ctx, b, gm) in T.HABITABLE]
    hs = set(hab)
    nb = {b: set() for b in hab}
    for e in ctx["plan"].get("edges") or []:
        u, v = e.get("u"), e.get("v")
        if u in ctx["label_by_id"] and v in ctx["label_by_id"] and T._is_open_edge(ctx, e, u, v):
            bu, bv = T._group_base(u), T._group_base(v)
            if bu != bv and bu in hs and bv in hs:
                nb[bu].add(bv)
                nb[bv].add(bu)
    return gm, hab, nb


def _prim(gm, b):
    return b if b in gm[b] else (b + "/primary" if (b + "/primary") in gm[b] else gm[b][0])


def alt2_min(ctx):
    return T.check_min_room_size(ctx)


def alt2_daylight(ctx):
    ink = T._balcony_intakes(ctx)
    gm, hab, nb = v2_rooms(ctx)

    def own(b):
        for r in gm[b]:
            bw = max((ed.get("width_m", 0.0) for ed in T._external_edges(ctx, r)), default=0.0)
            iw = max((math.hypot(s[0][0] - s[1][0], s[0][1] - s[1][1]) for s in ink.get(r, [])), default=0.0)
            if bw >= T.WINDOW_MIN_WIDTH_M or iw > 0:
                return True
        return False

    lit = {b: own(b) for b in hab}
    failing = [_prim(gm, b) for b in hab if not (lit[b] or any(lit[n] for n in nb[b]))]
    return {"ok": not failing, "failing_rooms": failing}


def alt2_depth(ctx):
    boundary = ctx["target_boundary"]
    if not boundary or len(boundary) < 3:
        return {"ok": True, "failing_rooms": []}
    segs = T._own_segments(ctx)
    ink = T._balcony_intakes(ctx)
    gm, hab, nb = v2_rooms(ctx)
    k = ctx["mm"] / 1000.0
    lab = {b: group_label(ctx, b, gm) for b in hab}
    win = {b: [s for r in gm[b] for s in list(segs.get(r, [])) + list(ink.get(r, []))] for b in hab}
    failing = []
    for b in hab:
        polys = [SPoly([(x * k, y * k) for x, y in ctx["poly_by_id"][r]]).buffer(0)
                 for r in gm[b] if r in ctx["poly_by_id"]]
        if not polys:
            continue
        if win[b]:
            w, limit = win[b], T.DEPTH_SINGLE_MM / 1000.0
        else:
            w = [s for n in nb[b] for s in win[n]]
            if not w:
                continue
            group = {b} | nb[b]
            ldk = any(lab[a] == "kitchen" and lab[c] in LIVING_DINING
                      for a in group for c in nb[a] if c in group)
            limit = (T.DEPTH_OPENPLAN_LDK_MM if ldk else T.DEPTH_SINGLE_MM) / 1000.0
        cover = unary_union([LineString(s).buffer(limit, 64) for s in w])
        if unary_union(polys).difference(cover).area > 0.01:
            failing.append(_prim(gm, b))
    return {"ok": not failing, "failing_rooms": failing}


VARIANT = 1

# -- recording wrapper -----------------------------------------------------------------

REC = []
ENABLED = False
_orig_run = T.run_sensors


def _verdict(res):
    return {"ok": bool(res["ok"]), "failing_rooms": [str(x) for x in res.get("failing_rooms") or []]}


def patched_run_sensors(plan, room_edges, requirements=None, target_boundary=None, spec=None, layer=None):
    out = _orig_run(plan, room_edges, requirements, target_boundary, spec, layer)
    if ENABLED and layer == "geometry":
        ctx = T._build_ctx(plan, room_edges, requirements, target_boundary, spec)
        fm, fd, fr = ((ALT_MIN, alt_daylight, alt_depth) if VARIANT == 1
                      else (alt2_min, alt2_daylight, alt2_depth))
        alt = {"min_room_size": _verdict(fm(ctx)), "daylight": _verdict(fd(ctx)),
               "room_depth": _verdict(fr(ctx))}
        REC.append({"hallways": len(separate_hallways(ctx)),
                    "cur": {c["sensor"]: {"ok": bool(c["ok"]), "kind": c["kind"],
                                          "failing_rooms": [str(x) for x in c.get("failing_rooms") or []]}
                            for c in out["checks"]},
                    "alt": alt})
    return out


T.run_sensors = patched_run_sensors


def last_record(mark):
    return REC[-1] if len(REC) > mark else None


# -- scoring ---------------------------------------------------------------------------

def gates(rec, use_alt):
    """gates_pass with the sensors in use_alt replaced by their proposed verdicts."""
    ok = True
    for name, c in rec["cur"].items():
        if c["kind"] != "hard":
            continue
        v = rec["alt"][name]["ok"] if name in use_alt else c["ok"]
        ok = ok and v
    return ok


def classify(rec, sensors):
    """-> (pass_to_fail, fail_to_pass, gates_changed) booleans for the sensors in `sensors`."""
    p2f = any(rec["cur"][s]["ok"] and not rec["alt"][s]["ok"] for s in sensors if s in rec["cur"])
    f2p = any((not rec["cur"][s]["ok"]) and rec["alt"][s]["ok"] for s in sensors if s in rec["cur"])
    g = gates(rec, set(sensors)) != gates(rec, set())
    return p2f, f2p, g


CELLS = [("R1", ["min_room_size"]), ("R2", ["daylight"]), ("R3", ["room_depth"]),
         ("R1+R2+R3", ["min_room_size", "daylight", "room_depth"])]


def summarise(items):
    """items: [(plan_key, rec)] -> {cell: {n, p2f, f2p, gates, ids...}}"""
    out = {}
    for name, sens in CELLS:
        c = {"n": len(items), "p2f": [], "f2p": [], "gates": []}
        for key, rec in items:
            a, b, g = classify(rec, sens)
            if a:
                c["p2f"].append(key)
            if b:
                c["f2p"].append(key)
            if g:
                c["gates"].append(key)
        out[name] = c
    return out


def hall_line(items):
    tot = sum(r.get("hallways", 0) for _, r in items)
    withh = sum(1 for _, r in items if r.get("hallways", 0))
    return f"Separate hallway rooms (not /circ arms): {tot} in {withh} of {len(items)} plan variants."


def table(summ, title):
    L = [f"### {title}", "", "| rule | plans | pass->fail | fail->pass | gates_pass changes |", "|---|---|---|---|---|"]
    for name, _ in CELLS:
        c = summ[name]
        L.append(f"| {name} | {c['n']} | {len(c['p2f'])} | {len(c['f2p'])} | {len(c['gates'])} |")
    L.append("")
    for name, _ in CELLS:
        c = summ[name]
        for lab, k in (("pass->fail", "p2f"), ("fail->pass", "f2p"), ("gates_pass change", "gates")):
            ids = c[k]
            if ids:
                more = f" (+{len(ids) - 20} more)" if len(ids) > 20 else ""
                L.append(f"- {name} {lab}: {', '.join(ids[:20])}{more}")
    L.append("")
    return L


# -- sets ------------------------------------------------------------------------------

def run_placement_gate():
    import tools.diag_placement_topology as P
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    from tools.gate_common import patch_solver
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(REPO / "data/index/rplan_index_v5.npz"),
                                               data_dir=str(S.RPLAN_DATASET_DIR), logger=S.logger)
    patch_solver(1, 1.0)
    client = S.app.test_client()
    items, notes = [], []
    global ENABLED
    for entry in P.load_targets():
        boundary, ent, typed, req = P.entry_to_request_parts(entry)
        if not P._orthogonal(boundary):
            continue
        plans = client.post("/retrieve", json={"boundary": boundary, "entrance_point": ent,
                            "requirements": req, "topn": P.TOPN, "typed_edges": typed}).get_json()["plans"][:P.TOPN]
        for rank, fp in enumerate(plans, 1):
            for mode, expand in P.RUNS:
                mark = len(REC)
                ENABLED = True
                g = client.post("/generate", json={"fp": fp, "boundary": boundary, "entrance_point": ent,
                                "typed_edges": typed, "requirements": req, "mm_per_unit": P.MM_PER_UNIT,
                                "core_placement": mode, "expand_nodes": expand}).get_json()
                ENABLED = False
                key = f"{entry['name']}#{rank}/{P.mode_label(mode, expand)}"
                if len(REC) - mark != 1:
                    notes.append(f"{key}: {len(REC) - mark} sensor runs recorded (last used)")
                rec = last_record(mark)
                if rec:
                    items.append((key, rec))
    return items, notes


def run_dev(n, n_cpsat):
    from packages.floorplan_core.generate import generate
    from packages.floorplan_core.node_graph import build_node_graph, expand_plan
    from packages.floorplan_core.spec import build_options, spec_problems
    from packages.floorplan_core.topo_signature import exact_room_edges
    import diag_round_trip as RT
    ids = json.loads((REPO / "data/outputs/gates/plan_sets.json").read_text())["dev"]
    global ENABLED
    items, errors, invalid = [], [], 0
    t0 = time.time()
    for placement, cnt in ((False, n), ("cpsat", n_cpsat)):
        if cnt <= 0:
            continue
        options = build_options(core_placement=placement, cpsat_workers=1, cpsat_det_time=1.0)
        for i, pid in enumerate(ids[:cnt]):
            plan = json.loads((DATA / f"{pid}.json").read_text())
            try:
                for vname, p in (("rooms", plan), ("nodes", expand_plan(plan, build_node_graph(plan)))):
                    for kind, spec in RT.specs_for(p):
                        if spec_problems(spec):
                            invalid += 1
                            continue
                        g = generate(spec, options)
                        edges = exact_room_edges(g, spec["boundary"], spec["edge_types"])
                        mark = len(REC)
                        ENABLED = True
                        T.run_sensors(g, edges, requirements=None, target_boundary=spec["boundary"],
                                      spec=spec, layer="geometry")
                        ENABLED = False
                        items.append((f"{pid}:{vname}/{kind}/{'cpsat' if placement else 'off'}", REC[-1]))
            except Exception as exc:  # noqa: BLE001
                ENABLED = False
                errors.append(f"{pid}: {exc!r}"[:160])
            if i % 25 == 0:
                print(f"dev {placement} {i}/{cnt} {time.time() - t0:.0f}s", flush=True)
    return items, errors, invalid


def run_agent_cases():
    import run_placement_agent as A
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_rule import rule_pass
    global ENABLED
    inputs = A.build_cases(A.CASES)
    out, extra = {}, None
    extra_steps = [{"tool": "swap_rooms", "params": {"a": "r_3", "b": "r_2"}},
                   {"tool": "set_connection", "params": {"u": "r_3", "v": "r_0/circ1", "type": "open"}},
                   {"tool": "set_line", "params": {"line": "y1", "coord_m": 8.36}}]
    for name in A.CASES:
        r = rule_pass(inputs[name])
        mark = len(REC)
        ENABLED = True
        res = G.run_steps(inputs[name], r["steps"])
        ENABLED = False
        out[name] = {"steps": len(r["steps"]), "rec": last_record(mark), "stopped": res["stopped_at"]}
        if name == "001b":
            mark = len(REC)
            ENABLED = True
            res2 = G.run_steps(inputs[name], r["steps"] + extra_steps)
            ENABLED = False
            extra = {"rec": last_record(mark), "stopped": res2["stopped_at"],
                     "log": [{k: x.get(k) for k in ("step", "tool", "params", "rejected")} for x in res2["log"][-3:]],
                     "n_rule_steps": len(r["steps"])}
    return out, extra


def verdict_rows(rec, title):
    L = [f"#### {title}", "", "| sensor | current | proposed | rooms failing now | rooms failing proposed |",
         "|---|---|---|---|---|"]
    for s in ("min_room_size", "daylight", "room_depth"):
        c, a = rec["cur"][s], rec["alt"][s]
        L.append(f"| {s} | {'pass' if c['ok'] else 'FAIL'} | {'pass' if a['ok'] else 'FAIL'} | "
                 f"{', '.join(c['failing_rooms']) or '-'} | {', '.join(a['failing_rooms']) or '-'} |")
    others = ", ".join(f"{k} {'pass' if v['ok'] else 'FAIL'}" for k, v in rec["cur"].items()
                       if k not in ("min_room_size", "daylight", "room_depth"))
    L += ["", f"Other sensors (unchanged): {others}. gates_pass current {gates(rec, set())}, "
          f"proposed (all three) {gates(rec, {'min_room_size', 'daylight', 'room_depth'})}.", ""]
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cpsat", type=int, default=0, help="also the first N dev plans with cpsat placement")
    ap.add_argument("--skip", action="append", default=[], choices=["placement", "dev", "agent"])
    ap.add_argument("--variant", type=int, default=1, choices=[1, 2],
                    help="1 = /circ arms are not part of the room (first run); 2 = arm belongs to its room "
                         "(appends a section to the md)")
    a = ap.parse_args()
    global VARIANT
    VARIANT = a.variant
    t0 = time.time()
    md = ["# Rooms judged independently, 2026-11-20", "",
          "Measurement of the proposed rule R1/R2/R3 (see tools/diag_independent_rooms.py docstring). "
          "topo_sensors.py unchanged; baselines unchanged. Grid realiser (REALISER=grid), PYTHONHASHSEED=0. "
          "Verdict = sensor ok flag; 'plans' = generated plan variants checked.", ""]
    if VARIANT == 2:
        md = ["## Revised rule: a /circ arm is part of its own room", "",
              "Room = id-prefix group. Separate hallway room = group whose primary or sole node is a hallway or "
              "corridor. Directly joined = any node of one room shares an open edge with any node of the other. "
              "R1' is the current check unchanged (see docstring of alt2_min). R2' and R3' judge rooms as groups, "
              "one hop, separate hallway rooms never followed. R3' judges a room with its own intake alone on the "
              "union of all its nodes. Plans and sets as in the first section.", ""]
    raw = {}
    if "placement" not in a.skip:
        items, notes = run_placement_gate()
        s = summarise(items)
        raw["placement"] = s
        md += ["## Placement gate plans", "", "6 boundaries x top 3 x (off, cpsat, cpsat_dim) x (rooms, nodes); "
               "orthogonal boundaries only, as the gate.", ""]
        md += table(s, "All variants")
        md += [hall_line(items), ""]
        nodes = [(k, r) for k, r in items if "nodes+" in k]
        md += table(summarise(nodes), "Node-expanded variants only")
        md += [f"Note: {x}" for x in notes] + [""]
        print("placement done", f"{time.time() - t0:.0f}s", flush=True)
    if "dev" not in a.skip:
        items, errors, invalid = run_dev(a.n, a.cpsat)
        s = summarise(items)
        raw["dev"] = s
        md += [f"## Dev plans (first {a.n} of plan_sets dev" + (f", plus {a.cpsat} with cpsat" if a.cpsat else "") + ")", "",
               "Per plan: rooms and nodes x describe and identity, placement off, as round_trip_dev; sensors on the "
               f"generated plan. Invalid specs skipped: {invalid}. Errors: {len(errors)}.", ""]
        md += table(s, "All variants")
        md += [hall_line(items), ""]
        md += table(summarise([(k, r) for k, r in items if ":nodes/" in k]), "Node-expanded variants only")
        md += [f"Error: {e}" for e in errors[:10]] + [""]
        print("dev done", f"{time.time() - t0:.0f}s", flush=True)
    if "agent" not in a.skip:
        cases, extra = run_agent_cases()
        md += ["## Agent cases (state after rule_pass)", ""]
        for name, c in cases.items():
            md += verdict_rows(c["rec"], f"{name} ({c['steps']} rule steps; separate hallway rooms {c['rec']['hallways']})")
        if extra:
            md += ["## 001b with extra steps", "",
                   "Rule steps, then swap_rooms r_3/r_2; set_connection r_3 - r_0/circ1 open; set_line y1 8.36. "
                   f"stopped_at: {extra['stopped']} (None = all applied). Last three log rows: "
                   f"{json.dumps(extra['log'], default=str)}", ""]
            md += verdict_rows(extra["rec"], "001b after extra steps")
        raw["agent"] = {k: v["rec"] for k, v in cases.items()}
        raw["extra"] = extra
    md += [f"Run time: {time.time() - t0:.0f} s.", ""]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    if VARIANT == 2:
        old = OUT_MD.read_text()
        old = old.split("\n## Revised rule")[0].rstrip("\n") + "\n\n"
        OUT_MD.write_text(old + "\n".join(md))
        out_json = OUT_MD.with_name(OUT_MD.stem + "_v2.json")
    else:
        OUT_MD.write_text("\n".join(md))
        out_json = OUT_MD.with_suffix(".json")
    out_json.write_text(json.dumps(raw, indent=1, default=str))
    print("wrote", OUT_MD, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
