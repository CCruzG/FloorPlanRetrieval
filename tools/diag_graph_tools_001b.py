"""Graph tools demonstration (2026-11-18): 001b rank 1, expanded nodes. A hand-written rule
reads `observe` and proposes set_t steps that raise the rooms failing min_room_size above
their minimum edge. Output: data/outputs/diagnostics/graph_tools_001b_2026-11-18.md.

Rule (per round, rooms in id order): a room that fails min_room_size and has min_side_m <
min_edge_m is short along its smaller bbox axis a. The walls of axis a that have the room as an
end node, on a free line, are candidates; the first by id is taken, and moves away from the
room's node (sign of wall coordinate minus node position). Every non-degenerate wall on that
line is set so that it moves by deficit + 0.02 m (so the line, which moves by the mean, moves by
that amount). Stops when min_room_size passes, after 6 rounds, or at a rejected step.
"""
import json
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"
OUT = REPO / "data/outputs/diagnostics/graph_tools_001b_2026-11-18.md"
MARGIN_M = 0.02


def load_inputs(name="test_boundary_001b", rank=1):
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(NPZ), data_dir=str(DATA),
                                               logger=logging.getLogger("t"))
    e = {x["name"]: x for x in json.load(open(LIB))}[name]
    B = [[v["x"], v["y"]] for v in e["vertices"]]
    ent = [e["entrance"]["x"], e["entrance"]["y"]]
    te = [{"edge_index": i, "type": t} for i, t in enumerate(e.get("edgeTypes") or []) if t]
    req = e.get("requirements") or {}
    r = S.app.test_client().post("/retrieve", json={
        "boundary": B, "entrance_point": ent, "requirements": req, "topn": rank,
        "typed_edges": te}).get_json()
    return {"fp": r["plans"][rank - 1], "boundary": B, "entrance_point": ent,
            "typed_edges": te, "requirements": req}


def propose(obs, spec):
    """-> list of set_t steps for the first room the rule can act on, or []."""
    from packages.floorplan_core.graph_tools import wall_coordinate
    m_per = obs["units"]["m_per_unit"]
    pos = {str(n["id"]): n["pos"] for n in spec["nodes"]}
    edge_of = {w["id"]: e for e in spec["adjacencies"] for w in e.get("walls") or []}
    fails = {rid for c in obs["sensors"]["failing"] if c["sensor"] == "min_room_size"
             for rid in c["failing_rooms"]}
    for rid in sorted(fails):
        r = obs["rooms"][rid]
        if r["min_side_m"] is None or r["min_edge_m"] is None or r["min_side_m"] >= r["min_edge_m"]:
            continue
        a = "x" if r["bbox_m"][0] < r["bbox_m"][1] else "y"       # short along x: widen by an x wall
        ai = 0 if a == "x" else 1
        deficit_u = (r["min_edge_m"] - r["min_side_m"] + MARGIN_M) / m_per
        for w in sorted(obs["walls"], key=lambda w: str(w["id"])):
            if w["axis"] != a or w["degenerate"] or w["fixed"] or rid not in map(str, w["pair"]):
                continue
            sign = 1.0 if w["coord"] > pos[rid][ai] else -1.0
            steps = []
            for x in sorted(obs["walls"], key=lambda x: str(x["id"])):
                if x["line"] != w["line"] or x["axis"] != a or x["degenerate"]:
                    continue
                e = edge_of[x["id"]]
                pu, pv = pos[str(e["u"])][ai], pos[str(e["v"])][ai]
                t = (x["coord"] + sign * deficit_u - pu) / (pv - pu)
                steps.append({"tool": "set_t", "params": {"wall": x["id"], "t": round(t, 6)}})
            return steps, rid, w["line"], sign
    return [], None, None, None


def main():
    from packages.floorplan_core import graph_tools as G
    inp = load_inputs()
    base = G.run_steps(inp, [])
    steps_all, rounds = [], []
    cur = base
    for k in range(6):
        prop, rid, line, sign = propose(cur["observation"], cur["spec"])
        if not prop:
            break
        new = G.run_steps(inp, steps_all + prop)
        rounds.append({"room": rid, "line": line, "direction": sign, "steps": prop,
                       "log": new["log"][len(steps_all):], "stopped_at": new["stopped_at"]})
        if new["stopped_at"] is not None:
            break
        steps_all += prop
        cur = new
    final = G.run_steps(inp, steps_all)

    def rows(o):
        out = []
        for rid, r in o["rooms"].items():
            out.append(f"| {rid} | {r['label']} | {r['area_m2']} | {r['bbox_m']} | {r['min_side_m']} | "
                       f"{r['min_edge_m']} | {r['min_area_m2']} | {r['size_ratio']} | "
                       f"{', '.join(f['sensor'] for f in r['failing']) or '-'} |")
        return "\n".join(out)

    def srow(o):
        s = o["sensors"]
        return f"{s['passed']}/{s['total']}, gates_pass {s['gates_pass']}; failing: " + \
            "; ".join(f"{c['sensor']} {c['failing_rooms']}" for c in s["failing"])

    hdr = "| room | label | area m2 | bbox m (x, y) | min side m | min edge m | min area m2 | size ratio | failing |\n|---|---|---|---|---|---|---|---|---|"
    md = ["# Graph tools demonstration, 001b rank 1 (2026-11-18)", "",
          "Plan: test_boundary_001b, retrieval rank 1, expanded nodes, relative realiser. "
          "Steps chosen by a hand-written rule from `observe` (tools/diag_graph_tools_001b.py).", "",
          "## Rule", "",
          "A room that fails min_room_size and has min_side_m < min_edge_m is short along its smaller bbox axis. "
          "The walls of the other axis that have the room as an end node, on a free line, are candidates. "
          "The first by id is taken. Every non-degenerate wall on its line is set to move by the deficit plus "
          f"{MARGIN_M} m, away from the room's node. The rule repeats until min_room_size passes or 6 rounds.", "",
          "## Steps", ""]
    for i, rd in enumerate(rounds):
        md.append(f"Round {i + 1}: room {rd['room']}, line {rd['line']}, direction {'+' if rd['direction'] > 0 else '-'}")
        for st, lg in zip(rd["steps"], rd["log"]):
            ch = [c for c in lg["changes"] if c["kind"] == "wall_t"]
            md.append(f"- set_t {st['params']['wall']} t {ch[0]['from']:.4f} -> {st['params']['t']:.4f}"
                      f" ; rejected: {lg['rejected']} ; warnings: {lg['warnings']} ; "
                      f"sensors {lg['sensors']['passed']}/{lg['sensors']['total'] if lg.get('sensors') else '-'}"
                      if lg.get("sensors") else f"- set_t {st['params']}: rejected {lg['rejected']}")
        md.append("")
    md += ["Steps as JSON:", "", "```json", json.dumps(steps_all, indent=1), "```", "",
           "## Sensors", "", f"- before: {srow(base['observation'])}",
           f"- after: {srow(final['observation'])}", "",
           "## Rooms before", "", hdr, rows(base["observation"]), "",
           "## Rooms after", "", hdr, rows(final["observation"]), ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(md))
    print(OUT)
    print("before", srow(base["observation"]))
    print("after ", srow(final["observation"]))
    print(json.dumps(steps_all))


if __name__ == "__main__":
    main()
