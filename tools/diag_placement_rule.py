"""Placement rule demonstration (2026-11-19): rule_pass on 001b rank 1, 005b rank 1 and the
three units of test-plate-002 (relative realiser, as realiser_compare_plate002 composes).
Output: data/outputs/diagnostics/placement_rule_2026-11-19.md."""
import json
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"
OUT = REPO / "data/outputs/diagnostics/placement_rule_2026-11-19.md"


def load_server():
    from apps.api import server as S
    from packages.floorplan_core.index_store import build_index_store_from_npz
    S.INDEX_STORE = build_index_store_from_npz(npz_path=str(NPZ), data_dir=str(DATA),
                                               logger=logging.getLogger("t"))
    return S


def boundary_inputs(S, name, rank=1):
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


def plate_inputs(S, plate_id="test-plate-002", mix=None):
    from packages.floor_plate_design import compose
    from packages.floorplan_core.retrieval import run_retrieval
    mix = mix or {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 1}
    asm, err = S._assemble_from_body({"plate_id": plate_id, "mix": mix})
    assert err is None and asm["status"] == "ok", asm
    got = {}

    def retrieve(boundary, entrance, typed_edges, requirements, topn):
        ng = S._node_graphs() if os.environ.get("NODE_DAYLIGHT", "1") == "1" else None
        p = run_retrieval(index_store=S.INDEX_STORE, boundary=[[x, y, 0, 0] for x, y in boundary],
                          entrance_point=entrance, requirements=requirements, topn=topn,
                          shape_w=1.0, ent_w=2.0, room_w=1.0, logger=S.logger,
                          typed_edges=typed_edges, node_graphs=ng)
        return p.get("plans") or []

    def generate(fp, boundary, entrance, typed_edges, requirements, options):
        # The first call per unit is rank 1; compose_unit then tries lower ranks (1c). These inputs
        # stay rank 1, the case the recorded transcripts and baselines were made on.
        got.setdefault(json.dumps(boundary), {
            "fp": fp, "boundary": boundary, "entrance_point": entrance,
            "typed_edges": typed_edges, "requirements": requirements})
        g = S._generate_plan(fp, boundary, entrance, typed_edges=typed_edges,
                             requirements=requirements, **options)
        return {**g["plan"], "room_edges": g["room_edges"], "sensors": g["sensors"]}

    compose.compose_plate(asm, retrieve, generate, {"realiser": "relative"}, balcony=False)
    return list(got.values())


def cases(S):
    out = [("001b rank 1", boundary_inputs(S, "test_boundary_001b")),
           ("005b rank 1", boundary_inputs(S, "test_boundary_005b"))]
    for i, inp in enumerate(plate_inputs(S)):
        out.append((f"plate-002 u{i + 1}", inp))
    return out


def sline(s):
    return f"{s['passed']}/{s['total']}" + ("; failing " + ", ".join(
        f"{c['sensor']} {c['failing_rooms']}" for c in s["failing"]) if s["failing"] else "")


def main():
    from packages.floorplan_core.placement_rule import rule_pass
    S = load_server()
    md = ["# Placement rule, 2026-11-19", "",
          "`rule_pass` (packages/floorplan_core/placement_rule.py), margin_m 0.10, max_rounds 6, choose best. Steps are applied only when they fix a room; partial moves are suggestions. "
          "Relative realiser. Script: tools/diag_placement_rule.py.", ""]
    rows = []
    for name, inp in cases(S):
        r = rule_pass(inp)
        h = r["handover"]
        md += [f"## {name}", "", f"- before: {sline(r['sensors_before'])}",
               f"- after: {sline(r['sensors_after'])}",
               f"- handover: {h['reason'] if h else 'none'}; rooms {h['rooms'] if h else '-'}; "
               f"detail {json.dumps(h['detail'], default=str) if h else '-'}", ""]
        for e in r["log"]:
            md.append(f"Round {e['round']}: " + "; ".join(
                f"{c['wall']} ({c['room']}, {c['line']}) " + (f"rejected {c['rejected']['why']} {c['rejected']['rooms']}"
                                                              if c["rejected"] else f"gain {c['gain']}")
                for c in e["candidates"]))
            if e.get("chosen"):
                md.append(f"- chosen {e['chosen']['wall']} on {e['chosen']['line']}")
        sg = (h or {}).get("suggestions") or []
        md += ["", f"Suggestions ({len(sg)}):", ""] + [
            f"- {x['wall']} ({x['room']}, {x['line']}): deficit {x['deficit_before_m']} m -> "
            f"{x['deficit_after_m']} m; step {json.dumps(x['step'])}" for x in sg]
        md += ["", "Steps:", "", "```json", json.dumps(r["steps"]), "```", ""]
        rows.append((name, r))
        print(name, sline(r["sensors_before"]), "->", sline(r["sensors_after"]),
              h and h["reason"], h and h["rooms"], len(r["steps"]), "sugg", len((h or {}).get("suggestions") or []))
    OUT.write_text("\n".join(md))
    print(OUT)


if __name__ == "__main__":
    main()
