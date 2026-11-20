"""Placement for all units, measurement (2026-11-20): compose test-plate-002 (mix 1/1/1/1,
relative realiser), then place_units serial (workers=1) and parallel. Output:
data/outputs/diagnostics/place_units_2026-11-20.md."""
import json
import multiprocessing
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
OUT = REPO / "data/outputs/diagnostics/place_units_2026-11-20.md"


def composed_plate(S, plate_id="test-plate-002"):
    from packages.floor_plate_design import compose
    from packages.floorplan_core.retrieval import run_retrieval
    asm, err = S._assemble_from_body({"plate_id": plate_id,
                                      "mix": {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 1}})
    assert err is None and asm["status"] == "ok", asm

    def retrieve(boundary, entrance, typed_edges, requirements, topn):
        ng = S._node_graphs() if os.environ.get("NODE_DAYLIGHT", "1") == "1" else None
        p = run_retrieval(index_store=S.INDEX_STORE, boundary=[[x, y, 0, 0] for x, y in boundary],
                          entrance_point=entrance, requirements=requirements, topn=topn,
                          shape_w=1.0, ent_w=2.0, room_w=1.0, logger=S.logger,
                          typed_edges=typed_edges, node_graphs=ng)
        return p.get("plans") or []

    def generate(fp, boundary, entrance, typed_edges, requirements, options):
        g = S._generate_plan(fp, boundary, entrance, typed_edges=typed_edges,
                             requirements=requirements, **options)
        return {**g["plan"], "room_edges": g["room_edges"], "sensors": g["sensors"]}

    return compose.compose_plate(asm, retrieve, generate, {"realiser": "relative"}, balcony=False)


def sline(s):
    return f"{s['passed']}/{s['total']}" if s else "-"


def main():
    import copy
    from diag_placement_rule import load_server
    from packages.floor_plate_design import compose, place_units as PU
    S = load_server()
    composed = composed_plate(S)
    rec = compose.to_record(composed)
    ctx = multiprocessing.get_context("fork")
    runs = {}
    for name, w in (("serial", 1), ("parallel", None)):
        c = compose.from_record(copy.deepcopy(rec))
        c, rep = PU.place_units(c, workers=w, initializer=PU.warm_worker, mp_context=ctx)
        runs[name] = (c, rep)
        print(name, rep["workers"], rep["wall_s"])
    same = compose.to_record(runs["serial"][0]) == compose.to_record(runs["parallel"][0])
    md = ["# Placement for all units, 2026-11-20", "",
          f"test-plate-002, mix 1/1/1/1, relative realiser. Rule and search, no model call. Limits "
          f"{PU.LIMITS}. Machine: {os.cpu_count()} cores. Script: tools/diag_place_units.py.", "",
          f"Serial and parallel records identical: {same}.", ""]
    for name in ("serial", "parallel"):
        _, rep = runs[name]
        md += [f"## {name} (workers {rep['workers']}), wall {rep['wall_s']} s", "",
               "| unit | status | sensors before | after | steps | seconds | note |", "|---|---|---|---|---|---|---|"]
        for u in rep["units"]:
            note = u["error"] or u["reason"] or ""
            md.append(f"| {u['unit_id']} | {u['status']} | {sline(u['sensors_before'])} | "
                      f"{sline(u['sensors_after'])} | {u['n_steps']} | {u['seconds']} | {note} |")
        md.append("")
    sw, pw = runs["serial"][1]["wall_s"], runs["parallel"][1]["wall_s"]
    md += [f"Speed-up {sw / pw:.2f}x (serial {sw} s, parallel {pw} s).", ""]
    OUT.write_text("\n".join(md))
    print(OUT, same)


if __name__ == "__main__":
    main()
