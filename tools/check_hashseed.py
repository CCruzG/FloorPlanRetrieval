"""Hash-seed check (2026-11-26): the Fix placement result must not depend on PYTHONHASHSEED.
Runs one case in the current process and prints {steps, fail, passed, sha}. Run it under two seeds:
  for s in 1 2; do PYTHONHASHSEED=$s python tools/check_hashseed.py fixture; done
Cases: fixture (tests/fixtures/app8_2b1b_balcony_mbed.json), 002u3r1 (test-plate-002, mix 1/1/1/0,
balconies, u3, rank 1). The search has a wall-clock budget: run on an idle machine."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]


def main(case):
    from packages.floor_plate_design import place_units as PU
    from packages.floorplan_core import graph_tools as G
    if case == "fixture":
        base = json.loads((REPO / "tests/fixtures/app8_2b1b_balcony_mbed.json").read_text())
        job = {"unit_id": "fixture", "base_inputs": base}
    else:
        import sweep_fix_placement as SW
        for k, jb in SW.build_jobs(True):
            if k[0] == "test-plate-002" and tuple(k[1]) == (1, 1, 1, 0) and k[2] is True and k[3] == "u3" and k[5] == 1:
                base, job = jb["base_inputs"], jb
                break
    r = PU.run_unit(job)
    st = G.run_steps(base, r["steps"])
    fail = [c["sensor"] for c in st["sensors"]["checks"] if not c["ok"]]
    rooms = sorted((x["id"], [[round(a, 4), round(b, 4)] for a, b in x["polygon"]]) for x in st["plan"]["rooms"])
    edges = sorted((str(e.get("u")), str(e.get("v")), e.get("connection")) for e in st["plan"].get("edges") or [])
    out = {"steps": r["steps"], "fail": fail, "passed": st["sensors"]["summary"]["passed"],
           "rooms": rooms, "edges": edges,
           "details": {c["sensor"]: c.get("detail") for c in st["sensors"]["checks"]},
           "base": hashlib.sha256(json.dumps(base, sort_keys=True, default=str).encode()).hexdigest()[:12]}
    out["sha"] = hashlib.sha256(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()[:12]
    print(json.dumps(out, sort_keys=True, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fixture")
