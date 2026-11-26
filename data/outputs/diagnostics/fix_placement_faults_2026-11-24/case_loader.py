"""Load one sweep case (key = [plate, mix, balcony, unit_id, type, rank]) as base_inputs.
Run from the repo root with PYTHONHASHSEED=0 .venv/bin/python."""
import sys, os, json, copy
sys.path[:0] = [".", "tools", os.path.dirname(os.path.abspath(__file__))]
import sw
from sw import G, C, PU


def cases(only=None):
    """-> list of (key, base_inputs). `only`: set of json-dumped keys, else all 194."""
    S = sw.load_server(); c = S.app.test_client(); out = []; seen = set()
    for pid in ("test-plate-002", "test-plate-002-2", "test-plate-001"):
        for m in ([(1,1,1,0),(1,1,1,1),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(1,1,0,0),(0,1,1,0),(0,1,1,1),(0,0,1,1)]
                  if pid != "test-plate-001" else [(1,1,1,0),(1,1,1,1)]):
            for bal in (True, False):
                if not bal and m not in [(1,1,1,0),(1,1,1,1)]: continue
                d = c.post("/compose_plate", json={"plate_id": pid, "mix": dict(zip(("1B1b","2B1b","2B2b","3B2b"), m)),
                                                   "balcony": bal, "options": {"realiser": "relative"}}).get_json()
                if "record" not in d: continue
                comp = C.from_record(d["record"])
                for u in comp.assembler["units"]:
                    s = comp.slots[u["id"]]
                    for rk in range(1, len(s.candidates) + 1):
                        s.chosen = {"rank": rk, "mirror": False}; b = PU.base_inputs_for_slot(u, s)
                        key = json.dumps([b["boundary"], b["entrance_point"], b["typed_edges"], b["fp"].get("id")])
                        if key in seen: continue
                        seen.add(key)
                        k = [pid, list(m), bal, u["id"], u["type"], rk]
                        if only is None or json.dumps(k) in only:
                            out.append((k, copy.deepcopy(b)))
    return out
