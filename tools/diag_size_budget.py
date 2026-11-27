"""Size budget per unit type, from our own minimum areas (2026-11-05).

Three calculations, for the size gap. No product code changes.
1. Minimum program area per unit type, summing MINIMUM_SIZES, and the boundary that
   needs once walls and other non-room area are allowed for (measured on the corpus).
2. The same with an open-plan saving: living and kitchen (plus dining where drawn) share
   floor, so the combined minimum falls by SAVING. The saving values are placeholders to
   test sensitivity. They are not norms.
3. Corpus plans of each type against an assumed target area:
   uniform  every room shrinks by the same factor; no room may fall under its minimum.
   budget   rooms may shrink unequally; the plan's rooms need only sum to the minimum.
   The budget test is an upper bound: it ignores shape and topology.

Usage: tools/diag_size_budget.py [--tag name]
Output: data/outputs/diagnostics/size_budget_<date>[_tag].json, tables on stdout.
"""
import argparse
import collections
import datetime
import json
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from packages.floorplan_core.topo_sensors import MINIMUM_SIZES  # noqa: E402

DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
M = 18.0
KEY = {"LivingRoom": "living", "MasterBedroom": "master_bedroom", "Bedroom": "bedroom", "Kitchen": "kitchen",
       "DiningRoom": "dining", "Bathroom": "bathroom", "Balcony": "balcony", "Storage": "storage"}
PROGRAM = {"1B1b": {"living": 1, "master_bedroom": 1, "kitchen": 1, "bathroom": 1},
           "2B1b": {"living": 1, "master_bedroom": 1, "bedroom": 1, "kitchen": 1, "bathroom": 1},
           "2B2b": {"living": 1, "master_bedroom": 1, "bedroom": 1, "kitchen": 1, "bathroom": 2},
           "3B2b": {"living": 1, "master_bedroom": 1, "bedroom": 2, "kitchen": 1, "bathroom": 2}}
TARGET = {"1B1b": 50, "2B1b": 65, "2B2b": 80, "3B2b": 100}  # assumed, as in diag_unit_retrievability
SAVINGS = (0.0, 0.15, 0.30)
MIN = {k: v["area"] / 1e6 for k, v in MINIMUM_SIZES.items()}


def shoelace(p):
    return 0.5 * abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))))


def one(path):
    with open(path) as fh:
        plan = json.load(fh)
    c = collections.Counter(r.get("label") for r in plan["rooms"])
    t = f"{c['MasterBedroom'] + c['Bedroom']}B{c['Bathroom']}b"
    if t not in PROGRAM:
        return None
    rooms = [(r.get("label"), shoelace(r["polygon"]) * M * M) for r in plan["rooms"] if len(r.get("polygon") or []) >= 3]
    return {"type": t, "boundary": shoelace([v[:2] for v in plan["boundary"]]) * M * M,
            "rooms": rooms, "balcony": sum(a for lb, a in rooms if lb == "Balcony")}


def uniform_factor(row, saving):
    """Largest area shrink before a room breaches its limit: the highest min/area over rooms.
    With a saving, living, kitchen and dining are tested as one combined space."""
    worst, common_a, common_m = 0.0, 0.0, 0.0
    for lb, a in row["rooms"]:
        key = KEY.get(lb)
        if key not in MIN or a <= 0:
            continue
        if key in ("living", "kitchen", "dining") and saving > 0:
            common_a += a
            common_m += MIN[key]
        else:
            worst = max(worst, MIN[key] / a)
    if common_a > 0:
        worst = max(worst, common_m * (1 - saving) / common_a)
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    with Pool(8) as p:
        rows = [r for r in p.map(one, sorted(DATA.glob("*.json")), chunksize=500) if r]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)

    print("non-balcony room area / non-balcony boundary, median by type")
    eff = {}
    for t, v in by.items():
        eff[t] = statistics.median(sum(x for lb, x in r["rooms"] if lb != "Balcony") / max(r["boundary"] - r["balcony"], 1e-6) for r in v)
        print(f"  {t} {eff[t]:.3f}")

    out = {"limits_m2": MIN, "efficiency": eff, "target_m2": TARGET, "types": {}}
    print("\nminimum boundary, m2: open-plan saving -> program sum, then boundary without and with a 4 m2 balcony")
    print(f"{'type':6}{'target':>7} | " + " | ".join(f"saving {int(s*100):>2}%: prog  bdry  +balc" for s in SAVINGS))
    for t, prog in PROGRAM.items():
        cells, rec = [], {}
        total = sum(MIN[k] * n for k, n in prog.items())
        common = sum(MIN[k] * n for k, n in prog.items() if k in ("living", "kitchen"))
        for s in SAVINGS:
            p_sum = total - common * s
            bdry = p_sum / eff[t]
            cells.append(f"{p_sum:>18.1f} {bdry:>5.1f} {bdry + MIN['balcony']:>6.1f}")
            rec[str(s)] = {"program": round(p_sum, 1), "boundary": round(bdry, 1), "with_balcony": round(bdry + MIN["balcony"], 1)}
        out["types"][t] = {"minimum": rec}
        print(f"{t:6}{TARGET[t]:>7} | " + " | ".join(cells))

    print("\ncorpus plans that could reach the target boundary area, %")
    print(f"{'type':6}{'n':>7}{'median m2':>11}{'need area x':>12} | uniform at saving 0/15/30 | budget at saving 0/15/30")
    for t, v in by.items():
        tgt = TARGET[t]
        med = statistics.median(r["boundary"] for r in v)
        uni, bud = [], []
        for s in SAVINGS:
            u = b = 0
            for r in v:
                f = tgt / r["boundary"]
                if f >= 1:   # already at or under target: no shrink needed
                    u += 1
                    b += 1
                    continue
                if uniform_factor(r, s) <= f:
                    u += 1
                need = 0.0
                common = 0.0
                for lb, x in r["rooms"]:
                    key = KEY.get(lb)
                    if key in MIN:
                        if key in ("living", "kitchen", "dining"):
                            common += MIN[key]
                        else:
                            need += MIN[key]
                need += common * (1 - s)
                if need <= sum(x for _, x in r["rooms"]) * f:
                    b += 1
            uni.append(round(100 * u / len(v), 1))
            bud.append(round(100 * b / len(v), 1))
        out["types"][t].update({"n": len(v), "median_m2": round(med, 1), "uniform_pct": uni, "budget_pct": bud})
        print(f"{t:6}{len(v):>7}{med:>11.1f}{tgt / med:>12.2f} | {uni} | {bud}")

    print("\nwhat retrieved kitchens and living rooms look like, m2 (median): living, kitchen, sum")
    for t, v in by.items():
        lv = [sum(x for lb, x in r["rooms"] if lb == "LivingRoom") for r in v]
        kt = [sum(x for lb, x in r["rooms"] if lb == "Kitchen") for r in v]
        print(f"  {t} {statistics.median(lv):>6.1f} {statistics.median(kt):>6.1f} {statistics.median(x + y for x, y in zip(lv, kt)):>6.1f}")

    tag = f"_{a.tag}" if a.tag else ""
    path = REPO / f"data/outputs/diagnostics/size_budget_{datetime.date.today()}{tag}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
