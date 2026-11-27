"""Sheet for core_model="boxes" (spec 2026-11-25, step 2 and 3). Read-only: calls assemble_plate.

Rows: the four live plates (data/floor_plates/library.json). Columns: block20, auto (all arrangements
compete), then the best result of each arrangement (A, A1, B upright, B flat, C). Mix 1/1/1/0.
Sheet 1: floors 4. Sheet 2: rooms_per_lift forced low so that two lifts are needed (auto only).
Output: PNGs and sheet_results.json in data/outputs/diagnostics/core_boxes_2026-11-25/.
Run: PYTHONHASHSEED=0 .venv/bin/python tools/diag_core_boxes_sheet.py [--floors 4] [--rpl 15]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from packages.floor_plate_design import assembler as A  # noqa: E402

OUT = REPO / "data/outputs/diagnostics/core_boxes_2026-11-25"
MIX = {"1B1b": 1, "2B1b": 1, "2B2b": 1}
ARRS = [("A", "A"), ("A1", "A1"), ("B upright", "B_up"), ("B flat", "B_flat"), ("C", "C")]
FILL = {"stair": "#8fb58a", "lift": "#c79bc0", "hall": "#bcd4e6", "band": "#e6c36a", "arm": "#8ec5d6", "infill": "#d9d9d9", "unit": "#f4f1ea"}


def run(plate, arrangements=None, core_model="boxes", floors=4):
    old = A.PARAMS["core"]["arrangements"]
    if arrangements:
        A.PARAMS["core"]["arrangements"] = tuple(arrangements)
    try:
        t = time.time()
        r = A.assemble_plate(plate["boundary_m"], MIX, plate["street_edges"], plate["north_deg"], floors=floors, core_model=core_model)
        return r, time.time() - t
    finally:
        A.PARAMS["core"]["arrangements"] = old


def seg(ax, s, color, lw=3):
    ax.plot([s[0][0], s[1][0]], [s[0][1], s[1][1]], color=color, lw=lw, solid_capstyle="butt", zorder=6)


def draw(ax, r, title):
    ax.set_aspect("equal")
    ax.axis("off")
    b = r["boundary"]
    ax.add_patch(MP(b, fc="none", ec="k", lw=1.6))
    ax.set_xlim(min(q[0] for q in b) - 1, max(q[0] for q in b) + 1)
    ax.set_ylim(max(q[1] for q in b) + 1, min(q[1] for q in b) - 1)
    if r["status"] != "ok":
        ax.set_title(title + "\nno valid candidate", fontsize=9)
        return
    for u in r["units"]:
        ax.add_patch(MP(u["polygon"], fc=FILL["unit"], ec="k", lw=.9))
        xs, ys = [q[0] for q in u["polygon"]], [q[1] for q in u["polygon"]]
        ax.text((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, f"{u['type']}\n{u['area']:.0f} m²", ha="center", va="center", fontsize=7)
        ax.plot(*u["entrance_point"], "o", color="#c0392b", ms=4, zorder=7)
    c = r["cores"][0]
    ax.add_patch(MP(c["lobby_polygon"], fc=FILL["hall"], ec="#47789c", lw=.6))
    for p in c.get("infill_polygons", []):
        ax.add_patch(MP(p, fc=FILL["infill"], ec="#777", lw=.6, hatch="//"))
    for cor in r["corridors"]:
        ax.add_patch(MP(cor["polygon"], fc=FILL[cor.get("role", "hall") if cor.get("role") else "hall"], ec="#47789c", lw=.6))
    if c.get("arrangement"):
        for key, name in (("stair_polygon", "STAIR"), ("lift_polygon", "LIFT")):
            ax.add_patch(MP(c[key], fc=FILL[name.lower()], ec="k", lw=.9))
            xs, ys = [q[0] for q in c[key]], [q[1] for q in c[key]]
            ax.text((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, name, ha="center", va="center", fontsize=6)
        seg(ax, c["stair_door"], "#1b5e20")
        for d in c["lift_doors"]:
            seg(ax, d, "#6a1b9a")
    else:
        ax.add_patch(MP(c["service_polygon"], fc="#777", ec="k"))
    ax.set_title(title, fontsize=9)


def title(name, r, dt):
    m = r["metrics"]
    if r["status"] != "ok":
        return f"{name}"
    arr = (m.get("core_arrangement") or "block20")
    if r["cores"] and r["cores"][0].get("orientation") == "flat":
        arr += " flat"
    elif r["cores"] and r["cores"][0].get("orientation") == "upright" and arr == "B":
        arr += " upright"
    lifts = f"  lifts {m['lifts']}" if "lifts" in m else ""
    return f"{name}: {arr}\n{m['units']} units  mix err {m['mix_error_total']}  commons {m['commons_pct']}%{lifts}  {dt:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floors", type=int, default=4)
    ap.add_argument("--rpl", type=int, default=15, help="rooms_per_lift for sheet 2")
    ap.add_argument("--only", choices=["1", "2"], default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = json.load(open(REPO / "data/floor_plates/library.json"))
    plates = lib.get("plates", lib)
    results = []
    if a.only in (None, "1"):
        cols = [("block20", None, "block20")] + [("auto", None, "boxes")] + [(n, [k], "boxes") for n, k in ARRS]
        fig, ax = plt.subplots(len(plates), len(cols), figsize=(4.6 * len(cols), 4.4 * len(plates)))
        for i, p in enumerate(plates):
            for j, (nm, arrs, model) in enumerate(cols):
                r, dt = run(p, arrs, model, a.floors if model == "boxes" else None)
                draw(ax[i][j], r, f"{p['id']}  " + title(nm, r, dt))
                m = r["metrics"]
                results.append({"sheet": 1, "plate": p["id"], "col": nm, "status": r["status"], "units": m.get("units"), "mix_error": m.get("mix_error_total"),
                                "commons_pct": m.get("commons_pct"), "lifts": m.get("lifts"), "arrangement": m.get("core_arrangement"),
                                "orientation": r["cores"][0].get("orientation") if r["cores"] else None,
                                "seconds": round(dt, 2), "verify": A.verify_result(r) if r["status"] == "ok" else None,
                                "reason": r["reason"], "rejects": r["rejects"], "tried": m.get("candidates_tried")})
                print(results[-1]["plate"], nm, r["status"], m.get("units"), m.get("mix_error_total"), m.get("commons_pct"), m.get("core_arrangement"), f"{dt:.1f}s", flush=True)
        plt.tight_layout()
        plt.savefig(OUT / f"sheet_floors{a.floors}.png", dpi=60)
        plt.close()
    if a.only in (None, "2"):
        old = A.PARAMS["core"]["rooms_per_lift"]
        A.PARAMS["core"]["rooms_per_lift"] = a.rpl
        try:
            fig, ax = plt.subplots(1, len(plates), figsize=(4.8 * len(plates), 4.6))
            for i, p in enumerate(plates):
                r, dt = run(p, None, "boxes", a.floors)
                draw(ax[i], r, f"{p['id']}  " + title(f"auto rpl={a.rpl}", r, dt))
                m = r["metrics"]
                results.append({"sheet": 2, "plate": p["id"], "col": f"auto rpl={a.rpl}", "status": r["status"], "units": m.get("units"), "mix_error": m.get("mix_error_total"),
                                "commons_pct": m.get("commons_pct"), "lifts": m.get("lifts"), "lifts_required": m.get("lifts_required"), "rooms_per_floor": m.get("rooms_per_floor"),
                                "arrangement": m.get("core_arrangement"), "seconds": round(dt, 2), "verify": A.verify_result(r) if r["status"] == "ok" else None,
                                "reason": r["reason"], "rejects": r["rejects"]})
                print(results[-1]["plate"], "rpl", a.rpl, r["status"], m.get("units"), m.get("lifts"), m.get("lifts_required"), m.get("core_arrangement"), f"{dt:.1f}s", flush=True)
            plt.tight_layout()
            plt.savefig(OUT / f"sheet_2lifts_rpl{a.rpl}.png", dpi=60)
            plt.close()
        finally:
            A.PARAMS["core"]["rooms_per_lift"] = old
    json.dump(results, open(OUT / f"sheet_results{'_' + a.only if a.only else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
