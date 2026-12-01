"""Stage 1 sweep: generated orthogonal plates through the circulation-first assembler (project-44, 2026-12-01).

Shapes: rectangles, flush Ls, offset Ls (the cross wing set back from the main wing's end), centred Ts and
off-centre Ts. Each shape runs at 8 bearings and mixes A and B. Every ok result is checked independently of the
assembler's own faults:
  H0 geometry: parts inside the outline, no overlaps, each unit one piece.
  H1 daylight: facade (outline or void edge) >= max(2.4 m, type minimum frontage).
  H2 access: >= 1.2 m of corridor contact, entrance on the corridor, corridors one network.
  H3 core: stair and lift each touch the corridor along >= 1.2 m.
  H4 area: >= minimum area of the smallest allowed type; type allowed by the mix.
Preferences reported: oversize (> 1.4 x type target), residual (plate outside every part, > 0.5 m2), mix
outside tolerance.

    .venv/bin/python tools/sweep_orthogonal_plates.py [--workers 12] [--limit N] [--out DIR]

Output (git-ignored): data/outputs/diagnostics/stage1_sweep_<date>/results.jsonl, summary.md, failures.png.
"""
import argparse
import collections
import datetime
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]

from shapely.geometry import Point, Polygon, box  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from packages.floor_plate_design.assembler import PARAMS  # noqa: E402
from packages.floor_plate_design.circulation_first import assemble_circulation_first  # noqa: E402

MIXES = {"A": {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 0}, "B": {"1B1b": 1, "2B1b": 1, "2B2b": 1, "3B2b": 1}}
BEARINGS = [0, 45, 90, 135, 180, 225, 270, 315]
TY = PARAMS["types"]
MAXF = PARAMS["max_area_factor"]
TOL = 1e-3


def _ring(g):
    g = orient(g.simplify(1e-6), 1.0)
    return [[round(x, 4), round(y, 4)] for x, y in list(g.exterior.coords)[:-1]]


def shapes():
    """Yield (name, family, outline). Canvas frame, metres. The main wing runs along x at the top (y = 0)."""
    for L in (20, 30, 45):
        for D in (9, 12.5, 16, 20):
            yield f"rect_{L}x{D}", "rect", _ring(box(0, 0, L, D))
    for L1 in (30, 40):
        for D1 in (9, 14):
            for L2 in (20, 30):
                for D2 in (9, 14):
                    g = unary_union([box(0, 0, L1, D1), box(0, 0, D2, L2)])
                    yield f"Lflush_{L1}x{D1}_{L2}x{D2}", "L_flush", _ring(g)
            for D2 in (9, 14):
                for e in (3, 6):
                    g = unary_union([box(0, 0, L1, D1), box(e, 0, e + D2, 25)])
                    yield f"Loffset_{L1}x{D1}_25x{D2}_e{e}", "L_offset", _ring(g)
    for L1 in (30, 45):
        for D1 in (9, 14):
            for L2 in (20, 28):
                for D2 in (9, 14):
                    c = L1 / 2
                    g = unary_union([box(0, 0, L1, D1), box(c - D2 / 2, 0, c + D2 / 2, L2)])
                    yield f"Tcentre_{L1}x{D1}_{L2}x{D2}", "T_centre", _ring(g)
                    c = L1 / 4 + D2 / 4
                    g = unary_union([box(0, 0, L1, D1), box(c - D2 / 2, 0, c + D2 / 2, L2)])
                    yield f"Toff_{L1}x{D1}_{L2}x{D2}", "T_offcentre", _ring(g)


def _poly(p):
    return Polygon(p).buffer(0)


def _touch(a, b):
    """Length of shared boundary between two polygons (thin-buffer overlap / width)."""
    return a.buffer(TOL).intersection(b.buffer(TOL)).area / (2 * TOL)


def check(outline, mix, r):
    """Independent checks on an ok result. Returns (violations, preferences, numbers)."""
    plate = _poly(outline)
    allowed = [t for t in TY if mix.get(t, 0) > 0]
    min_unit = min(TY[t]["min_area"] for t in allowed)
    units = [(u, _poly(u["polygon"])) for u in r["units"]]
    corr = [_poly(c["polygon"]) for c in r["corridors"]]
    voids = [_poly(v["polygon"]) for v in r.get("voids", [])]
    boxes = []
    for c in r["cores"]:
        for k in ("stair_polygon", "lift_polygon"):
            if c.get(k):
                boxes.append((f"{c['id']}.{k.split('_')[0]}", _poly(c[k])))
    cu = unary_union(corr) if corr else Polygon()
    facade_line = unary_union([plate.exterior] + [v.exterior for v in voids])
    v, p = [], []
    # H0
    parts = [(u["id"], g) for u, g in units] + [(f"corr{i}", g) for i, g in enumerate(corr)] + \
            [(n, g) for n, g in boxes] + [(f"void{i}", g) for i, g in enumerate(voids)]
    for n, g in parts:
        if g.difference(plate.buffer(TOL)).area > 0.01:
            v.append(f"H0 {n} outside outline")
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            if a[0].startswith("corr") and b[0].startswith("corr"):
                continue  # corridor pieces may overlap at junctions
            ov = a[1].intersection(b[1]).area
            if ov > 0.01:
                v.append(f"H0 overlap {a[0]}/{b[0]} {ov:.2f}")
    for u, g in units:
        if g.geom_type != "Polygon" or not g.is_valid:
            v.append(f"H0 {u['id']} not one piece")
    # H2 network
    if corr and cu.buffer(TOL).geom_type != "Polygon":
        v.append("H2 corridors not one network")
    for u, g in units:
        if g.geom_type != "Polygon":
            continue  # H0 already recorded; the per-unit checks need one ring
        t = u["type"]
        if t not in allowed:
            v.append(f"H4 {u['id']} type {t} not allowed")
        fac = g.exterior.intersection(facade_line.buffer(TOL)).length
        need = max(2.4, TY[t]["min_frontage"] if t in TY else 0)
        if fac < need - 1e-3:
            v.append(f"H1 {u['id']} facade {fac:.2f} < {need}")
        door = _touch(g, cu)
        if door < 1.2 - 1e-3:
            v.append(f"H2 {u['id']} corridor contact {door:.2f}")
        if Point(u["entrance_point"]).distance(cu) > 0.05:
            v.append(f"H2 {u['id']} entrance off corridor")
        if g.area < min_unit - 1e-3:
            v.append(f"H4 {u['id']} area {g.area:.1f} < {min_unit}")
        if t in TY and g.area > MAXF * TY[t]["target_area"] + 1e-3:
            p.append(f"oversize {u['id']} {t} {g.area:.1f} > {MAXF * TY[t]['target_area']:.1f}")
    # H3
    for n, g in boxes:
        c = _touch(g, cu)
        if c < 1.2 - 1e-3:
            v.append(f"H3 {n} corridor contact {c:.2f}")
    covered = unary_union([g for _, g in parts])
    resid = plate.difference(covered).area
    if resid > 0.5:
        p.append(f"residual {resid:.1f} m2")
    m = r["metrics"]
    if not m.get("mix_within_one", True):
        p.append(f"mix off {m.get('achieved_counts')} vs {m.get('requested_counts')}")
    nums = {"units": len(units), "residual_m2": round(resid, 2), "reported_residual_m2": m.get("residual_m2"),
            "host_fallback": bool(m.get("host_fallback")), "achieved": m.get("achieved_counts"),
            "requested": m.get("requested_counts"), "commons_pct": m.get("commons_pct"),
            "unit_faults_reported": sorted({f for u, _ in units for f in u["faults"]})}
    return v, p, nums


def run_one(job):
    name, family, outline, mix_key, bearing = job
    t0 = time.time()
    rec = {"shape": name, "family": family, "mix": mix_key, "bearing": bearing, "outline": outline}
    try:
        r = assemble_circulation_first(outline, MIXES[mix_key], north_deg=bearing)
        rec["status"] = r["status"]
        rec["reason"] = r.get("reason", "")
        if r["status"] == "ok":
            rec["violations"], rec["preferences"], rec["numbers"] = check(outline, MIXES[mix_key], r)
            rec["layout"] = {"units": [[u["id"], u["type"], u["polygon"]] for u in r["units"]],
                             "corridors": [c["polygon"] for c in r["corridors"]],
                             "boxes": [c[k] for c in r["cores"] for k in ("stair_polygon", "lift_polygon") if c.get(k)],
                             "voids": [x["polygon"] for x in r.get("voids", [])],
                             "residual": r.get("residual", [])}
        else:
            rec["requirement_failures"] = r.get("metrics", {}).get("requirement_failures")
    except Exception as e:  # report, keep sweeping
        rec["status"] = "error"
        rec["reason"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc()[-1500:]
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def classify(rec):
    if rec["status"] != "ok":
        return rec["status"]
    if rec["violations"]:
        return "requirement_violation"
    if rec["preferences"]:
        return "ok_with_preference_miss"
    return "clean"


def summarise(recs, out):
    by = collections.defaultdict(collections.Counter)
    tot = collections.Counter()
    for r in recs:
        c = classify(r)
        by[r["family"]][c] += 1
        tot[c] += 1
    cats = ["clean", "ok_with_preference_miss", "requirement_violation", "infeasible", "unsupported", "error"]
    lines = [f"# Stage 1 orthogonal-plate sweep ({datetime.date.today()})", "",
             f"Runs: {len(recs)}. Shapes: {len({r['shape'] for r in recs})}. Bearings: {len(BEARINGS)}. Mixes: A, B.",
             "", "| family | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    for fam in sorted(by):
        lines.append(f"| {fam} | " + " | ".join(str(by[fam][c]) for c in cats) + " |")
    lines.append("| **all** | " + " | ".join(str(tot[c]) for c in cats) + " |")
    viol = collections.Counter(v.split()[0] for r in recs if r["status"] == "ok" for v in r["violations"])
    pref = collections.Counter(x.split()[0] for r in recs if r["status"] == "ok" for x in r["preferences"])
    lines += ["", f"Requirement violations by rule (count of items): {dict(viol)}",
              f"Preference misses by kind (count of items): {dict(pref)}",
              f"Host fallback used: {sum(1 for r in recs if r['status'] == 'ok' and r['numbers']['host_fallback'])}",
              f"Mean seconds per run: {sum(r['seconds'] for r in recs) / max(1, len(recs)):.1f}", ""]
    lines.append("## Infeasible and errors by shape")
    bad = collections.defaultdict(list)
    for r in recs:
        if r["status"] in ("infeasible", "error", "unsupported"):
            bad[r["shape"]].append(f"{r['mix']}{r['bearing']}")
    for s in sorted(bad):
        ex = next(r for r in recs if r["shape"] == s and r["status"] in ("infeasible", "error", "unsupported"))
        lines.append(f"- `{s}` ({len(bad[s])} of 16): {', '.join(bad[s])}. Reason: {ex['reason'][:300]}")
    lines += ["", "## Requirement violations"]
    for r in recs:
        if r["status"] == "ok" and r["violations"]:
            lines.append(f"- `{r['shape']}` {r['mix']} {r['bearing']}°: {'; '.join(r['violations'][:4])}")
    lines += ["", "## Preference misses by shape (runs with any)"]
    pm = collections.defaultdict(collections.Counter)
    for r in recs:
        if r["status"] == "ok":
            for x in r["preferences"]:
                pm[r["shape"]][x.split()[0]] += 1
    for s in sorted(pm):
        lines.append(f"- `{s}`: {dict(pm[s])}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return tot


def _worst_oversize(r):
    vals = [float(x.split()[3]) / float(x.split("> ")[1]) for x in r.get("preferences", []) if x.startswith("oversize")]
    return max(vals, default=0)


def draw(recs, out, cap=48):
    """failures.png: one run per shape that is infeasible or errors, preferring one with a layout.
    oversize.png: per shape, the run with the largest oversize ratio."""
    fails, over = {}, {}
    for r in recs:
        c = classify(r)
        if c not in ("clean", "ok_with_preference_miss"):
            fails.setdefault(r["shape"], r)
        if _worst_oversize(r) > (_worst_oversize(over[r["shape"]]) if r["shape"] in over else 0):
            over[r["shape"]] = r
    _sheet(list(fails.values())[:cap], out / "failures.png")
    _sheet(sorted(over.values(), key=_worst_oversize, reverse=True)[:cap], out / "oversize.png")


def _sheet(sel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not sel:
        return
    cols = 6
    rows = (len(sel) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    col = {"1B1b": "#cfe3f5", "2B1b": "#d8ecd0", "2B2b": "#f6e3c4", "3B2b": "#efd0d8"}
    for ax, r in zip(axes.flat, sel):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.invert_yaxis()
        xs, ys = zip(*(r["outline"] + r["outline"][:1]))
        ax.plot(xs, ys, color="#222", lw=1)
        lay = r.get("layout")
        if lay:
            for uid, t, pg in lay["units"]:
                ax.fill(*zip(*pg), color=col.get(t, "#ddd"), ec="#555", lw=0.5)
                cx = sum(x for x, _ in pg) / len(pg)
                cy = sum(y for _, y in pg) / len(pg)
                ax.text(cx, cy, f"{uid}\n{t}", fontsize=5, ha="center", va="center")
            for pg in lay["corridors"]:
                ax.fill(*zip(*pg), color="#bbb", ec="none")
            for pg in lay["boxes"]:
                ax.fill(*zip(*pg), color="#555", ec="none")
            for pg in lay["voids"]:
                ax.fill(*zip(*pg), fc="none", ec="#999", ls="--", lw=0.6)
            for pg in lay["residual"]:
                if pg:
                    ax.fill(*zip(*pg), color="#f5e04a", ec="none")
        note = classify(r)
        detail = (r.get("violations") or r.get("preferences") or [r.get("reason", "")])[0][:60] if r["status"] == "ok" \
            else r.get("reason", "")[:60]
        ax.set_title(f"{r['shape']} {r['mix']} {r['bearing']}°\n{note}\n{detail}", fontsize=5.5)
    for ax in list(axes.flat)[len(sel):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "data/outputs/diagnostics" / f"stage1_sweep_{datetime.date.today()}"))
    ap.add_argument("--redraw", action="store_true", help="re-read results.jsonl in --out; summary and sheets only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.redraw:
        recs = [json.loads(x) for x in open(out / "results.jsonl")]
        recs.sort(key=lambda r: (r["family"], r["shape"], r["mix"], r["bearing"]))
        print(dict(summarise(recs, out)))
        draw(recs, out)
        return
    jobs = [(n, f, o, m, b) for n, f, o in shapes() for m in MIXES for b in BEARINGS]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} runs, {a.workers} workers -> {out}", flush=True)
    recs = []
    t0 = time.time()
    with open(out / "results.jsonl", "w") as fh, ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            recs.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    recs.sort(key=lambda r: (r["family"], r["shape"], r["mix"], r["bearing"]))
    tot = summarise(recs, out)
    draw(recs, out)
    print(dict(tot), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
