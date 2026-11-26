"""Draw the walk test (2026-11-26): rooms, drawn walls, openings, entrance, the disc's reachable floor.

    .venv/bin/python tools/render_walk.py AUDIT.json SWEEP.json [OUTDIR]

Same 10 cases as tools/render_access.py. Writes walk2_*.png. Light blue = floor the 800 mm disc
reaches from the entrance; magenta fill = room the disc does not reach; black bands = walls;
gaps = door openings and open edges; short magenta ticks = doors; triangle = entrance.
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if os.environ.get("PYTHONHASHSEED") != "0" and __name__ == "__main__":
    os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})
sys.path[:0] = [str(REPO), str(REPO / "tools")]


def polys(g):
    if g is None or g.is_empty:
        return []
    return list(getattr(g, "geoms", [g]))


def draw(plan, mm, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MP, PathPatch
    from matplotlib.path import Path as MPath
    from packages.floorplan_core.topo_sensors import walk_unreached
    geo = {}
    unreached = walk_unreached(plan, mm, geometry=geo)
    fig, ax = plt.subplots(figsize=(10, 10))
    if unreached is None or not geo:
        ax.text(0.5, 0.5, "walk not judged (no entrance door)", transform=ax.transAxes, ha="center")
    else:
        bad = set(unreached)
        lab = {r["id"]: (r.get("label") or r.get("type") or "") for r in plan["rooms"]}
        for rid, p in geo["rooms"].items():
            for q in polys(p):
                ax.add_patch(MP(list(q.exterior.coords), fc="#d6006e" if rid in bad else "#f4f1ea",
                                alpha=0.28 if rid in bad else 1.0, ec="none", zorder=1))
        reach = geo["start"].buffer(WALK_R(mm)) if False else geo["start"]
        for q in polys(geo["start"].buffer(400.0 / mm).intersection(geo["free"])):
            ax.add_patch(MP(list(q.exterior.coords), fc="#8ec5ff", alpha=0.7, ec="none", zorder=2))
        wl = geo["walls"].difference(geo["cuts"]) if geo["cuts"] is not None else geo["walls"]
        for q in polys(wl):
            # exterior ring plus holes, even-odd: a closed wall ring must not black out the room inside
            verts, codes = [], []
            for ring in [q.exterior, *q.interiors]:
                cs = list(ring.coords)
                verts += cs
                codes += [MPath.MOVETO] + [MPath.LINETO] * (len(cs) - 2) + [MPath.CLOSEPOLY]
            ax.add_patch(PathPatch(MPath(verts, codes), fc="black", ec="none", zorder=3))
        for rid, p in geo["rooms"].items():
            c = p.representative_point()
            t = f"{rid}\n{lab[rid]}" + ("\nnot reached" if rid in bad else "")
            ax.text(c.x, c.y, t, ha="center", va="center", fontsize=8, zorder=5,
                    color="#d6006e" if rid in bad else "black", fontweight="bold" if rid in bad else None)
        from packages.floorplan_core.topo_sensors import _walk_pole
        for rid in sorted(bad):   # pole of each unreached room (x) and its distance from the reached core
            pt = _walk_pole(geo["rooms"][rid])
            dist = geo["start"].distance(pt) * mm
            ax.plot([pt.x], [pt.y], marker="x", ms=9, mew=2, color="#6a00b8", zorder=7)
            ax.text(pt.x, pt.y, f"\n\n pole {dist:.0f} mm from core", fontsize=7, color="#6a00b8", ha="center", va="top", zorder=7)
        for d in plan.get("doors") or []:
            (ax_, ay), (bx, by) = d["segment"]
            cx, cy = d["centre"]
            if d.get("kind") == "entrance":
                ax.plot([cx], [cy], marker="^", ms=14, color="#c2185b", zorder=6)
                ax.text(cx, cy, " entrance", fontsize=9, color="#c2185b", zorder=6)
            else:
                ax.plot([cx], [cy], marker="s", ms=4, color="#d6006e", zorder=6)
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
    ax.set_title(title, fontsize=9, loc="left")
    fig.text(0.01, 0.01, "legend: light blue = floor the 800 mm disc reaches from the entrance; magenta = room not reached; "
             "black = wall; gap = door or open edge; square = door; triangle = entrance", fontsize=7)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def WALK_R(mm):
    return 0.0


def main():
    audit = json.load(open(sys.argv[1]))
    sw = {json.dumps(k): v for k, v in json.load(open(sys.argv[2]))}
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / "data/outputs/diagnostics/access_2026-11-26"
    import sweep_fix_placement as SW
    from packages.floorplan_core import graph_tools as G
    names = {}
    for p in out.glob("walk[FP]*_*.png"):
        stem = p.stem
        tag, i, rest = stem.split("_", 2)
        names[stem] = None
    info = {}
    for k, r in audit:
        for st in ("fix1", "start"):
            if r.get(st) and "err" not in r[st]:
                info[(json.dumps(k), st)] = (k, r[st])
    jobs = {json.dumps(k): jb for k, jb in SW.build_jobs(False)}
    for stem in sorted(names):
        # walkFAIL_1_test-plate-002-2_1000_bal_u4_r1_fix1
        tag, i, rest = stem.split("_", 2)
        plate, mix, bal, uid, rk, st = rest.rsplit("_", 5)
        match = next((v for (kk, s), v in info.items() if s == st and v[0][0] == plate and
                      "".join(map(str, v[0][1])) == mix and v[0][3] == uid and str(v[0][5]) == rk[1:]
                      and (("bal" if v[0][2] else "nobal") == bal)), None)
        k, x = match
        b = jobs[json.dumps(k)]["base_inputs"]
        steps = [] if st == "start" else sw[json.dumps(k)]["steps"]
        s = G.run_steps(b, steps)
        mm = G._mm_per_unit(s["spec"])
        title = (f"{tag} {plate} mix {k[1]} {uid} r{rk[1:]} {st}\nwalk: "
                 f"{'all rooms reached' if not x['walk_rooms'] else 'not reached ' + str(x['walk_rooms'])}"
                 f"   reachability: {'all rooms reached' if not x['reach_rooms'] else 'fails ' + str(x['reach_rooms'])}")
        draw(s["plan"], mm, title, out / f"walk2_{stem[4:]}.png")
        print("walk2_" + stem[4:] + ".png")


if __name__ == "__main__":
    main()
