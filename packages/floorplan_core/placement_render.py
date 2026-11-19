"""Placement render (C3, 2026-11-19). Pure: plan + spec + observation -> PNG bytes.
Metres, y down (matches the app). Rooms by label colour, failing rooms red, walls with
id and t, open edges dashed, doors omitted (the plan already shows them as gaps in
the observation walls; they cluttered the node view)."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MPoly  # noqa: E402
from shapely.geometry import Polygon as SPoly  # noqa: E402

RENDER_VERSION = "r2"

COLOURS = {
    "living": "#fde9b8", "dining": "#fbd9c4", "kitchen": "#f6c9d6", "bedroom": "#cfe3f5",
    "master": "#b9d4f0", "bathroom": "#cdeee7", "toilet": "#cdeee7", "hallway": "#eeeeee",
    "storage": "#ddd2c4", "balcony": "#dff0c8", "study": "#e3d6f0", "laundry": "#d8e8e8",
}
FALLBACK = "#f2f2dc"


def _colour(label):
    return COLOURS.get(str(label).lower(), FALLBACK)


def _shared_segment(pa, pb):
    inter = SPoly(pa).buffer(0).boundary.intersection(SPoly(pb).buffer(0).boundary)
    if inter.is_empty or inter.length <= 0:
        return None
    if inter.geom_type == "LineString":
        return list(inter.coords)
    lines = [g for g in getattr(inter, "geoms", []) if g.geom_type == "LineString"]
    if not lines:
        return None
    g = max(lines, key=lambda x: x.length)
    return list(g.coords)


def render_placement(plan, spec, obs, width_px=1000, case=None):
    m = float(obs["units"]["m_per_unit"])
    polys = {str(r["id"]): r["polygon"] for r in plan.get("rooms") or [] if r.get("polygon")}
    bnd = spec["boundary"]
    xs = [p[0] * m for p in bnd]
    ys = [p[1] * m for p in bnd]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pad = 0.8
    w_m, h_m = (x1 - x0) + 2 * pad, (y1 - y0) + 2 * pad + 1.0
    dpi = 150
    fig_w = width_px / dpi
    fig = plt.figure(figsize=(fig_w, fig_w * h_m / w_m), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y1 + pad, y0 - pad - 1.0)  # y down; extra room at top for the title
    ax.set_aspect("equal")
    ax.axis("off")
    rooms = obs["rooms"]
    fs = 7
    # rooms
    for rid, poly in polys.items():
        info = rooms.get(rid) or {}
        failing = bool(info.get("failing"))
        pts = [(p[0] * m, p[1] * m) for p in poly]
        ax.add_patch(MPoly(pts, closed=True, facecolor=_colour(info.get("label")),
                           edgecolor="#d00000" if failing else "#888888",
                           linewidth=0.6, zorder=2))
        if failing:
            ax.add_patch(MPoly(pts, closed=True, fill=False, edgecolor="#d00000",
                               linewidth=3.0, zorder=6.5))
    # boundary
    ax.add_patch(MPoly([(a, b) for a, b in zip(xs, ys)], closed=True, fill=False,
                       edgecolor="black", linewidth=2.4, zorder=6))
    # open edges
    npos = {nid: r["pos_m"] for nid, r in rooms.items() if r.get("pos_m")}
    for e in spec.get("adjacencies") or []:
        if e.get("connection") == 2 and str(e["u"]) in npos and str(e["v"]) in npos:
            a, b = npos[str(e["u"])], npos[str(e["v"])]
            ax.plot([a[0], b[0]], [a[1], b[1]], linestyle=(0, (3, 2)), color="#1f6f3f",
                    linewidth=1.1, zorder=5)
    # walls
    for k, w in enumerate(obs["walls"]):
        a, b = (str(x) for x in w["pair"])
        deg = bool(w["degenerate"])
        coord = w["coord"] if w["coord"] is not None else w["source_coord"]
        if coord is None:
            continue
        seg = _shared_segment(polys[a], polys[b]) if a in polys and b in polys else None
        if seg:
            p = [(q[0] * m, q[1] * m) for q in seg]
        elif a in npos and b in npos:
            ca = coord * m
            if w["axis"] == "x":
                p = [(ca, npos[a][1]), (ca, npos[b][1])]
            else:
                p = [(npos[a][0], ca), (npos[b][0], ca)]
        else:
            continue
        if deg:
            colour, ls, lw = "#ff8c00", "-", 1.8
        elif w["fixed"]:
            colour, ls, lw = "#777777", (0, (4, 2)), 1.4
        else:
            colour, ls, lw = "#222222", "-", 1.6
        ax.plot([q[0] for q in p], [q[1] for q in p], color=colour, linestyle=ls,
                linewidth=lw, zorder=7, solid_capstyle="butt")
        f = (0.3, 0.5, 0.7)[k % 3]  # spread labels along the wall to avoid stacking
        mx = p[0][0] + (p[-1][0] - p[0][0]) * f
        my = p[0][1] + (p[-1][1] - p[0][1]) * f
        t = "null" if w["t"] is None else f"{w['t']:.2f}"
        # place the label beside the wall: right of a vertical wall, above a horizontal one
        if w["axis"] == "x":
            ox, oy, ha, va, rot = 0.08, 0.0, "left", "center", 0
        else:
            ox, oy, ha, va, rot = 0.0, -0.08, "center", "bottom", 0
        ax.text(mx + ox, my + oy, f"{w['id']} t={t}", fontsize=fs - 1.5, color=colour if not deg else "#c06000",
                ha=ha, va=va, rotation=rot, zorder=9,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.75))
    # entrance marker: filled triangle on the boundary at the Spec entrance point
    entry = spec.get("entry_room")
    entry = None if entry is None else str(entry)
    ent = spec.get("entrance")
    if ent and len(ent) >= 2:
        ex, ey = ent[0] * m, ent[1] * m
        ax.plot(ex, ey, marker="^", markersize=11, markerfacecolor="#c2185b",
                markeredgecolor="black", markeredgewidth=0.8, zorder=10)
        ax.text(ex + 0.15, ey + 0.2, "entrance", fontsize=fs, fontweight="bold",
                color="#c2185b", ha="left", va="top", zorder=10,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    # nodes and room labels
    for rid, info in rooms.items():
        if not info.get("pos_m"):
            continue
        px, py = info["pos_m"]
        ax.plot(px, py, "o", color="#111111", markersize=3.2, zorder=8)
        area = info.get("area_m2")
        entry_mark = " (entry)" if entry is not None and rid == entry else ""
        txt = f"{rid}\n{info.get('label')}{entry_mark} {'-' if area is None else f'{area:.1f}'} m²"
        ax.text(px, py - 0.12, txt, fontsize=fs, ha="center", va="bottom", zorder=9,
                color="#b00000" if info.get("failing") else "#111111",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.55))
    # scale bar, bottom left
    sy = y1 + pad * 0.55
    sx = x0
    ax.plot([sx, sx + 5], [sy, sy], color="black", linewidth=1.5, zorder=9)
    for d in (0, 1, 5):
        ax.plot([sx + d, sx + d], [sy - 0.12, sy + 0.12], color="black", linewidth=1.5, zorder=9)
        ax.text(sx + d, sy + 0.2, f"{d} m", fontsize=fs, ha="center", va="top", zorder=9)
    # title
    s = obs["sensors"]
    title = f"{case + '  ' if case else ''}sensors {s['passed']}/{s['total']} passed   [{RENDER_VERSION}]"
    ax.text(x0 - pad + 0.1, y0 - pad - 0.85, title, fontsize=fs + 2, fontweight="bold",
            ha="left", va="top")
    ax.text(x0 - pad + 0.1, y0 - pad - 0.35,
            "red outline = failing room; solid = free wall; grey dashed = fixed; orange = degenerate; "
            "green dashed = open edge; triangle = entrance", fontsize=fs - 1.5, ha="left", va="top", color="#444444")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()
