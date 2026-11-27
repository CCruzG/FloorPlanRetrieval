"""Step 0 of the circulation-core spec (workspace projects/project-44/docs/circulation-core-spec-2026-11-25.md).

Which core arrangement fits which plate. Read-only prototype: replaces assembler._skeletons in
this process with skeletons that use the spec's boxes (one lift), then runs the unchanged search
and verify. The app and the assembler file are not touched.
Arrangements: A_up, B_up (stair across the wing), B_flat (stair along the wing).
Frame: u along the wing, v from the facade the stair stands on; cd = block depth incl. hall growth.
Simplification: in A the notch beside the lift is hall, not a unit's L arm (an upper bound on commons).
"""
import json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from packages.floor_plate_design import assembler as A  # noqa: E402

P = A.PARAMS
SW, SL, LD, LW, HA, EXT = 3.2, 6.0, 2.0, 2.0, 2.4, 1.5
ORIG = A._skeletons


def template(arr):
    """-> (width, base depth, boxes {stair, lift}, hall rect fn(cd), notch fn(cd), band fn(cd)),
    rects (u0, v0, u1, v1); stair on the low-u side (upright)."""
    if arr == "B_up":
        W = SW + LW
        return dict(W=W, base=SL, stair=(0, 0, SW, SL), lift=(SW, 0, W, LD),
                    hall=lambda cd: (SW, LD, W, cd), notch=lambda cd: None,
                    over=lambda cd: (0, SL, SW, cd))
    if arr == "A_up":
        W = SW + HA + LD
        return dict(W=W, base=SL, stair=(0, 0, SW, SL), lift=(SW + HA, 0, W, LW),
                    hall=lambda cd: (SW, 0, SW + HA, cd), notch=lambda cd: (SW + HA, LW, W, cd),
                    over=lambda cd: (0, SL, SW, cd))
    W = SL                                           # B_flat: stair along u, lift at low-u end
    return dict(W=W, base=SW + LW, stair=(0, 0, SL, SW), lift=(0, SW, LD, SW + LW),
                hall=lambda cd: (LD, SW, W, cd), notch=lambda cd: None,
                over=lambda cd: (0, SW + LW, LD, cd))


def make_skeletons(arr):
    t = template(arr)

    def gen(wing, ctx):
        axis, L, D, mode = A._wing_access(wing)
        if mode == "through":
            return
        h, d, eps, W = P["hall_w"], P["min_depth"], P["eps"], t["W"]
        if W > L + eps:
            return
        x0, y0 = wing[0], wing[1]
        tmin = min(s["min_area"] for s in P["types"].values())
        tmax = P["max_area_factor"] * max(s["target_area"] for s in P["types"].values())
        arm = min(s["min_frontage"] for s in P["types"].values())
        lo_w, hi_w = max(d, tmin / D), tmax / D
        grid = P["grid"] if L <= P["long_wing"] else P["grid_long"]
        off = x0 if axis == "x" else y0
        snaps = sorted({round(c - off, 6) for c in (ctx.xs if axis == "x" else ctx.ys) if 0 < c - off < L})
        base = sorted({round(k * grid, 6) for k in range(0, int(L / grid + 1e-9) + 1)} | set(snaps) | {round(L, 6)})
        if mode == "double":
            cds = {round(max(t["base"], d + h), 6), round(t["base"] + EXT, 6), round((D - h) / 2 + h, 6)}
            cds = sorted(c for c in cds if c >= max(t["base"], d + h) - 1e-9 and D - c >= d - 1e-9 and c <= 9.0)
        else:
            cds = [round(D, 6)] if t["base"] <= D <= t["base"] + 3.0 + 1e-9 else []
            # a strip behind the core (>= min_band) goes to an adjoining unit as its L arm
            cds += [round(c, 6) for c in (t["base"] + EXT, t["base"]) if D - c >= P["min_band"] - 1e-9 and round(c, 6) not in cds]
        for cd in cds:
            through = cd - t["base"] >= EXT - 1e-9
            s0 = round(D - cd, 6) if mode != "double" else 0.0
            hv = (s0 + cd - h, s0 + cd)
            for flip in (False, True):
                for mir in (False, True):
                    cbase = {round(k * P["grid_core"], 6) for k in range(int(L / P["grid_core"]) + 1)} | set(snaps) | {0.0}
                    u0s = sorted({g for g in cbase if g <= L - W + 1e-9} | {round(s - W, 6) for s in snaps + [round(L, 6)] if s - W >= 0})
                    for u0 in u0s:
                        u1 = round(u0 + W, 6)
                        stair_left = not mir          # closed side (no arm) when not through
                        if not through and ((u0 if stair_left else L - u1) > eps):
                            continue

                        def uv(a0, a1, v0, v1):
                            if flip:
                                v0, v1 = D - v1, D - v0
                            return (x0 + a0, y0 + v0, x0 + a1, y0 + v1) if axis == "x" else (x0 + v0, y0 + a0, x0 + v1, y0 + a1)

                        def loc(r):
                            a, b = (r[0], r[2]) if not mir else (W - r[2], W - r[0])
                            return uv(u0 + a, u0 + b, s0 + r[1], s0 + r[3])
                        hall = loc(t["hall"](cd))
                        over = loc(t["over"](cd)) if cd - t["base"] > eps else None
                        notch = loc(t["notch"](cd)) if t["notch"](cd) else None
                        extra = ([over] if over and through else []) + ([notch] if notch else [])
                        infill = [over] if over and not through else []
                        block = uv(u0, u1, s0, s0 + cd)
                        mb = P["min_band"]
                        lefts = sorted({g for g in [0.0, u0] + [g for g in base if mb - 1e-9 <= g < u0 - arm + 1e-9] if g < eps or g >= mb - 1e-9})
                        rights = sorted({g for g in [round(L, 6), u1] + [g for g in base if u1 + arm - 1e-9 < g <= L - mb + 1e-9] if L - g < eps or L - g >= mb - 1e-9})
                        for uL in lefts:
                            for uR in rights:
                                bl = L - uR
                                T = lambda w: ["T"] if lo_w - 1e-9 <= w <= hi_w + 1e-9 else []
                                B = ["B"] if mode == "double" else []
                                mL = ["none"] if uL < eps else T(uL) + ["A"] + B
                                mR = ["none"] if bl < eps else T(bl) + ["A"] + B
                                arms = ([uv(uL, u0, *hv)] if u0 - uL > eps else []) + ([uv(u1, uR, *hv)] if uR - u1 > eps else [])
                                for ml in mL:
                                    for mr in mR:
                                        sL = uL if ml == "T" else 0.0
                                        eR = uR if mr == "T" else L
                                        bL = uv(0, uL, *hv) if uL > eps else None
                                        bR = uv(uR, L, *hv) if bl > eps else None
                                        xl = ((bL, "first"),) if ml == "A" and bL else ()
                                        xr = ((bR, "last"),) if mr == "A" and bR else ()
                                        xb = (((bL, "first"),) if ml == "B" and bL else ()) + (((bR, "last"),) if mr == "B" and bR else ())
                                        for sl in (("L", "R") if s0 > eps else (None,)):
                                          slv = uv(u0, u1, 0.0, s0) if sl else None
                                          if (sl == "L" and u0 - sL <= eps) or (sl == "R" and eR - u1 <= eps):
                                            continue
                                          xL = xl + (((slv, "last"),) if sl == "L" else ())
                                          xR = xr + (((slv, "first"),) if sl == "R" else ())
                                          pc = []
                                          if ml == "T":
                                              pc.append((uv(0, uL, 0, D), "through", None, ()))
                                          if mr == "T":
                                              pc.append((uv(uR, L, 0, D), "through", None, ()))
                                          if u0 - sL > eps:
                                              pc.append((uv(sL, u0, 0, hv[0]), "row", axis, xL))
                                          if eR - u1 > eps:
                                              pc.append((uv(u1, eR, 0, hv[0]), "row", axis, xR))
                                          if mode == "double" and eR - sL > eps:
                                              pc.append((uv(sL, eR, cd, D), "row", axis, xb))
                                          yield {"wing": wing, "axis": axis, "L": L, "D": D, "mode": mode, "a": hv[0], "flip": flip,
                                                 "block": block, "lobby": hall, "service": loc(t["stair"]), "core_dims": (W, cd),
                                                 "halls": arms, "pieces": pc, "u0": u0, "uL": uL, "uR": uR, "ends": (ml, mr),
                                                 "proto": {"stair": loc(t["stair"]), "lift": loc(t["lift"]), "hall": hall, "extra": extra,
                                                           "infill": infill, "through": through, "cd": cd, "arr": arr}}
    return gen


def run(plate, mix, arr):
    """The unchanged search and verify. Doors off the band and notch: the search is told of them by
    wrapping _piece_options (doors list); the build by wrapping _typed_polygon and _build."""
    if arr == "block20":
        A._skeletons = ORIG
        s = time.time()
        r = A.assemble_plate(plate["boundary_m"], mix, plate["street_edges"], plate["north_deg"])
        return r, None, time.time() - s
    A._skeletons = make_skeletons(arr)
    o_po, o_b = A._piece_options, A._build
    reg, protos = {}, []

    def gen(wing, ctx, g=A._skeletons):
        for sk in g(wing, ctx):
            reg[sk["lobby"]] = None
            cur["extra"] = sk["proto"]["extra"]
            yield sk
    cur = {"extra": []}
    A._skeletons = gen
    A._piece_options = lambda piece, doors, ctx, w, cache: o_po(piece, list(doors) + [e for e in cur["extra"] if e not in doors], ctx, w, cache)

    def build(sk, var, combo, req, ctx, props):
        sk2 = dict(sk)
        pr = sk["proto"]
        o_tp = A._typed_polygon
        A._typed_polygon = lambda ring, c, doors: o_tp(ring, c, list(doors) + pr["extra"])
        try:
            res = o_b(sk2, var, combo, req, ctx, props)
        finally:
            A._typed_polygon = o_tp
        # doors for verify: the lobby is hall + band + notch
        from shapely.geometry import box
        from shapely.ops import unary_union
        lob = unary_union([box(*pr["hall"])] + [box(*e) for e in pr["extra"]])
        res["cores"][0]["lobby_polygon"] = [[A._r(x), A._r(y)] for x, y in lob.exterior.coords[:-1]]
        res["cores"][0]["proto"] = pr
        return res
    A._build = build
    s = time.time()
    try:
        r = A.assemble_plate(plate["boundary_m"], mix, plate["street_edges"], plate["north_deg"])
    finally:
        A._piece_options, A._build, A._skeletons = o_po, o_b, ORIG
    return r, r["cores"][0]["proto"] if r["cores"] else None, time.time() - s


if __name__ == "__main__":
    lib = json.load(open(REPO / "data/floor_plates/library.json"))
    plates = lib.get("plates", lib)
    plates = list(plates.values()) if isinstance(plates, dict) else plates
    plates = plates + [{"id": "RECT36", "boundary_m": [[0, 0], [36, 0], [36, 15], [0, 15]], "street_edges": [], "north_deg": 0}]
    mixes = {"1110": (1, 1, 1, 0), "1111": (1, 1, 1, 1)}
    out = []
    for p in (plates if "--rect" in sys.argv else plates[:-1]):
        for mn, m in mixes.items():
            for arr in ("block20", "A_up", "B_up", "B_flat"):
                r, pr, dt = run(p, dict(zip(A.TYPES, m)), arr)
                M = r["metrics"]
                print(p["id"], mn, arr, r["status"], "units", M.get("units"), {k: v for k, v in (M.get("achieved_counts") or {}).items() if v},
                      "mixerr", M.get("mix_error_total"), "core", M.get("core_m2"), "commons%", M.get("commons_pct"), "walk", M.get("max_walk_m"),
                      "through", pr and pr["through"], "tried", M.get("candidates_tried"), f"{dt:.0f}s", r["reason"][:70], flush=True)
                out.append({"plate": p["id"], "mix": mn, "arr": arr, "res": r})
    json.dump(out, open(sys.argv[1], "w"))
