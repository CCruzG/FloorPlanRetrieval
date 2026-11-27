"""Circulation core as boxes (spec: workspace projects/project-44/docs/circulation-core-spec-2026-11-25.md).

Pure geometry, no Flask, no shapely. Replaces the 20 m2 block of the plate assembler when
`assemble_plate(core_model="boxes")`. A core is a stair box, a lift box and a variable hall.
Arrangements (names used in outputs): "A", "A1", "B" (orientation "upright" or "flat"), "C".

Frame of a template: wing-local coordinates (u along the wing from the block's left edge, v from the
wing's near facade, before any flip). Rect = (u0, v0, u1, v1). A door is a degenerate rect
(u0, v0, u1, v1) with u0 == u1 or v0 == v1 (a segment on a box wall).
Every length is in PARAMS["core"] (metres); the assembler keeps that dict as PARAMS["core"].

    lift_w(n)                   outer length of a box with n lifts: wall + n * (shaft_w + wall)
    lifts_required(rooms, f)    max(1, ceil(rooms * floors / rooms_per_lift))
    core_templates(n, D, mode, arr, ...) -> list of template dicts for one arrangement
    check_template(t)           problems found in a template (empty list = sound)
"""
import math

from .massing import _storeys_allowed  # shared with the building (floors after the height limit)

CORE_PARAMS = {
    "stair_w": 3.2, "stair_l": 6.0,
    "stair_door_w": 1.0, "stair_door_off": 0.4,   # door on a long side, 0.4 m from the landing end
    "wall": 0.2,
    "lift_d": 2.0, "shaft_w": 1.6, "car_d": 1.2, "lift_door_w": 1.0,
    "hall_w_A": 2.4,                              # A: hall width, minimum
    "hall_w_A1": 2.0,                             # A1: hall width, minimum (length variable)
    "hall_w_C": 2.0, "hall_l_C": 2.4,             # C: minimums
    "ext_w": 1.5,                                 # minimum width of an extension (band, arm, strip given to a unit)
    "rooms_per_lift": 60,                         # placeholder, no source
    "max_lifts": 3,                               # placeholder, no source
    "max_cd": 9.0,                                # block depth cap for the facade-end arrangements
    "arrangements": ("A", "B_up", "B_flat", "A1", "C"),
}

ARRANGEMENTS = {"A": ("A", "upright"), "B_up": ("B", "upright"), "B_flat": ("B", "flat"),
                "A1": ("A1", "along"), "C": ("C", "along")}
EPS = 1e-6


def _p(params):
    return params if params is not None else CORE_PARAMS


def lift_w(n, params=None):
    c = _p(params)
    return round(c["wall"] + n * (c["shaft_w"] + c["wall"]), 6)


def hall_l_A(n, params=None):
    c = _p(params)
    return max(c["stair_l"], lift_w(n, c))


def hall_l_B(params=None):
    c = _p(params)
    return round(c["stair_l"] - c["lift_d"], 6)


def hall_w_C(n, params=None):
    """C: 2.0 m minimum; wide enough for the doors of n lifts side by side across the hall."""
    c = _p(params)
    return max(c["hall_w_C"], round((n - 1) * (c["shaft_w"] + c["wall"]) + c["lift_door_w"], 6))


def lifts_required(rooms, floors, params=None):
    """Lifts the building needs: max(1, ceil(rooms_per_floor * floors / rooms_per_lift)).
    A room is a bedroom. `floors` is the count the building reaches after the height limit."""
    c = _p(params)
    return max(1, int(math.ceil(rooms * floors / c["rooms_per_lift"] - 1e-9)))


def floors_after_height_limit(storeys, floor_to_floor_m, ground_floor_to_floor_m, max_height_m=None):
    """Floors the building reaches under the height limit: the same function the massing uses."""
    return _storeys_allowed(storeys, floor_to_floor_m, ground_floor_to_floor_m, max_height_m)


# ── doors ────────────────────────────────────────────────────────────────────

def _lift_doors(vertical_wall_u, v_start, n, c):
    """n doors on a wall at u = vertical_wall_u, shafts stacked along v from v_start."""
    out = []
    for i in range(n):
        ctr = v_start + c["wall"] + c["shaft_w"] / 2 + i * (c["shaft_w"] + c["wall"])
        out.append((vertical_wall_u, round(ctr - c["lift_door_w"] / 2, 6), vertical_wall_u, round(ctr + c["lift_door_w"] / 2, 6)))
    return out


def _lift_doors_h(horizontal_wall_v, u_start, n, c):
    """n doors on a wall at v = horizontal_wall_v, shafts side by side along u from u_start."""
    out = []
    for i in range(n):
        ctr = u_start + c["wall"] + c["shaft_w"] / 2 + i * (c["shaft_w"] + c["wall"])
        out.append((round(ctr - c["lift_door_w"] / 2, 6), horizontal_wall_v, round(ctr + c["lift_door_w"] / 2, 6), horizontal_wall_v))
    return out


def _r6(r):
    return tuple(round(v, 6) for v in r)


# ── templates ────────────────────────────────────────────────────────────────

def _block_cds(base, D, mode, d, h, ext, min_band, c):
    """Block depths to try for A and B (stair on the facade; hall line at the block's far end)."""
    if mode == "double":
        cs = {round(max(base, d + h), 6), round(base + ext, 6), round((D - h) / 2 + h, 6)}
        return sorted(x for x in cs if x >= max(base, d + h) - 1e-9 and D - x >= d - 1e-9 and x <= c["max_cd"] + 1e-9)
    cds = []
    if base - 1e-9 <= D <= base + 3.0 + 1e-9:
        cds.append(round(D, 6))
    for x in (base + ext, base):
        x = round(x, 6)
        if D - x >= min_band - 1e-9 and x not in cds:
            cds.append(x)
    return cds


def _block_templates(key, n, D, mode, d, h, c):
    """A, B upright and B flat: the stair stands on the facade; the hall line (width h) is at the far end."""
    arr, orient = ARRANGEMENTS[key]
    SW, SL, LD, LW, HA = c["stair_w"], c["stair_l"], c["lift_d"], lift_w(n, c), c["hall_w_A"]
    ext = c["ext_w"]
    out = []
    if key == "A":
        W, base, hl = SW + HA + LD, hall_l_A(n, c), hall_l_A(n, c)
    elif key == "B_up":
        W, base = SW + LW, SL
    else:
        W, base = SL, SW + LW
    for cd in _block_cds(base, D, mode, d, h, ext, ext, c):
        s0 = 0.0 if mode == "double" else round(D - cd, 6)
        top = round(s0 + cd, 6)
        hv = (round(top - h, 6), top)
        through = cd - base >= ext - 1e-9
        t = {"key": key, "arrangement": arr, "orientation": orient, "n": n, "kind": "block", "W": round(W, 6),
             "cd": cd, "s0": s0, "top": top, "through": through, "hv": hv, "hw": h, "mode": mode}
        if key == "A":
            stair = (0, s0, SW, s0 + SL)
            lift = (SW + HA, s0, W, s0 + LW)
            hall = [(SW, s0, SW + HA, s0 + hl)]
            growth = [(SW, s0 + hl, SW + HA, top)] if top - (s0 + hl) > EPS else []
            over = (0, s0 + SL, SW, top) if top - (s0 + SL) > EPS else None
            notch = (SW + HA, s0 + LW, W, top)
            sdoor = (SW, s0 + SL - c["stair_door_off"] - c["stair_door_w"], SW, s0 + SL - c["stair_door_off"])
            ldoors = _lift_doors(SW + HA, s0, n, c)
            arm_hi = SW + HA if s0 + LW <= hv[0] + EPS else None
            t.update(stair_edge="u_hi", landing="v_hi")
        elif key == "B_up":
            stair = (0, s0, SW, s0 + SL)
            lift = (SW, s0, W, s0 + LD)
            hall = [(SW, s0 + LD, W, s0 + SL)]
            growth = [(SW, s0 + SL, W, top)] if top - (s0 + SL) > EPS else []
            over = (0, s0 + SL, SW, top) if top - (s0 + SL) > EPS else None
            notch = None
            sdoor = (SW, s0 + SL - c["stair_door_off"] - c["stair_door_w"], SW, s0 + SL - c["stair_door_off"])
            ldoors = _lift_doors_h(s0 + LD, SW, n, c)
            arm_hi = W
            t.update(stair_edge="u_hi", landing="v_hi")
        else:
            stair = (0, s0, SL, s0 + SW)
            lift = (0, s0 + SW, LD, s0 + SW + LW)
            hall = [(LD, s0 + SW, SL, s0 + SW + LW)]
            growth = [(LD, s0 + SW + LW, SL, top)] if top - (s0 + SW + LW) > EPS else []
            over = (0, s0 + SW + LW, LD, top) if top - (s0 + SW + LW) > EPS else None
            notch = None
            sdoor = (SL - c["stair_door_off"] - c["stair_door_w"], s0 + SW, SL - c["stair_door_off"], s0 + SW)
            ldoors = _lift_doors(LD, s0 + SW, n, c)
            arm_hi = SL
            t.update(stair_edge="v_hi", landing="u_hi")
        if mode == "single" and top > D + EPS:
            continue
        t.update(stair=_r6(stair), lift=_r6(lift), hall=[_r6(r) for r in hall], growth=[_r6(r) for r in growth],
                 over=_r6(over) if over else None, notch=_r6(notch) if notch else None,
                 stair_door=_r6(sdoor), lift_doors=[_r6(r) for r in ldoors],
                 arm_lo=0.0 if through else None, arm_hi=arm_hi,
                 obst_N=[{"u": (0.0, round(W, 6)), "strip": (0.0, 0.0, round(W, 6), s0) if s0 > EPS else None}],
                 obst_F=[])
        # the lift or stair end must stay clear of the hall line on a side that takes an arm
        out.append(t)
    return out


def _a1_templates(n, D, d, c):
    """A1: the hall runs along the wing, stair flat on the near side, lift on the far side."""
    SW, SL, LD, LW = c["stair_w"], c["stair_l"], c["lift_d"], lift_w(n, c)
    hw = c["hall_w_A1"]
    ext = c["ext_w"]
    out = []
    a_opts = sorted({round(d, 6), round((D - hw) / 2, 6), round(D - hw - d, 6)})
    for a in a_opts:
        if a < d - 1e-9 or D - a - hw < d - 1e-9 or a - SW < ext - 1e-9:
            continue
        sF = round(D - (a + hw + LD), 6)
        if not (abs(sF) < 1e-9 or sF >= ext - 1e-9):
            continue
        for var in ("aligned", "seq"):
            W = SL if var == "aligned" else SL + LW
            W = round(max(W, SL, LW), 6)
            lu0 = 0.0 if var == "aligned" else SL
            lift = (lu0, a + hw, lu0 + LW, a + hw + LD)
            stair = (0, a - SW, SL, a)
            hall = [(0, a, W, a + hw)]
            strip_n = (0.0, 0.0, SL, a - SW)
            strip_f = (lu0, a + hw + LD, lu0 + LW, D) if sF > EPS else None
            t = {"key": "A1", "arrangement": "A1", "orientation": "along", "n": n, "kind": "line", "variant": var,
                 "W": W, "cd": round(a + hw + LD, 6), "s0": 0.0, "top": round(a + hw + LD, 6), "through": True,
                 "hv": (round(a, 6), round(a + hw, 6)), "hw": hw, "mode": "double",
                 "stair": _r6(stair), "lift": _r6(lift), "hall": [_r6(r) for r in hall], "growth": [], "over": None,
                 "notch": None,
                 "stair_door": _r6((SL - c["stair_door_off"] - c["stair_door_w"], a, SL - c["stair_door_off"], a)),
                 "lift_doors": [_r6(r) for r in _lift_doors_h(a + hw, lu0, n, c)],
                 "arm_lo": 0.0, "arm_hi": W, "stair_edge": "v_hi", "landing": "u_hi",
                 "obst_N": [{"u": (0.0, SL), "strip": _r6(strip_n)}],
                 "obst_F": [{"u": (lu0, round(lu0 + LW, 6)), "strip": _r6(strip_f) if strip_f else None}]}
            out.append(t)
    return out


def _c_templates(n, D, mode, d, L, c):
    """C: the hall runs along the wing with the stair across one end and the lift closing the other.
    The core spans the wing (u from 0 to L); the hall grows to fill it. Closed at both ends."""
    SW, SL, LD, LW = c["stair_w"], c["stair_l"], c["lift_d"], lift_w(n, c)
    hw = hall_w_C(n, c)
    ext = c["ext_w"]
    Wmin = SW + c["hall_l_C"] + LD
    W = Wmin if L is None else L
    if W < Wmin - 1e-9:
        return []
    W = round(W, 6)
    out = []
    if mode == "double":
        a_opts = sorted({round(d, 6), round((D - hw) / 2, 6), round(D - hw - d, 6)})
    else:
        a_opts = [round(D - hw, 6)]
    for a in a_opts:
        if a < d - 1e-9 or (mode == "double" and D - a - hw < d - 1e-9):
            continue
        for var in (("stairN", "stairF") if mode == "double" else ("stairN",)):
            if var == "stairN":
                sv0, sv1 = a + hw - SL, a + hw
                strip_s = sv0                     # thickness behind the stair on the near side
                sdoor_v = (a + hw - c["stair_door_off"] - c["stair_door_w"], a + hw - c["stair_door_off"])
            else:
                sv0, sv1 = a, a + SL
                strip_s = D - sv1
                sdoor_v = (a + c["stair_door_off"], a + c["stair_door_off"] + c["stair_door_w"])
            if not (abs(strip_s) < 1e-9 or strip_s >= ext - 1e-9):
                continue
            hl = W - SW - LD
            lv0 = a + (hw - LW) / 2
            lv1 = lv0 + LW
            stair = (0, sv0, SW, sv1)
            lift = (W - LD, lv0, W, lv1)
            hall = [(SW, a, W - LD, a + hw)]
            obstN, obstF = [], []
            if sv0 < a - EPS:
                obstN.append({"u": (0.0, SW), "strip": _r6((0, 0, SW, sv0)) if sv0 > EPS else None})
            if sv1 > a + hw + EPS:
                obstF.append({"u": (0.0, SW), "strip": _r6((0, sv1, SW, D)) if D - sv1 > EPS else None})
            if lv0 < a - EPS:
                obstN.append({"u": (W - LD, W), "strip": _r6((W - LD, 0, W, lv0)) if lv0 > EPS else None})
            if lv1 > a + hw + EPS:
                obstF.append({"u": (W - LD, W), "strip": _r6((W - LD, lv1, W, D)) if D - lv1 > EPS else None})
            if any(o["strip"] is not None and min(o["strip"][2] - o["strip"][0], o["strip"][3] - o["strip"][1]) < ext - 1e-9
                   for o in obstN + obstF):
                continue
            t = {"key": "C", "arrangement": "C", "orientation": "along", "n": n, "kind": "line", "variant": var,
                 "W": W, "cd": round(D, 6), "s0": 0.0, "top": round(max(sv1, lv1, a + hw), 6), "through": False,
                 "hv": (round(a, 6), round(a + hw, 6)), "hw": hw, "mode": mode,
                 "stair": _r6(stair), "lift": _r6(lift), "hall": [_r6(r) for r in hall], "growth": [], "over": None,
                 "notch": None,
                 "stair_door": _r6((SW, sdoor_v[0], SW, sdoor_v[1])),
                 "lift_doors": [_r6(r) for r in _lift_doors(W - LD, lv0, n, c)],
                 "arm_lo": None, "arm_hi": None, "stair_edge": "u_hi",
                 "landing": "v_hi" if var == "stairN" else "v_lo",
                 "obst_N": obstN, "obst_F": obstF}
            out.append(t)
    return out


def core_templates(n, D, mode, arr, min_depth=5.0, hall_w=1.5, L=None, params=None):
    """Templates of one arrangement (`arr`: "A", "B_up", "B_flat", "A1" or "C") for n lifts in a wing of
    depth D and access `mode` ("double" or "single"). L (wing length) fixes the hall length of C.
    Each template lists stair, lift, base hall, hall growth, the strip over a box end (`over`: a band when an
    arm uses it, else infill), the notch (A), the arm attach points, the strips behind boxes that go to an
    adjoining unit, and the stair and lift doors. Returns [] when nothing fits."""
    c = _p(params)
    if mode not in ("double", "single"):
        return []
    if arr in ("A", "B_up", "B_flat"):
        return _block_templates(arr, n, D, mode, min_depth, hall_w, c)
    if arr == "A1":
        return _a1_templates(n, D, min_depth, c) if mode == "double" else []
    if arr == "C":
        return _c_templates(n, D, mode, min_depth, L, c)
    raise ValueError(f"unknown arrangement '{arr}'")


# ── checks on a template ─────────────────────────────────────────────────────

def _on_edge(seg, rect, eps=1e-6):
    """Segment lies on the boundary of rect (axis-aligned)."""
    x0, y0, x1, y1 = seg
    if abs(x0 - x1) < eps:
        if abs(x0 - rect[0]) < eps or abs(x0 - rect[2]) < eps:
            return y0 >= rect[1] - eps and y1 <= rect[3] + eps
    elif abs(y0 - y1) < eps:
        if abs(y0 - rect[1]) < eps or abs(y0 - rect[3]) < eps:
            return x0 >= rect[0] - eps and x1 <= rect[2] + eps
    return False


def _on_hall(seg, hall_rects, eps=1e-6):
    """Segment lies on the outline of a hall rect, or on the line between hall rects (hall covers it from one side)."""
    return any(_on_edge(seg, r, eps) for r in hall_rects)


def _overlap(a, b):
    return (min(a[2], b[2]) - max(a[0], b[0])) > 1e-6 and (min(a[3], b[3]) - max(a[1], b[1])) > 1e-6


def check_template(t, params=None):
    """Problems found in a template (empty list = sound): door sizes, stair door 0.4 m from the landing end,
    doors on the hall, the stair's landing end on the hall, parts that overlap."""
    c = _p(params)
    bad = []
    parts = {"stair": t["stair"], "lift": t["lift"]}
    for i, r in enumerate(t["hall"]):
        parts[f"hall{i}"] = r
    for i, r in enumerate(t["growth"]):
        parts[f"growth{i}"] = r
    if t.get("over"):
        parts["over"] = t["over"]
    if t.get("notch"):
        parts["notch"] = t["notch"]
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if _overlap(parts[names[i]], parts[names[j]]):
                bad.append(f"overlap {names[i]}/{names[j]}")
    hall = t["hall"] + t["growth"]
    sd = t["stair_door"]
    length = abs(sd[2] - sd[0]) + abs(sd[3] - sd[1])
    if abs(length - c["stair_door_w"]) > 1e-6:
        bad.append("stair door width")
    st = t["stair"]
    if not _on_edge(sd, st):
        bad.append("stair door not on a stair wall")
    # long side: the door wall runs along the stair's long dimension
    long_is_v = (st[3] - st[1]) >= (st[2] - st[0])
    vertical_door = abs(sd[0] - sd[2]) < 1e-9
    if long_is_v != vertical_door:
        bad.append("stair door not on a long side")
    # 0.4 m from the landing end (one of the two ends of that side)
    lo, hi = (st[1], st[3]) if vertical_door else (st[0], st[2])
    dlo, dhi = (sd[1], sd[3]) if vertical_door else (sd[0], sd[2])
    if not (abs(dhi - hi + c["stair_door_off"]) < 1e-6 or abs(dlo - lo - c["stair_door_off"]) < 1e-6):
        bad.append("stair door not 0.4 m from an end")
    if not _on_hall(sd, hall):
        bad.append("stair door not on the hall")
    for k, ld in enumerate(t["lift_doors"]):
        if abs(abs(ld[2] - ld[0]) + abs(ld[3] - ld[1]) - c["lift_door_w"]) > 1e-6:
            bad.append(f"lift door {k} width")
        if not _on_edge(ld, t["lift"]):
            bad.append(f"lift door {k} not on the lift wall")
        if not _on_hall(ld, hall):
            bad.append(f"lift door {k} not on the hall")
    if len(t["lift_doors"]) != t["n"]:
        bad.append("lift door count")
    # box sizes
    lb = t["lift"]
    ldims = sorted((round(lb[2] - lb[0], 6), round(lb[3] - lb[1], 6)))
    if t["key"] in ("A", "B_up", "B_flat", "A1", "C"):
        lw = lift_w(t["n"], c)
        if abs(ldims[0] - c["lift_d"]) > 1e-6 or abs(ldims[1] - lw) > 1e-6:
            bad.append("lift box size")
    sdims = sorted((round(st[2] - st[0], 6), round(st[3] - st[1], 6)))
    if abs(sdims[0] - c["stair_w"]) > 1e-6 or abs(sdims[1] - c["stair_l"]) > 1e-6:
        bad.append("stair box size")
    return bad
