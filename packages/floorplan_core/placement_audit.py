"""Programme audit (2026-11-26, dev/diag): what the unit holds against what its type asks.
Pure: reads an observation (graph_tools.observe) and the Spec, no I/O, no model.

`programme_audit(obs, spec, requirements)` -> {unit_type, total_m2, target_m2, min_m2, gap_m2, rooms,
ratios, donors, notes}. Rooms are judged by their group area (a living with its hall arms and open
kitchen part counts as one), target = the room's norm area (`MINIMUM_SIZES`). The ratio table is the
P4 proposal (agent-pass-plan-2026-11-25, section "P4 and P1.5"): BATH/LIV is a hard check in the
sensors, the others are notes. Notes are outside the pass count and never fail a check. A donor is a
room above its allowance (balcony: the ratio limit, others: 1.3 x the norm area) by 1 m2 or more,
with the touching rooms that are short of their norm.
"""

try:                                   # the assembler's per-type targets (the one place they live)
    from packages.floor_plate_design.assembler import PARAMS as _ASM
    TYPE_TARGETS = {t: (v["min_area"], v["target_area"]) for t, v in _ASM["types"].items()}
except Exception:                      # pragma: no cover - floorplan_core used on its own
    TYPE_TARGETS = {"1B1b": (36.0, 50.0), "2B1b": (50.0, 65.0), "2B2b": (55.0, 72.0), "3B2b": (65.0, 90.0)}

# bedrooms -> {ratio name: (limit, kind)}; None = no limit for that count
RATIO_LIMITS = {
    1: {"BATH/LIV": (0.50, "hard")},
    2: {"BATH/LIV": (0.40, "hard"), "KIT/LIV": (0.45, "note"), "BAL/LIV": (0.53, "note"),
        "BED/MBED": (1.25, "note")},
    3: {"BATH/LIV": (0.40, "hard"), "KIT/LIV": (0.39, "note"), "BAL/LIV": (0.40, "note"),
        "BED/MBED": (1.25, "note")},
}
DONOR_FACTOR = 1.3     # a room above 1.3 x its norm area has area to give (balcony: ratio limit instead)
DONOR_MIN_M2 = 1.0
HALL_NOTE_M2 = 6.0       # hall area above this is a note (Camilo 2026-11-26), not a check
SKIP_LABELS = {"hallway", "storage", "entrance"}


def _n(v):
    """Number to one decimal for text."""
    return "-" if v is None else f"{v:.1f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def _base(rid):
    return str(rid).split("/", 1)[0]


def unit_type(requirements):
    r = requirements or {}
    try:
        return f"{int(r.get('bedrooms'))}B{int(r.get('bathrooms', 1))}b"
    except (TypeError, ValueError):
        return None


def _rooms(obs):
    """-> {room id: {id, label, area_m2, min_area_m2}}; one entry per room (whole or primary node),
    area = group area when the node has one."""
    out = {}
    for rid, r in sorted(obs["rooms"].items()):
        if r.get("kind") not in ("whole", "primary") or r.get("label") in SKIP_LABELS:
            continue
        a = r.get("group_area_m2") if r.get("group_area_m2") is not None else r.get("area_m2")
        if a is None:
            continue
        out[_base(rid)] = {"id": rid, "label": r["label"], "area_m2": float(a),
                           "min_area_m2": float(r.get("norm_area_m2") or r.get("min_area_m2") or 0.0)}
    return out


def programme_audit(obs, spec, requirements):
    rooms = _rooms(obs)
    total = sum((r.get("area_m2") or 0.0) for r in obs["rooms"].values())
    ut = unit_type(requirements)
    mn, tgt = TYPE_TARGETS.get(ut, (None, None))
    beds = int((requirements or {}).get("bedrooms") or 0)
    rows = []
    for b, r in sorted(rooms.items()):
        d = r["area_m2"] - r["min_area_m2"]
        rows.append({"id": r["id"], "label": r["label"], "area_m2": round(r["area_m2"], 2),
                     "share": round(r["area_m2"] / total, 3) if total else None,
                     "target_m2": r["min_area_m2"], "min_m2": r["min_area_m2"],
                     "diff_m2": round(d, 2), "status": "short" if d < -1e-6 else "ok"})
    lab = {}
    for r in rooms.values():
        lab.setdefault(r["label"], []).append(r["area_m2"])
    liv = sum(lab.get("living", [])) or None
    ratios = []
    table = RATIO_LIMITS.get(min(max(beds, 1), 3), {}) if beds else {}

    def add(name, num):
        if name not in table or liv is None or num is None:
            return
        lim, kind = table[name]
        v = num / liv
        ratios.append({"name": name, "value": round(v, 2), "limit": lim, "kind": kind, "over": v > lim + 1e-9})
    add("BATH/LIV", sum(lab.get("bathroom", [])) or None)
    add("KIT/LIV", sum(lab.get("kitchen", [])) or None)
    add("BAL/LIV", sum(lab.get("balcony", [])) or None)
    bed, mbed = sum(lab.get("bedroom", [])) or None, sum(lab.get("master_bedroom", [])) or None
    if bed and mbed and "BED/MBED" in table:
        lim, kind = table["BED/MBED"]
        v = max(lab["bedroom"]) / max(lab["master_bedroom"])
        ratios.append({"name": "BED/MBED", "value": round(v, 2), "limit": lim, "kind": kind, "over": v > lim + 1e-9})
    # donors: rooms above their allowance, with the short rooms they touch
    touch = {}
    for e in spec.get("adjacencies") or []:
        u, v = _base(e["u"]), _base(e["v"])
        if u != v:
            touch.setdefault(u, set()).add(v)
            touch.setdefault(v, set()).add(u)
    donors = []
    for b, r in sorted(rooms.items()):
        allow = DONOR_FACTOR * r["min_area_m2"]
        if r["label"] == "balcony" and liv:
            lim = table.get("BAL/LIV", (None,))[0]
            allow = max(r["min_area_m2"], lim * liv) if lim else allow
        ex = r["area_m2"] - allow
        if ex >= DONOR_MIN_M2:
            short = [rooms[x]["id"] for x in sorted(touch.get(b, ())) if x in rooms
                     and rooms[x]["area_m2"] < rooms[x]["min_area_m2"] - 1e-6]
            donors.append({"id": r["id"], "label": r["label"], "excess_m2": round(ex, 2), "gives_to": short})
    notes = []
    if tgt is not None:
        if total < mn:
            notes.append(f"unit {_n(total)} m2 is under the {ut} minimum {_n(mn)} m2")
        elif total < tgt:
            notes.append(f"unit {_n(total)} m2 is {_n(tgt - total)} m2 under the {ut} target {_n(tgt)} m2")
    short_sum = sum(-x["diff_m2"] for x in rows if x["status"] == "short")
    if short_sum > 0:
        notes.append(f"rooms are short of their norm by {_n(short_sum)} m2 in total")
    for x in ratios:
        if x["over"]:
            notes.append(f"{x['name']} {x['value']:.2f} is over {x['limit']:.2f} ({x['kind']})")
    hall_m2 = sum((r.get("area_m2") or 0.0) for r in obs["rooms"].values() if r.get("label") == "hallway")
    if hall_m2 > HALL_NOTE_M2 + 1e-9:
        notes.append(f"hall area {_n(hall_m2)} m2 is over {_n(HALL_NOTE_M2)} m2")
    for r in rows:
        if r["label"] == "balcony" and r["share"] is not None and r["share"] >= 0.2:
            notes.append(f"{r['id']} (balcony) is {round(100 * r['share'])}% of the unit")
    for d in donors:
        notes.append(f"{d['id']} ({d['label']}) holds {_n(d['excess_m2'])} m2 above its allowance"
                     + (f"; touches short rooms {', '.join(d['gives_to'])}" if d["gives_to"] else ""))
    return {"unit_type": ut, "total_m2": round(total, 2), "target_m2": tgt, "min_m2": mn,
            "gap_m2": None if tgt is None else round(total - tgt, 2),
            "rooms": rows, "ratios": ratios, "donors": donors, "notes": notes}


def audit_text(a):
    """The audit as brief lines (digest section)."""
    L = [f"PROGRAMME AUDIT (notes are outside the pass count)"]
    t = f"unit {a['unit_type'] or '?'}: {_n(a['total_m2'])} m2"
    if a["target_m2"] is not None:
        t += f"; target {_n(a['target_m2'])}, minimum {_n(a['min_m2'])}, gap {a['gap_m2']:+.1f} m2"
    L.append(t)
    for r in a["rooms"]:
        L.append(f"  {r['id']} {r['label']}: {_n(r['area_m2'])} m2, {round(100 * (r['share'] or 0))}% of the unit; "
                 f"norm {_n(r['target_m2'])} m2 ({r['diff_m2']:+.1f})")
    if a["ratios"]:
        L.append("  ratios: " + "; ".join(f"{x['name']} {x['value']:.2f} (limit {x['limit']:.2f}, {x['kind']}"
                                          f"{', OVER' if x['over'] else ''})" for x in a["ratios"]))
    for n in a["notes"]:
        L.append("  note: " + n)
    return "\n".join(L) + "\n"
