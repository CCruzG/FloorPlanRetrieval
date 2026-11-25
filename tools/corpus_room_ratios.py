"""Corpus room-size evidence (2026-11-25): absolute area, share of unit area, ratio to living,
and room pairs, per room type, over curated RPlan plans (data/curation/excluded_c1.txt dropped).
Drawn area m2 = polygon area * 324 (18 m scale squared). Read-only. Writes
data/outputs/diagnostics/corpus_room_ratios_2026-11-25.{json,md}."""
import collections, gzip, json, sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from shapely.geometry import Polygon  # noqa: E402
from packages.floorplan_core.topo_signature import _label  # noqa: E402
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data"
OUT = REPO / "data/outputs/diagnostics"
SCALE = 324
DEG_M2 = 0.1
TYPES = {"MBED": "master_bedroom", "BED": "bedroom", "BATH": "bathroom", "KIT": "kitchen",
         "BAL": "balcony", "LIV": "living", "STUDY": "study", "STORAGE": "storage", "DINING": "dining"}
LAB2T = {v: k for k, v in TYPES.items()}
BANDS = [("<45", 0, 45), ("45-60", 45, 60), ("60-75", 60, 75), ("75-90", 75, 90), (">=90", 90, 1e9)]
APP = {"1B 36-50": (1, 36, 50), "2B 50-72": (2, 50, 72), "3B 65-90": (3, 65, 90)}
PCTS = (1, 5, 50, 95, 99)


def one(args):
    f, nodeliv = args
    p = json.load(open(f))
    rooms = p.get("rooms") or []
    R, deg = [], 0
    for r in rooms:
        try:
            a = Polygon(r["polygon"]).buffer(0).area * SCALE
        except Exception:
            a = 0.0
        if a < DEG_M2:
            deg += 1
            continue
        R.append((r["id"], _label(r), a))
    by = collections.defaultdict(list)
    for rid, lab, a in R:
        by[LAB2T.get(lab, "OTHER")].append((rid, a))
    ua = sum(a for _, _, a in R)
    uab = sum(a for _, lab, a in R if lab != "balcony")
    nb = len(by["BED"]) + len(by["MBED"])
    livw = sum(a for _, a in by["LIV"])
    livn = sum(nodeliv.values())
    livroom_nh = nodeliv
    M = collections.defaultdict(list)
    for T in TYPES:
        for rid, a in by[T]:
            if T == "BAL" or uab <= 0:
                sh = a / uab if uab > 0 else None
            else:
                sh = a / uab
            M[T + "_abs"].append(a)
            if sh is not None:
                M[T + "_share"].append(sh)
            if livw > 0:
                M[T + "_rliv"].append(a / livw)
            if T == "LIV":
                nh = livroom_nh.get(rid)
                if nh and nh > 0:
                    M["LIV_nohall_abs"].append(nh)
                    M["LIV_nohall_share"].append(nh / uab)
            elif livn > 0:
                M[T + "_rlivnh"].append(a / livn)
    # plan-level totals and pairs
    ba = [a for _, a in by["BAL"]]; ta = [a for _, a in by["BATH"]]
    bed = [a for _, a in by["BED"]]; mb = [a for _, a in by["MBED"]]
    kit = sum(a for _, a in by["KIT"])
    if ba:
        M["BAL_tot_abs"].append(sum(ba)); M["BAL_tot_share"].append(sum(ba) / uab)
        M["BAL_max_abs"].append(max(ba))
        if livw > 0: M["BAL_tot_rliv"].append(sum(ba) / livw)
    if ta:
        M["BATH_tot_abs"].append(sum(ta)); M["BATH_tot_share"].append(sum(ta) / uab)
        if livw > 0: M["BATH_tot_rliv"].append(sum(ta) / livw)
    M["BATH_count"].append(len(ta)); M["BAL_count"].append(len(ba))
    if bed and mb:
        M["pair_BEDmax_MBED"].append(max(bed) / max(mb)); M["pair_BEDmin_MBED"].append(min(bed) / max(mb))
    if ta and mb: M["pair_BATHmax_MBED"].append(max(ta) / max(mb))
    if ta and bed:
        M["pair_BATHmax_BEDmax"].append(max(ta) / max(bed)); M["pair_BATHmax_BEDmin"].append(max(ta) / min(bed))
    if kit and mb: M["pair_KIT_MBED"].append(kit / max(mb))
    if ba and mb:
        M["pair_BALmax_MBED"].append(max(ba) / max(mb)); M["pair_BALtot_MBED"].append(sum(ba) / max(mb))
    if kit and livw > 0: M["pair_KIT_LIVwhole_sum"].append(kit / livw)
    if kit and livn > 0: M["pair_KIT_LIVnohall_sum"].append(kit / livn)
    if ba and livw > 0: M["pair_BALtot_LIV"].append(sum(ba) / livw)
    missing = [T for T in ("MBED", "BED", "BATH", "KIT", "BAL", "LIV") if not by[T]]
    return dict(id=f.stem, ua=ua, uab=uab, nb=nb, deg=deg, missing=missing, M=dict(M),
                labels=collections.Counter(lab for _, lab, _ in R), nliv=len(by["LIV"]))


def pct(v, q):
    n = len(v)
    return v[min(n - 1, int(n * q / 100))]


def dist(v, thr=()):
    v = sorted(v); n = len(v)
    if not n:
        return {"n": 0}
    d = {"n": n, **{f"p{q}": round(pct(v, q), 4) for q in PCTS}}
    for t in thr:
        d[f"over_{t}_pct"] = round(100 * sum(x > t for x in v) / n, 2)
    return d


THR = {"BATH_rliv": (.3, .4, .5), "BATH_rlivnh": (.3, .4, .5), "BATH_tot_rliv": (.3, .4, .5),
       "BAL_rliv": (.3, .5, .75, 1.0), "BAL_tot_rliv": (.3, .5, .75, 1.0), "BAL_share": (.05, .1, .15, .2),
       "BAL_tot_share": (.05, .1, .15, .2), "pair_BEDmax_MBED": (1.0, 1.25, 1.5),
       "pair_BATHmax_BEDmax": (.5, .75, 1.0), "pair_BATHmax_MBED": (.5, .75, 1.0),
       "pair_BALmax_MBED": (.5, .75, 1.0), "pair_BALtot_MBED": (.5, .75, 1.0), "pair_KIT_MBED": (.5, .75, 1.0)}


def agg(plans):
    keys = set()
    for p in plans:
        keys |= set(p["M"])
    out = {"plans": len(plans)}
    for k in sorted(keys):
        v = [x for p in plans for x in p["M"].get(k, [])]
        out[k] = dist(v, THR.get(k, ()))
    return out


def pct_pairs(plans):
    def share(key, cond):
        v = [x for p in plans for x in p["M"].get(key, [])]
        return {"n": len(v), "pct": round(100 * sum(cond(x) for x in v) / len(v), 2) if v else None}
    return {"BEDmax_gt_MBED": share("pair_BEDmax_MBED", lambda x: x > 1),
            "BATHmax_gt_BEDmax": share("pair_BATHmax_BEDmax", lambda x: x > 1),
            "BALmax_gt_MBED": share("pair_BALmax_MBED", lambda x: x > 1)}


def main():
    ex = set((REPO / "data/curation/excluded_c1.txt").read_text().split())
    files = [f for f in sorted((DATA / "RPlan-dataset-json").glob("*.json")) if f.stem not in ex]
    nodeliv = collections.defaultdict(dict)
    with gzip.open(DATA / "RPlan-node-graph/node_graph_v1.2.jsonl.gz", "rt") as h:
        next(h)
        for line in h:
            j = json.loads(line)
            for n in j["nodes"]:
                if n["room_label"] == "LivingRoom" and n["kind"] not in ("circ", "stor"):
                    nodeliv[str(j["id"])][n["room_id"]] = nodeliv[str(j["id"])].get(n["room_id"], 0) + n["area_m2"]
    with Pool() as pool:
        P = pool.map(one, [(f, nodeliv.get(f.stem, {})) for f in files], chunksize=200)
    # scale check on plan 0
    p0 = json.load(open(DATA / "RPlan-dataset-json/0.json"))
    ng0 = {}
    with gzip.open(DATA / "RPlan-node-graph/node_graph_v1.2.jsonl.gz", "rt") as h:
        next(h)
        for line in h:
            j = json.loads(line)
            if str(j["id"]) == "0":
                ng0 = {n["room_id"]: n["area_m2"] for n in j["nodes"] if n["kind"] == "whole"}; break
    scale = {r["id"]: {"poly_x324": round(Polygon(r["polygon"]).buffer(0).area * 324, 3), "node_graph_m2": ng0.get(r["id"])}
             for r in p0["rooms"] if r["id"] in ng0}
    out = {"plans": len(P), "scale_check_plan0": scale,
           "degenerate": {"rule": f"room area < {DEG_M2} m2 excluded", "plans_with_degenerate": sum(p["deg"] > 0 for p in P),
                          "rooms_excluded": sum(p["deg"] for p in P)},
           "label_counts_rooms": dict(sum((p["labels"] for p in P), collections.Counter()).most_common()),
           "plans_with_multiple_LIV_polygons": sum(p["nliv"] > 1 for p in P),
           "missing_types": {T: sum(T in p["missing"] for p in P) for T in ("MBED", "BED", "BATH", "KIT", "BAL", "LIV")},
           "missing_n_types_per_plan": dict(collections.Counter(len(p["missing"]) for p in P)),
           "unit_area_with_balconies": dist([p["ua"] for p in P]), "unit_area_no_balconies": dist([p["uab"] for p in P]),
           "bedroom_count_dist": dict(sorted(collections.Counter(p["nb"] for p in P).items()))}
    nbk = lambda p: min(p["nb"], 4)
    bandk = lambda p: next(b[0] for b in BANDS if b[1] <= p["uab"] < b[2])
    out["bathroom_count_dist"] = dict(sorted(collections.Counter(len(p["M"].get("BATH_abs", [])) for p in P).items()))
    out["balcony_count_dist"] = dict(sorted(collections.Counter(len(p["M"].get("BAL_abs", [])) for p in P).items()))
    S = {"all": P}
    for k in (1, 2, 3, 4):
        S[f"bed_{k}{'+' if k == 4 else ''}"] = [p for p in P if nbk(p) == k]
    S["bed_0"] = [p for p in P if p["nb"] == 0]
    for b in BANDS:
        S[f"band_{b[0]}"] = [p for p in P if bandk(p) == b[0]]
    for k in (1, 2, 3, 4):
        for b in BANDS:
            s = [p for p in P if nbk(p) == k and bandk(p) == b[0]]
            S[f"cross_{k}{'+' if k == 4 else ''}B_{b[0]}"] = s
    for name, (nb, lo, hi) in APP.items():
        S[f"app_{name}"] = [p for p in P if p["nb"] == nb and lo <= p["uab"] <= hi]
    out["splits"] = {}
    for k, s in S.items():
        d = agg(s) if s else {"plans": 0}
        d["pairs_pct"] = pct_pairs(s) if s else {}
        d["low_n"] = len(s) < 200
        out["splits"][k] = d
    out["app_range_plan_counts"] = {k: len(S[f"app_{k}"]) for k in APP}
    out["app_range_share_of_corpus_pct"] = {k: round(100 * len(S[f"app_{k}"]) / len(P), 2) for k in APP}
    out["app_any_range_pct"] = round(100 * sum(any(p["nb"] == nb and lo <= p["uab"] <= hi for nb, lo, hi in APP.values()) for p in P) / len(P), 2)
    # check vs kitchen file
    ref = json.load(open(OUT / "corpus_kitchen_checks_2026-11-24.json"))
    chk = out["splits"]["all"]["pair_KIT_LIVwhole_sum"]
    refd = ref["ratio_whole_living_all"]
    out["check_vs_kitchen_checks"] = {"this": {k: chk.get(k) for k in ("n", "p50", "p99")},
                                      "ref": {k: refd[k] for k in ("n", "p50", "p99")},
                                      "per_room_KIT_rliv_all": {k: out["splits"]["all"]["KIT_rliv"].get(k) for k in ("n", "p50", "p99")},
                                      "match": chk["n"] == refd["n"] and round(chk["p50"], 3) == refd["p50"] and round(chk["p99"], 3) == refd["p99"]}
    nh = ref.get("ratio_living_without_hall_all")
    out["check_nohall"] = {"this": {k: out["splits"]["all"].get("pair_KIT_LIVnohall_sum", {}).get(k) for k in ("n", "p50", "p99")},
                           "ref": {k: ref["ratio_living_without_hall_all"][k] for k in ("n", "p50", "p99")}}
    # candidate limits: % of plans excluded
    cand = {}
    for key, ths in (("pair_BEDmax_MBED", (1.0, 1.25, 1.5, 2.0)), ("pair_BATHmax_MBED", (.4, .5, .6, .75, 1.0)),
                     ("pair_BATHmax_BEDmax", (.5, .75, 1.0)), ("pair_KIT_MBED", (.5, .75, 1.0, 1.5)),
                     ("pair_BALmax_MBED", (.5, .75, 1.0, 1.5)), ("pair_BALtot_MBED", (.75, 1.0, 1.5, 2.0)),
                     ("BATH_tot_share", (.1, .15, .2)), ("BAL_tot_share", (.1, .15, .2, .3)), ("BATH_tot_rliv", (.3, .4, .5)),
                     ("pair_BALtot_LIV", (.3, .5, .75, 1.0))):
        v = [x for p in P for x in p["M"].get(key, [])]
        cand[key] = {"plans_with_value": len(v), **{f">{t}": round(100 * sum(x > t for x in v) / len(v), 2) for t in ths}}
    out["candidate_limits_pct_of_applicable_plans_over"] = cand
    (OUT / "corpus_room_ratios_2026-11-25.json").write_text(json.dumps(out, indent=1))
    write_md(out)
    print(json.dumps({k: out[k] for k in ("plans", "scale_check_plan0", "degenerate", "label_counts_rooms", "missing_types", "check_vs_kitchen_checks", "check_nohall", "app_range_plan_counts", "app_any_range_pct")}, indent=1))


def row(d, k):
    x = d.get(k)
    return f"{x['p50']:.2f} / {x['p95']:.2f} / {x['p99']:.2f} (n {x['n']})" if x and x.get("n") else "-"


def tbl(sp, cols):
    L = ["| split | plans | " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * (len(cols) + 2)]
    for k, d in sp.items():
        if not d.get("plans"):
            continue
        L.append(f"| {k}{' (n<200)' if d['low_n'] else ''} | {d['plans']} | " + " | ".join(row(d, m) for _, m in cols) + " |")
    return L


def write_md(o):
    S = o["splits"]
    L = ["# Corpus room ratios, 2026-11-25", "",
         f"Plans {o['plans']}. Drawn area = polygon x 324 m2. Cells are p50 / p95 / p99 (n). Generated by tools/corpus_room_ratios.py.", "",
         "LIV whole = all polygons labelled living (hall arms included, as check_kitchen_ratio counts them). LIV nohall = node-graph living nodes except circ/stor.", "",
         "## Checks", "```", json.dumps({k: o[k] for k in ("scale_check_plan0", "check_vs_kitchen_checks", "degenerate", "missing_types", "unit_area_no_balconies", "bedroom_count_dist", "bathroom_count_dist", "balcony_count_dist")}, indent=1), "```", ""]
    for title, cols in (("Absolute area (m2)", [(t, f"{t}_abs") for t in ("MBED", "BED", "BATH", "KIT", "BAL", "LIV", "STUDY", "STORAGE", "DINING")] + [("BAL tot", "BAL_tot_abs"), ("BATH tot", "BATH_tot_abs")]),
                        ("Share of unit area (no balconies)", [(t, f"{t}_share") for t in ("MBED", "BED", "BATH", "KIT", "BAL", "LIV", "STUDY", "STORAGE")] + [("BAL tot", "BAL_tot_share"), ("BATH tot", "BATH_tot_share")]),
                        ("Ratio to LIV whole", [(t, f"{t}_rliv") for t in ("MBED", "BED", "BATH", "KIT", "BAL", "STUDY", "STORAGE")] + [("BAL tot", "BAL_tot_rliv"), ("BATH tot", "BATH_tot_rliv")]),
                        ("Pairs", [(n, "pair_" + n) for n in ("BEDmax_MBED", "BEDmin_MBED", "BATHmax_MBED", "BATHmax_BEDmax", "KIT_MBED", "BALmax_MBED", "BALtot_MBED")])):
        for grp, keys in (("Corpus and bedroom count", [k for k in S if k == "all" or k.startswith("bed_")]),
                          ("Unit-area band", [k for k in S if k.startswith("band_")]),
                          ("App ranges", [k for k in S if k.startswith("app_")]),
                          ("Cross bedrooms x band", [k for k in S if k.startswith("cross_")])):
            L += [f"## {title}: {grp}", ""] + tbl({k: S[k] for k in keys}, cols) + [""]
    L += ["## Threshold exceedance (% of values over), all plans", "```"]
    for k in THR:
        d = S["all"].get(k)
        if d: L.append(f"{k}: " + ", ".join(f"{a}={b}" for a, b in d.items() if a.startswith("over_")))
    L += ["```", "## Pair percentages by split", "```"]
    for k, d in S.items():
        if d.get("plans"): L.append(f"{k}{' (n<200)' if d['low_n'] else ''}: " + json.dumps(d["pairs_pct"]))
    L += ["```", "## Candidate limits (% of applicable plans over)", "```", json.dumps(o["candidate_limits_pct_of_applicable_plans_over"], indent=1), "```"]
    (OUT / "corpus_room_ratios_2026-11-25.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
