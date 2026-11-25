"""Corpus evidence for two sensors (2026-11-24): kitchen / living area ratio, and bedroom or
bathroom doors onto a kitchen. Reads curated RPlan plans (data/curation/excluded_c1.txt
dropped), drawn doors (curate_corpus.door_pairs) and, for the hall-free living area, the node
graph sidecar. Writes data/outputs/diagnostics/corpus_kitchen_checks_2026-11-24.json."""
import collections, gzip, json, sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from shapely.geometry import Polygon  # noqa: E402
from curate_corpus import door_pairs  # noqa: E402
from packages.floorplan_core.topo_signature import _label  # noqa: E402
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data"
SUBJ = {"bedroom", "master_bedroom", "bathroom", "study"}


def one(f):
    p = json.load(open(f))
    rooms = p.get("rooms") or []
    lab = {r["id"]: _label(r) for r in rooms}
    A = collections.Counter()
    for r in rooms:
        A[lab[r["id"]]] += Polygon(r["polygon"]).buffer(0).area * 324
    doors = door_pairs(p)
    to = collections.defaultdict(set)
    for a, b in doors:
        to[a].add(lab[b]); to[b].add(lab[a])
    kit = collections.Counter()
    for rid, x in lab.items():
        if x in SUBJ and "kitchen" in to[rid]:
            kit[x] += 1
            if to[rid] == {"kitchen"}:
                kit[x + "_only"] += 1
    nb = sum(x in ("bedroom", "master_bedroom") for x in lab.values())
    return f.stem, nb, A["kitchen"], A["living"], dict(kit), {x: sum(v == x for v in lab.values()) for x in SUBJ}


def main():
    ex = set((REPO / "data/curation/excluded_c1.txt").read_text().split())
    files = [f for f in sorted((DATA / "RPlan-dataset-json").glob("*.json")) if f.stem not in ex]
    with Pool() as pool:
        R = pool.map(one, files, chunksize=200)
    liv = {}
    with gzip.open(DATA / "RPlan-node-graph/node_graph_v1.2.jsonl.gz", "rt") as h:
        next(h)
        for line in h:
            j = json.loads(line)
            liv[str(j["id"])] = sum(n["area_m2"] for n in j["nodes"] if n["room_label"] == "LivingRoom" and n["kind"] not in ("circ", "stor"))
    out = {"plans": len(R)}

    def dist(v):
        v = sorted(v); n = len(v)
        return {"n": n, **{f"p{q}": round(v[min(n - 1, int(n * q / 100))], 3) for q in (50, 90, 95, 99)},
                **{f"over_{t}_pct": round(100 * sum(x > t for x in v) / n, 3) for t in (.4, .5, .6, .75, 1.0)}}
    for name, get in (("whole_living", lambda r: r[3]), ("living_without_hall", lambda r: liv.get(r[0], 0))):
        for nb in ("all", 1, 2, 3, 4):
            v = [r[2] / get(r) for r in R if r[2] > 0 and get(r) > 0 and (nb == "all" or r[1] == nb)]
            if v:
                out[f"ratio_{name}_{nb}"] = dist(v)
        small = [r[2] / get(r) for r in R if r[2] > 0 and 0 < get(r) < 20]
        if small:
            out[f"ratio_{name}_living_under_20m2"] = dist(small)
    out["living_or_kitchen_missing"] = sum(not (r[2] and r[3]) for r in R)
    tot, k = collections.Counter(), collections.Counter()
    for r in R:
        tot.update(r[5]); k.update(r[4])
    out["doors_onto_kitchen"] = {x: {"rooms": tot[x], "with_kitchen_door": k[x], "only_kitchen": k[x + "_only"],
                                     "pct": round(100 * k[x] / max(tot[x], 1), 2)} for x in sorted(SUBJ)}
    Path(REPO / "data/outputs/diagnostics/corpus_kitchen_checks_2026-11-24.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=None).replace('"ratio', '\n"ratio').replace('"doors', '\n"doors'))


if __name__ == "__main__":
    main()
