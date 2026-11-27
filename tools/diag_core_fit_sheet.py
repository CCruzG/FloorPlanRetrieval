import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
D = json.load(open(sys.argv[1])); D = [d for d in D if d["mix"] == "1110"]
plates = list(dict.fromkeys(d["plate"] for d in D)); arrs = ["block20", "A_up", "B_up", "B_flat"]
fig, ax = plt.subplots(len(plates), 4, figsize=(20, 4.6 * len(plates)))
R = lambda r: [(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])]
for i, p in enumerate(plates):
    for j, a in enumerate(arrs):
        x = ax[i][j]; r = next(d["res"] for d in D if d["plate"] == p and d["arr"] == a)
        x.set_aspect("equal"); x.axis("off"); x.invert_yaxis(); m = r["metrics"]
        b = r["boundary"]; x.add_patch(MP(b, fc="none", ec="k", lw=1.6)); x.set_xlim(min(q[0] for q in b) - 1, max(q[0] for q in b) + 1); x.set_ylim(max(q[1] for q in b) + 1, min(q[1] for q in b) - 1)
        if r["status"] != "ok": x.set_title(f"{p}  {a}\nno valid candidate", fontsize=11); continue
        for u in r["units"]:
            x.add_patch(MP(u["polygon"], fc="#f4f1ea", ec="k", lw=.9)); c = u["polygon"]
            x.text((min(q[0] for q in c) + max(q[0] for q in c)) / 2, (min(q[1] for q in c) + max(q[1] for q in c)) / 2, f"{u['id']} {u['type']}\n{u['area']:.0f} m²", ha="center", va="center", fontsize=8)
            x.plot(*u["entrance_point"], "ro", ms=4)
        for c in r["corridors"]: x.add_patch(MP(c["polygon"], fc="#bcd4e6", ec="k", lw=.6))
        k = r["cores"][0]; pr = k.get("proto")
        if pr:
            for q in [pr["hall"]] + pr["extra"]: x.add_patch(MP(R(q), fc="#bcd4e6", ec="#47789c", lw=.6))
            for q in pr["infill"]: x.add_patch(MP(R(q), fc="#dfe8ee", ec="#47789c", lw=.6, hatch="//"))
            for q, n, f in ((pr["stair"], "STAIR", "#8fb58a"), (pr["lift"], "LIFT", "#c79bc0")):
                x.add_patch(MP(R(q), fc=f, ec="k", lw=.9)); x.text((q[0] + q[2]) / 2, (q[1] + q[3]) / 2, n, ha="center", va="center", fontsize=7)
        else:
            x.add_patch(MP(k["lobby_polygon"], fc="#bcd4e6", ec="k", lw=.6)); x.add_patch(MP(k["service_polygon"], fc="#777", ec="k"))
        com = m["commons_pct"]
        x.set_title(f"{p}  {a}\n{m['units']} units  mix error {m['mix_error_total']}  commons {com}%", fontsize=11)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=75)
