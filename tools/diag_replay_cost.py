"""Replay cost (C2, 2026-11-19): wall time of run_steps at 0, 4 and 12 steps on 001b rank 1 and
test-plate-002 u2, plus one observe() and one rule_pass() call. Median of 3 runs.
Output: data/outputs/diagnostics/replay_cost_2026-11-19.md."""
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import diag_placement_rule as D  # noqa: E402

OUT = REPO / "data/outputs/diagnostics/replay_cost_2026-11-19.md"
REPS = 3


def med(fn):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def pad(G, inp, steps, n):
    """Extend steps to n with harmless set_t on one free wall: t alternates between its value
    and value + 0.01. Every step is checked as accepted by run_steps."""
    steps = list(steps)
    if len(steps) >= n:
        return steps[:n]
    st = G.run_steps(inp, steps)
    assert st["stopped_at"] is None
    moved = {s["params"]["wall"] for s in steps if s["tool"] == "set_t"}
    walls = [w for w in st["observation"]["walls"] if not w["degenerate"] and not w["fixed"]
             and w["id"] not in moved and w["t"] is not None and 0.2 < w["t"] < 0.8]
    for w in sorted(walls, key=lambda w: str(w["id"])):
        t0, extra, cand = w["t"], [], list(steps)
        while len(cand) < n:
            t = t0 + (0.01 if len([1 for s in cand if s["params"].get("wall") == w["id"]]) % 2 == 0 else 0.0)
            cand.append({"tool": "set_t", "params": {"wall": w["id"], "t": round(t, 6)}})
        r = G.run_steps(inp, cand)
        if r["stopped_at"] is None and not any(e.get("warnings") for e in r["log"][len(steps):]):
            return cand, w["id"]
    raise RuntimeError("no padding wall")


def main():
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_rule import rule_pass
    S = D.S = D.load_server()
    cases = {"001b rank 1": D.boundary_inputs(S, "test_boundary_001b"),
             "plate-002 u2": D.plate_inputs(S)[1]}
    rows, notes = [], []
    for name, inp in cases.items():
        rp = rule_pass(inp, margin_m=0.02, choose="first_by_id")
        base = rp["steps"]
        notes.append(f"{name}: rule_pass first_by_id margin 0.02 gave {len(base)} steps"
                     f" (handover {(rp['handover'] or {}).get('reason')}).")
        four = base[:4]
        wall = None
        if len(four) < 4:
            four, wall = pad(G, inp, four, 4)
            notes.append(f"{name}: 4-step case padded with set_t on {wall}.")
        twelve, wall12 = pad(G, inp, four, 12)
        notes.append(f"{name}: 12-step case = the 4 steps + set_t on {wall12} alternating "
                     f"t and t+0.01.")
        for k, steps in ((0, []), (4, four), (12, twelve)):
            res = G.run_steps(inp, steps)
            assert res["stopped_at"] is None, (name, k)
            rows.append((name, k, med(lambda: G.run_steps(inp, steps))))
        st = G.run_steps(inp, [])
        t_obs = med(lambda: G.observe(st["spec"], st["plan"], st["sensors"]))
        t_rule = med(lambda: rule_pass(inp))
        rows.append((name, "observe", t_obs))
        rows.append((name, "rule_pass (default)", t_rule))
    L = ["# Replay cost, 2026-11-19", "",
         f"Median wall seconds of {REPS} runs. Script: tools/diag_replay_cost.py.", "",
         "| Case | Call or steps | Median s |", "|---|---|---|"]
    for n, k, t in rows:
        L.append(f"| {n} | {k} | {t:.4f} |")
    L += ["", "Notes", ""] + [f"- {x}" for x in notes]
    r = {(n, k): t for n, k, t in rows}
    for n in cases:
        L.append(f"- {n}: cost per step is about {(r[(n, 12)] - r[(n, 0)]) / 12:.3f} s "
                 f"(12-step minus 0-step, over 12). run_steps realises once at the start and "
                 f"after each accepted step, so cost grows linearly with step count.")
    OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
