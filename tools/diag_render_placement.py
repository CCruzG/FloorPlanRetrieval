"""C3 demonstration: render_placement on 001b (no steps, after rule_pass) and test-plate-002 u1-u3."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import diag_placement_rule as D  # noqa: E402
from packages.floorplan_core import graph_tools as G  # noqa: E402
from packages.floorplan_core.placement_render import render_placement  # noqa: E402
from packages.floorplan_core.placement_rule import rule_pass  # noqa: E402

OUT = REPO / "data/outputs/diagnostics/render_placement_2026-11-19"


def save(name, inp, steps):
    r = G.run_steps(inp, steps)
    png = render_placement(r["plan"], r["spec"], r["observation"], case=name)
    (OUT / f"{name}.png").write_bytes(png)
    print(OUT / f"{name}.png", len(png))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D.S = D.load_server()
    inp = D.boundary_inputs(D.S, "test_boundary_001b")
    save("001b_rank1_nosteps", inp, [])
    save("001b_rank1_rule", inp, rule_pass(inp)["steps"])
    for i, u in enumerate(D.plate_inputs(D.S)[:3], 1):
        save(f"test-plate-002_u{i}", u, [])


if __name__ == "__main__":
    main()
