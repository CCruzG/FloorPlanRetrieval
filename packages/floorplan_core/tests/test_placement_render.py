"""Placement render (C3). Needs the retrieval index and the test boundary library."""
import io
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
DATA = Path.home() / "Documents/Work_FBI/Artefacts/project-44/data/RPlan-dataset-json"
NPZ = REPO / "data/index/rplan_index_v5.npz"
LIB = REPO.parent / "test-boundaries" / "boundary_library.json"

pytestmark = pytest.mark.skipif(not (NPZ.exists() and DATA.exists() and LIB.exists()),
                                reason="index or boundary library not available")


@pytest.fixture(scope="module")
def D():
    import diag_placement_rule as D
    D.S = D.load_server()
    return D


def _png(inp, **kw):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core.placement_render import render_placement
    r = G.run_steps(inp, [])
    return render_placement(r["plan"], r["spec"], r["observation"], **kw)


def _check(png):
    from PIL import Image
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert 900 <= Image.open(io.BytesIO(png)).size[0] <= 1100


def test_001b(D):
    _check(_png(D.boundary_inputs(D.S, "test_boundary_001b"), case="001b"))


def test_plate002_u2(D):
    try:
        units = D.plate_inputs(D.S)
    except Exception as exc:
        pytest.skip(f"plate units not available: {exc}")
    png = _png(units[1])
    _check(png)
    assert png == _png(units[1])  # deterministic bytes


def test_entrance_marker_and_version(D):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_render as R
    inp = D.boundary_inputs(D.S, "test_boundary_001b")
    r = G.run_steps(inp, [])
    assert R.RENDER_VERSION == "r2"
    assert r["spec"]["entrance"] and r["spec"]["entry_room"] in r["observation"]["rooms"]
    png = R.render_placement(r["plan"], r["spec"], r["observation"])
    _check(png)
    spec2 = dict(r["spec"], entrance=None, entry_room=None)
    png2 = R.render_placement(r["plan"], spec2, r["observation"])
    assert png != png2  # marker and (entry) label change the image
