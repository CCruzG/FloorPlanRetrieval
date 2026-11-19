import importlib

import pytest

from packages.floorplan_core import room_norms

LIVE = ["topo_sensors", "generate", "spec", "rectangular_arrange", "topo_signature"]


def test_kitchen():
    assert room_norms.MINIMUM_SIZES["kitchen"] == {"area": 6000000, "min_edge": 2400}


def test_living():
    assert room_norms.MINIMUM_SIZES["living"] == {"area": 15000000, "min_edge": 3000}


def test_scale():
    assert room_norms.SCALE == 18000


@pytest.mark.parametrize("name", LIVE)
def test_no_schema_module_in_live_globals(name):
    mod = importlib.import_module(f"packages.floorplan_core.{name}")
    assert "schema" not in vars(mod)
