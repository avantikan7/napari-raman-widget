"""Exercise real useq events and Zarr writes without microscope hardware."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from useq import MDASequence

from napari_raman_widget.lazy_visualization import LazyMDAViewer


@pytest.fixture
def handler(monkeypatch):
    # Loading the pure grid helpers directly avoids the engine package's
    # hardware-driver imports in this viewer-only test.
    path = Path(__file__).resolve().parents[2] / "raman-mda-engine/raman_mda_engine/grid_plan.py"
    spec = importlib.util.spec_from_file_location("raman_mda_engine.grid_plan", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    app = QApplication.instance() or QApplication([])
    viewer = SimpleNamespace(
        dims=SimpleNamespace(axis_labels=tuple("tpgczyx"), current_step=(0,) * 7),
        add_image=lambda array, **kwargs: SimpleNamespace(
            metadata=kwargs["metadata"], refresh=Mock()),
    )
    core = SimpleNamespace(mda=SimpleNamespace(events=Mock()), getPixelSizeUm=lambda: 0)
    result = LazyMDAViewer(core, viewer)
    yield result
    result._cleanup()


@pytest.mark.parametrize("nested", [False, True])
def test_all_grid_tiles_are_stored(handler, nested):
    grid = dict(rows=2, columns=2)
    sequence = MDASequence(
        channels=["BF"],
        grid_plan=None if nested else grid,
        stage_positions=[dict(x=0, y=0, sequence=dict(grid_plan=grid) if nested else None)],
    )
    handler._on_mda_started(sequence)
    events = list(sequence)
    assert len(events) == 4
    for value, event in enumerate(events, 1):
        handler._on_mda_frame(np.full((2, 2), value, dtype="uint16"), event)
    axes, array, _ = handler._run_layer
    assert array.shape[:5] == (1, 1, 4, 1, 1)
    for value, event in enumerate(events, 1):
        np.testing.assert_array_equal(array[handler._event_index(event, axes)],
                                      np.full((2, 2, 3), value, dtype="uint16"))


def test_different_position_grids_and_subsequence_axes(handler):
    sequence = MDASequence(stage_positions=[
        dict(x=0, y=0, sequence=dict(grid_plan=dict(rows=1, columns=2), channels=["BF"])),
        dict(x=10, y=10, sequence=dict(grid_plan=dict(rows=2, columns=3),
             channels=["BF", "FL"], z_plan=dict(range=2, step=1),
             time_plan=dict(loops=2, interval=0))),
    ])
    handler._on_mda_started(sequence)
    events = list(sequence)
    for value, event in enumerate(events, 1):
        handler._on_mda_frame(np.full((2, 2), value, dtype="uint16"), event)
    axes, array, _ = handler._run_layer
    assert array.shape[:5] == (2, 2, 6, 2, 3)
    for value, event in enumerate(events, 1):
        assert np.all(array[handler._event_index(event, axes)] == value)
