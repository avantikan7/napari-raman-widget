from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication
from useq import MDAEvent, MDASequence

from napari_raman_widget.raman_grid_image import RamanGridImage
from raman_mda_engine.grid_plan import GRID_KEY


@pytest.mark.parametrize("rgb", [False, True])
@pytest.mark.parametrize("backend", ["stage", "galvo"])
@pytest.mark.parametrize("counts", [(3, 2), (2, 3), (1, 4), (4, 1), (1, 1)])
def test_live_map_matches_preview_through_completion(rgb, backend, counts):
    app = QApplication.instance() or QApplication([])
    viewer = ViewerModel()
    preview = viewer.add_image(np.zeros((40, 60, 3) if rgb else (40, 60)),
                               name="preview", rgb=rgb, scale=(.25, .5),
                               translate=(10, 20))
    nx, ny = counts
    sequence = MDASequence(channels=["RM"], metadata={GRID_KEY: dict(
        version=1, backend=backend,
        regions=[dict(x=[-.1, .1, nx], y=[-.2, .2, ny], order="row_wise")])})
    model = RamanGridImage(sequence, 1000, SimpleNamespace(get_wavenumbers=lambda n: [1000]),
                           frame_shape=(80, 120), pixel_size=1)
    model.start(viewer, Mock(), sequence)
    layer = model.layers[(0, 0, 0, 0)]

    def assert_matches():
        assert layer.data.shape == ((nx, ny) if backend == "galvo" else (ny, nx))
        assert layer.scale[0] == pytest.approx(layer.scale[1])
        footprint = np.array(layer.data.shape) * layer.scale
        reference_footprint = np.array((40, 60)) * preview.scale
        assert np.all(footprint <= reference_footprint + 1e-10)
        assert np.max(footprint / reference_footprint) == pytest.approx(1)
        np.testing.assert_allclose(
            layer.translate + (np.array(layer.data.shape) - 1) * layer.scale / 2,
            preview.translate + (np.array((40, 60)) - 1) * preview.scale / 2)

    assert_matches()
    preview.scale = (.1, .2)
    model.add(MDAEvent(index=dict(p=0)), [[5]])
    assert model.error is None
    assert_matches()
    # Completion's MDA reference must not resize the map again.
    mda = viewer.add_image(np.zeros((2, 80, 120)), scale=(1, 1, 1))
    model.show(viewer, Mock(), reference_layer=mda)
    assert_matches()


@pytest.mark.parametrize("counts", [(6, 4), (1, 4), (6, 1), (1, 1)])
def test_stage_map_fits_canvas_despite_distant_camera_and_hidden_layers(counts):
    app = QApplication.instance() or QApplication([])
    viewer = ViewerModel()
    viewer._canvas_size = (600, 800)
    viewer.add_image(np.zeros((80, 120)), name="preview", scale=(.25, .25))
    viewer.add_image(np.zeros((10, 10)), translate=(-100000, 200000), visible=False)
    nx, ny = counts
    regions = [dict(x=[10000, 10050 if nx > 1 else 10000, nx],
                    y=[-5000, -5030 if ny > 1 else -5000, ny], order="row_wise"),
               dict(x=[20000, 20050, 6], y=[-9000, -9030, 4], order="row_wise")]
    sequence = MDASequence(channels=["RM"], metadata={GRID_KEY: dict(version=1, regions=regions)})
    model = RamanGridImage(sequence, 1000, SimpleNamespace(get_wavenumbers=lambda n: [1000]),
                           frame_shape=(80, 120), pixel_size=.25)
    model.start(viewer, Mock(), sequence)
    layer = model.layers[(0, 0, 0, 0)]
    center = np.asarray(layer.translate) + (np.array(layer.data.shape) - 1) * layer.scale / 2
    np.testing.assert_allclose(viewer.camera.center[-2:], center)
    footprint = np.array(layer.data.shape) * np.abs(layer.scale)
    ratios = footprint * viewer.camera.zoom / viewer._canvas_size
    assert ratios.max() == pytest.approx(.95)
    assert np.all(ratios <= .95 + 1e-10)
    # User pan/zoom survives both samples and time/Z transitions.
    viewer.camera.zoom = 7
    viewer.camera.center = (0, 123, 456)
    for t, z in [(0, 0), (1, 1)]:
        model.add(MDAEvent(index=dict(p=0, t=t, z=z, c=0)), [[1]])
        assert model.error is None
        assert viewer.camera.zoom == 7
        assert viewer.camera.center == (0, 123, 456)
    # A second region uses the same camera footprint, regardless of stage XY.
    model.add(MDAEvent(index=dict(p=nx * ny, t=0, z=0, c=0)), [[2]])
    assert model.error is None
    np.testing.assert_allclose(viewer.camera.center[-2:], center)
    assert viewer.camera.zoom != 7
    assert layer.scale[0] == pytest.approx(layer.scale[1])
    assert layer.data.shape == (ny, nx)
    exported = model._stage_export_layer(layer, (0, 0, 0, 0))
    assert exported.data.shape == (ny, nx)
    np.testing.assert_allclose(exported.translate,
                               (max(regions[0]["y"][:2]), max(regions[0]["x"][:2])))
