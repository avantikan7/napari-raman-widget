"""Stage exports retain acquired coordinates independently of display sizing."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from napari.layers import Image
from qtpy.QtWidgets import QApplication
from useq import MDASequence

from napari_raman_widget.raman_grid_editor import RamanGridEditor, point_region
from napari_raman_widget.raman_grid_image import RamanGridImage
from raman_mda_engine import RamanEngine
from raman_mda_engine.grid_plan import GRID_KEY, iter_grid_events


ORDERS = ["row_wise", "column_wise", "row_wise_snake", "column_wise_snake", "spiral"]


def sequence_for(bounds, order):
    region = point_region("bounds", bounds, (10, 7), (9999, -9999), "center", order)
    return MDASequence(channels=["RM"], metadata={GRID_KEY: dict(version=1, regions=[region])})


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("bounds", [
    dict(left=101, right=126, bottom=-203, top=-185),
    dict(left=126, right=101, bottom=-185, top=-203),
    dict(left=101, right=101, bottom=-203, top=-185),
    dict(left=101, right=126, bottom=-203, top=-203),
    dict(left=101, right=101, bottom=-203, top=-203),
])
def test_acquired_coordinates_match_live_final_and_exported_map(bounds, order, tmp_path):
    app = QApplication.instance() or QApplication([])
    sequence = sequence_for(bounds, order)
    sequence = MDASequence.model_validate_json(sequence.model_dump_json())
    events = list(iter_grid_events(sequence))
    xs, ys = [e.x_pos for e in events], [e.y_pos for e in events]
    assert (min(xs), max(xs)) == tuple(sorted((bounds["left"], bounds["right"])))
    assert (min(ys), max(ys)) == tuple(sorted((bounds["bottom"], bounds["top"])))
    assert np.mean(xs) == pytest.approx((bounds["left"] + bounds["right"]) / 2)
    assert np.mean(ys) == pytest.approx((bounds["top"] + bounds["bottom"]) / 2)
    preview = Image(np.zeros((61, 113)), scale=(.25, .25))
    viewer = SimpleNamespace(add_image=lambda data, **kw: Image(data, **kw),
                             reset_view=Mock(), layers={"preview": preview})
    model = RamanGridImage(sequence, 1000, SimpleNamespace(get_wavenumbers=lambda n: [1000]),
                           frame_shape=(61, 113), pixel_size=.25)
    key = (0, 0, 0, 0)
    model.values[key] = {}
    model.show(viewer, Mock(), save=False)
    model.viewer, model.status = viewer, Mock()
    for i, event in enumerate(events):
        model.add(event, [[i + 1]])
        assert model.error is None
        layer = model.layers[key]
        assert layer.scale[0] == pytest.approx(layer.scale[1])
        exported = model._stage_export_layer(layer, key)
        row, col = np.argwhere(exported.data == i + 1)[0]
        np.testing.assert_allclose(np.array((row, col)) * exported.scale + exported.translate,
                                   (event.y_pos, event.x_pos))
    before = (layer.data.copy(), layer.scale.copy(), layer.translate.copy())
    # A final camera frame with unrelated geometry must not reposition the map.
    reference = Image(np.zeros((20, 40)), scale=(2, 3), translate=(8000, 9000))
    model.show(viewer, Mock(), reference_layer=reference)
    for actual, expected in zip((layer.data, layer.scale, layer.translate), before):
        np.testing.assert_array_equal(actual, expected)
    assert layer.metadata["display_coordinates"] == "preview canvas (not camera registration)"
    assert layer.metadata["resampling"] == "none"
    model.output_dir = tmp_path
    model.show(viewer, Mock())
    import json
    import tifffile
    with tifffile.TiffFile(tmp_path / "raman_shift_1000cm-1_grid1_t0_z0_c0.tif") as tif:
        data = tif.asarray()
        metadata = json.loads(tif.pages[0].description)
    for i, event in enumerate(events):
        pixel = np.argwhere(data == i + 1)[0]
        np.testing.assert_allclose(pixel * metadata["scale"] + metadata["translate"],
                                   (event.y_pos, event.x_pos))


@pytest.mark.parametrize("camera", [(120, 80), (80, 120), (100, 100)])
@pytest.mark.parametrize("saved_center", [None, [.17, -.23]])
def test_bounds_editor_sources_aim_at_center_for_every_stage_event(camera, saved_center):
    width, height = camera
    owner = Mock(_acquisition_controller=None, _grid_regions=[])
    owner.core.getImageWidth.return_value = width
    owner.core.getImageHeight.return_value = height
    editor = object.__new__(RamanGridEditor)
    editor.owner = owner
    editor.native = SimpleNamespace(mode=lambda: SimpleNamespace(value="bounds"))
    editor.modes = SimpleNamespace(mode="raman", bounds_focus=SimpleNamespace(surface=lambda: None),
                                   focus=SimpleNamespace(selected_z=lambda: 42))
    bounds = dict(left=101, right=126, bottom=-203, top=-185)
    editor.definition = lambda origin: point_region("bounds", bounds, (10, 7), origin, "center", "row_wise_snake")
    editor.add()
    owner.core.getXYPosition.assert_not_called()
    saved = owner._grid_regions[0]
    sequence = saved["sequence"].replace(channels=["RM"])
    if saved_center is not None:
        sequence = sequence.replace(metadata={**sequence.metadata, "galvo_center_volts": saved_center})
    sequence = MDASequence.model_validate_json(sequence.model_dump_json())
    engine = object.__new__(RamanEngine)
    engine._batch = engine._segment_and_track = engine._autofocus = False
    engine._image_x, engine._image_y = camera
    engine._max_volt, engine._default_rm_exp = 1.6, 10
    engine._point_repeats = 3
    engine.aiming_sources = saved["sources"]
    engine._transformer = Mock()
    engine._transformer.BF_to_volts.side_effect = lambda points, **kw: points
    engine._spectra_collector = Mock()
    engine._spectra_collector.collect_spectra_pts.return_value = np.ones((1, 1))
    engine.raman_events = Mock()
    engine.try_set_config = Mock()
    engine.try_set_XYPosition = Mock()
    engine.try_set_ZPosition = Mock()
    engine._prepare_shutter_for_event = Mock()
    engine._channel_z_offsets = {"RM": 1}
    for event in iter_grid_events(sequence):
        engine._setup_event_impl(event)
        engine.try_set_XYPosition.assert_called_with(event.x_pos, event.y_pos)
        engine.record_raman(event, pre_acq=False)
        if saved_center is None:
            np.testing.assert_allclose(engine._transformer.BF_to_volts.call_args.args[0], [[.5, .5]] * 3)
        else:
            engine._transformer.BF_to_volts.assert_not_called()
        expected = [.5, .5] if saved_center is None else saved_center
        np.testing.assert_allclose(engine._spectra_collector.collect_spectra_pts.call_args.args[0], [expected] * 3)
        for source in saved["sources"]:
            points = source.get_mda_points(event)
            np.testing.assert_allclose(points * [width, height] / [height, width], [[.5, .5]])
