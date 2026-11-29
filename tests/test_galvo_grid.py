from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication, QSpinBox
from useq import MDASequence

from napari_raman_widget.galvo_grid_editor import GalvoGridEditor
from napari_raman_widget.experiment import prepare_acquisition, ExperimentExtensions
from napari_raman_widget.mda_timing import estimate_mda_time
from napari_raman_widget.raman_grid_image import RamanGridImage
from raman_mda_engine.grid_plan import GRID_KEY, iter_grid_events


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def editor(app):
    repeats = QSpinBox()
    repeats.setRange(1, 100)
    owner = SimpleNamespace(_saved_galvo_center=[.2, -.3], mda_repeats_input=repeats)
    widget = GalvoGridEditor(SimpleNamespace(owner=owner, panel=SimpleNamespace(valueChanged=Mock())))
    yield widget
    widget.close()


def test_controls_round_trip_offsets_and_saved_center(editor):
    editor.ranges[0].setValue(.3)
    editor.ranges[1].setValue(.2)
    editor.counts[0].setValue(3)
    editor.counts[1].setValue(2)
    settings = editor.settings()
    plan = editor.plan()
    np.testing.assert_allclose(plan["regions"][0]["x"], [-.1, .5, 3])
    editor.ranges[0].setValue(.9)
    editor.restore(settings)
    assert editor.settings() == settings
    editor.modes.owner._saved_galvo_center = [.4, -.2]
    editor.changed()
    np.testing.assert_allclose(editor.plan()["regions"][0]["x"], [.1, .7, 3])
    assert "0.4000" in editor.center.text()


def test_prepare_without_camera_targets_and_timing(editor):
    editor.counts[0].setValue(3)
    editor.counts[1].setValue(2)
    sequence = MDASequence(metadata={GRID_KEY: editor.plan()}, channels=[dict(config="RM", exposure=100)])
    ext = ExperimentExtensions()
    ext.raman.batch = True
    ext.raman.repeats = 2
    ext.autofocus.mode = "laser"
    ext.tracking.enabled = True
    prepared = prepare_acquisition(sequence, ext, [])
    assert not prepared.extensions.raman.batch
    assert prepared.extensions.autofocus.mode == "off"
    assert not prepared.extensions.tracking.enabled
    assert ext.autofocus.mode == "laser" and ext.tracking.enabled
    assert all(event.z_pos is None for event in iter_grid_events(prepared.sequence))
    assert not prepared.sources
    estimate = estimate_mda_time(prepared.sequence, prepared.sources, 100, [0], [], point_repeats=2)
    assert estimate.raman_points == 12
    assert estimate.raman_events == 6
    editor.modes.owner._saved_galvo_center = None
    bad = sequence.replace(metadata={GRID_KEY: editor.plan()})
    with pytest.raises(ValueError, match="Save the galvo center"):
        prepare_acquisition(bad, ext, [])


def test_voltage_map_keeps_native_shape_and_snake_pixel_order(editor, app):
    editor.counts[0].setValue(3)
    editor.counts[1].setValue(2)
    sequence = MDASequence(metadata={GRID_KEY: editor.plan()}, channels=["RM"])
    image = RamanGridImage(sequence, 1003, SimpleNamespace(get_wavenumbers=lambda n: np.array([1003.])),
                           frame_shape=(100, 200))
    for i, event in enumerate(iter_grid_events(sequence)):
        image.add(event, np.array([[i], [i + 2]]))
    data = image._render_map((0, 0, 0, 0), (3, 2))
    np.testing.assert_allclose(data, [[1, 6], [2, 5], [3, 4]])
    class Viewer:
        def add_image(self, data, **kw):
            return SimpleNamespace(data=data, **kw)
        def reset_view(self):
            pass
    image.show(Viewer(), Mock(), save=False)
    layer = next(iter(image.layers.values()))
    assert layer.data.shape == (100, 200)
    assert "stage_grid_um" not in layer.metadata
    assert layer.metadata["display_coordinates"] == "preview canvas (not camera registration)"


def test_live_map_matches_camera_extent_and_exports_native_voltages(editor, app, tmp_path):
    import napari
    import tifffile
    editor.counts[0].setValue(3)
    editor.counts[1].setValue(2)
    sequence = MDASequence(metadata={GRID_KEY: editor.plan()}, channels=["RM"])
    viewer = napari.Viewer(show=False)
    try:
        camera = viewer.add_image(np.zeros((120, 160)), scale=(.25, .25))
        image = RamanGridImage(sequence, 1003, SimpleNamespace(get_wavenumbers=lambda n: np.array([1003.])),
                               frame_shape=(120, 160), pixel_size=.25, output_dir=tmp_path)
        image.start(viewer, Mock(), sequence)
        layer = next(iter(image.layers.values()))
        np.testing.assert_allclose(layer.extent.world, camera.extent.world)
        events = list(iter_grid_events(sequence))
        for i, event in enumerate(events):
            image.add(event, np.array([[100 + i]]))
        app.processEvents()
        assert image.error is None
        assert layer.visible
        assert layer.data.shape == camera.data.shape
        assert layer.data[0, 0] == 100
        assert layer.data[-1, -1] == 103
        assert layer.metadata["display_transpose_xy"] is True
        assert layer.contrast_limits[1] >= 105
        image.show(viewer, Mock(), reference_layer=camera)
        saved = tifffile.imread(next(tmp_path.glob('*.tif')))
        np.testing.assert_array_equal(saved, [[100, 101, 102], [105, 104, 103]])
        export = image._galvo_export_layer(layer, (0, 0, 0, 0))
        assert export.metadata["display_coordinates"] == "galvo voltage Y/X (V)"
        assert export.metadata["display_flip_xy"] is False
        np.testing.assert_allclose(export.scale, [.2, .1])
        np.testing.assert_allclose(export.translate, [-.4, .1])
    finally:
        viewer.close()


@pytest.fixture
def mda_panel(app, monkeypatch, request):
    from qtpy import QtGui, QtWidgets
    for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
        if not hasattr(QtGui, name):
            monkeypatch.setattr(QtGui, name, getattr(QtWidgets, name), raising=False)
    from superqt.iconify import QIconifyIcon
    monkeypatch.setattr(QIconifyIcon, "addKey", lambda *a, **k: None)
    from pymmcore_plus import CMMCorePlus
    from napari_micromanager._gui_objects._mda_widget import MultiDWidget
    from napari_raman_widget.unified_mda import build_extension_controls, install_unified_mda
    core = CMMCorePlus()
    core.loadSystemConfiguration(str(Path(__file__).parents[2] / "raman-mda-engine/tests/test-config.cfg"))
    owner = QtWidgets.QWidget()
    owner.core = core
    for name in ("browse_cellpose_model", "browse_tracking_cfg", "open_acquisition_viewer",
                 "_toggle_autofocus_fields", "_toggle_seg_track_fields", "_on_raman_mda_finished",
                 "_finish_live_mda_timing"):
        setattr(owner, name, lambda *a: None)
    core.mda.events.sequenceFinished.connect(owner._on_raman_mda_finished)
    owner.status = QtWidgets.QLabel()
    owner.apply_mda_positions_btn = QtWidgets.QPushButton()
    owner._raman_mda_pending = False
    owner._scheduled_raman_mda = None
    owner.tf_path = QtWidgets.QLineEdit("aiming.json")
    owner.vandermonde_path = "stage.json"
    owner.sel_repeats_input = QSpinBox()
    owner.sel_repeats_input.setValue(1)
    owner._saved_galvo_center = [.2, -.3]
    build_extension_controls(owner)
    window = QtWidgets.QWidget()
    old = MultiDWidget(parent=window, mmcore=core)
    if hasattr(request, "param"):
        old.setValue(MDASequence(channels=request.param))
    dock = QtWidgets.QDockWidget("MDA", window)
    dock.setWidget(old)
    window._dock_widgets = {"MDA": dock}
    owner.main_window = window
    panel = install_unified_mda(owner)
    try:
        yield panel, owner
    finally:
        owner._acquisition_controller.disconnect()
        panel._disconnect()
        panel.control_btns._disconnect()
        window.close()
        owner.close()


@pytest.mark.parametrize("mda_panel", [[
    dict(config="BF", exposure=100), dict(config="RM", exposure=100),
]], indirect=True)
def test_bf_startup_exposure_and_loaded_plan(mda_panel):
    panel, owner = mda_panel
    assert [(c.config, c.exposure) for c in panel.value().channels] == [
        ("BF", 33.33), ("RM", 100),
    ]
    panel.setValue(MDASequence(channels=[dict(config="BF", exposure=75)]))
    assert panel.value().channels[0].exposure == 75


@pytest.mark.parametrize("streaming", [False, True])
def test_grid_checkbox_during_preview(mda_panel, streaming, monkeypatch):
    from qtpy.QtWidgets import QTabBar
    from qtpy.QtTest import QTest

    panel, owner = mda_panel
    tabs = panel.tab_wdg
    checkbox = tabs.tabBar().tabButton(tabs.indexOf(panel.grid_plan), QTabBar.LeftSide)
    if streaming:
        owner.core.startContinuousSequenceAcquisition(0)
    try:
        with monkeypatch.context() as patch:
            read = Mock(side_effect=RuntimeError("camera temporarily unavailable"))
            patch.setattr(panel, "value", read)
            checkbox.click()
            assert tabs.currentWidget() is panel.grid_plan
            read.assert_not_called()
            QTest.qWait(250)
            assert "camera temporarily unavailable" in owner.mda_collection_summary.text()
        checkbox.click()
        checkbox.click()
        QTest.qWait(250)
        assert panel.value().grid_plan is not None
        assert "camera temporarily unavailable" not in owner.mda_collection_summary.text()
        assert owner.core.isSequenceRunning() == streaming
    finally:
        if streaming:
            owner.core.stopSequenceAcquisition()


@pytest.mark.filterwarnings("error:Position x=.*global absolute grid plan")
@pytest.mark.parametrize("saved_position", [False, True])
def test_absolute_imaging_grid_owns_xy(mda_panel, saved_position):
    from useq import Position

    panel, owner = mda_panel
    panel.grid_plan.setMode("bounds")
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    if saved_position:
        panel.stage_positions.setValue([Position(x=123, y=456, z=17)])
        panel.stage_positions.include_z.setChecked(True)
        panel.tab_wdg.setChecked(panel.stage_positions, True)
    sequence = panel.value()
    position, = sequence.stage_positions
    assert not sequence.grid_plan.is_relative
    assert (position.x, position.y) == (None, None)
    assert position.z == (17 if saved_position else owner.core.getZPosition())
    if saved_position:
        original, = panel.stage_positions.value()
        assert (original.x, original.y) == (123, 456)


@pytest.mark.filterwarnings("error:Position x=.*global absolute grid plan")
@pytest.mark.parametrize("saved_position", [False, True])
def test_absolute_raman_grid_preserves_xy(mda_panel, saved_position):
    from useq import Position

    panel, owner = mda_panel
    modes = panel.grid_modes
    modes.selector.setCurrentIndex(modes.selector.findData("raman"))
    if saved_position:
        panel.stage_positions.setValue([Position(x=123, y=456, z=17)])
        panel.stage_positions.include_z.setChecked(True)
        panel.tab_wdg.setChecked(panel.stage_positions, True)
    panel.grid_plan.setMode("bounds")
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    sequence = panel.value()
    assert sequence.grid_plan is None
    position, = sequence.stage_positions
    expected_xy = (123, 456) if saved_position else owner.core.getXYPosition()
    assert (position.x, position.y) == tuple(expected_xy)
    assert position.z == (17 if saved_position else owner.core.getZPosition())
    assert modes.editor.settings()["plan"]["left"] is not None


def test_mda_grid_mode_switch_and_round_trip(mda_panel):
    panel, owner = mda_panel
    modes = panel.grid_modes
    panel.setValue(MDASequence(grid_plan=dict(rows=2, columns=2),
                               stage_positions=[dict(x=0, y=0, z=1)]))
    modes.focus.restore({"mode": "fixed", "z_um": 42})
    imaging = panel.value()
    assert imaging.stage_positions[0].z == 42
    panel.setValue(MDASequence.model_validate_json(imaging.model_dump_json()))
    assert modes.focus.settings() == {"mode": "fixed", "z_um": 42}
    assert {event.z_pos for event in panel.value()} == {42}
    modes.selector.setCurrentIndex(modes.selector.findData("galvo"))
    modes.galvo.counts[0].setValue(3)
    saved = panel.value()
    assert saved.metadata[GRID_KEY]["backend"] == "galvo"
    assert saved.stage_positions == ()
    panel.setValue(MDASequence.model_validate_json(saved.model_dump_json()))
    assert modes.mode == "galvo"
    assert panel.tab_wdg.currentWidget() is panel.grid_plan
    assert not panel.tab_wdg.isChecked(panel.stage_positions)
    assert not panel.stage_positions.isEnabled()
    assert modes.galvo.counts[0].value() == 3
    modes.selector.setCurrentIndex(modes.selector.findData("raman"))
    assert modes.mode == "raman"
    assert panel.stage_positions.isEnabled()
    modes.selector.setCurrentIndex(modes.selector.findData("galvo"))
    assert modes.galvo.counts[0].value() == 3
    assert panel.value().metadata[GRID_KEY]["backend"] == "galvo"
    owner._saved_galvo_center = None
    panel.update_summary()
    assert "Save the galvo center" in owner.mda_collection_summary.text()


def test_bounds_focus_round_trip_and_mode_drafts(mda_panel):
    from useq import MDASequence
    from raman_mda_engine.grid_plan import iter_grid_events

    panel, owner = mda_panel
    modes = panel.grid_modes
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    panel.grid_plan.setMode("bounds")
    core = owner.core
    bounds = panel.grid_plan._core_xy_bounds
    for name, x, y, z in (("top_left", 10, 60, 20), ("bottom_right", 60, 10, 40)):
        core.setXYPosition(x, y)
        core.setZPosition(z)
        core.waitForSystem()
        getattr(bounds, "btn_" + name).click()
    saved = MDASequence.model_validate_json(panel.value().model_dump_json())
    points = modes.bounds_focus.points.copy()
    assert set(points) == {"top_left", "bottom_right"}
    modes.selector.setCurrentIndex(modes.selector.findData("raman"))
    assert not modes.bounds_focus.points
    modes.selector.setCurrentIndex(modes.selector.findData("imaging"))
    assert modes.bounds_focus.points == points
    panel.setValue(saved)
    assert modes.bounds_focus.points == points
    events = list(iter_grid_events(panel.value()))
    assert events
    x0, y0, z0 = points["top_left"]
    x1, y1, z1 = points["bottom_right"]
    dx, dy = x1 - x0, y1 - y0
    for event in events:
        fraction = ((event.x_pos - x0) * dx + (event.y_pos - y0) * dy) / (dx * dx + dy * dy)
        assert event.z_pos == pytest.approx(z0 + fraction * (z1 - z0))


@pytest.mark.parametrize("mode", ["imaging", "raman", "galvo"])
def test_grid_toggle_retains_shared_attachments(mda_panel, mode):
    from napari_raman_widget.experiment import METADATA_KEY
    panel, owner = mda_panel
    modes = panel.grid_modes
    panel.setValue(MDASequence(grid_plan=dict(rows=2, columns=3)))
    modes.attached.add()
    modes.selector.setCurrentIndex(modes.selector.findData("galvo"))
    modes.attached.add()
    modes.selector.setCurrentIndex(modes.selector.findData(mode))
    assert len(modes.attached.rows) == 2
    panel.tab_wdg.setChecked(panel.grid_plan, False)
    disabled = panel.value()
    assert disabled.grid_plan is None
    assert GRID_KEY not in disabled.metadata
    assert not any(p.sequence and p.sequence.grid_plan for p in disabled.stage_positions)
    assert disabled.metadata[METADATA_KEY]["grid_enabled"] is False
    panel.setValue(MDASequence.model_validate_json(disabled.model_dump_json()))
    assert not panel.tab_wdg.isChecked(panel.grid_plan)
    assert len(modes.attached.rows) == 2
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    if mode == "galvo":
        assert GRID_KEY in panel.value().metadata
    elif mode == "imaging":
        assert sum(len(list(p.sequence.grid_plan)) for p in panel.value().stage_positions) == 6


def test_remove_attached_grid_from_another_mode(mda_panel):
    panel, owner = mda_panel
    modes = panel.grid_modes
    panel.setValue(MDASequence(grid_plan=dict(rows=2, columns=3)))
    modes.attached.add()
    modes.selector.setCurrentIndex(modes.selector.findData("galvo"))
    modes.attached.add()
    modes.attached.add()
    assert len(panel.value().metadata[GRID_KEY]["regions"]) == 2
    modes.selector.setCurrentIndex(modes.selector.findData("raman"))
    modes.attached.list.setCurrentRow(1)
    modes.attached.remove()
    assert len(modes.attached.rows) == 2
    modes.selector.setCurrentIndex(modes.selector.findData("galvo"))
    assert len(panel.value().metadata[GRID_KEY]["regions"]) == 1
    modes.attached.clear()
    assert GRID_KEY not in panel.value().metadata
    modes.selector.setCurrentIndex(modes.selector.findData("imaging"))
    assert panel.value().grid_plan is None
    assert not modes.attached.rows


def test_raman_attachment_survives_modes_disable_and_removal(mda_panel):
    from qtpy.QtWidgets import QCheckBox
    panel, owner = mda_panel
    owner._grid_regions = []
    owner.grid_dense_check = QCheckBox()
    owner._refresh_grid_region_list = lambda: None
    plan = dict(version=1, regions=[dict(x=[0, 10, 3], y=[0, 10, 2],
                z=5, tilt=None, order="row_wise")])
    panel.setValue(MDASequence(metadata={GRID_KEY: plan}))
    modes = panel.grid_modes
    assert panel.value().metadata[GRID_KEY] == plan
    for mode in ("imaging", "galvo", "raman"):
        modes.selector.setCurrentIndex(modes.selector.findData(mode))
        assert ("raman", 0) in modes.attached.rows
        if mode == "raman":
            assert panel.value().metadata[GRID_KEY] == plan
    panel.tab_wdg.setChecked(panel.grid_plan, False)
    saved = panel.value()
    assert GRID_KEY not in saved.metadata
    panel.setValue(MDASequence.model_validate_json(saved.model_dump_json()))
    assert len(owner._grid_regions) == 1
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    assert panel.value().metadata[GRID_KEY] == plan
    modes.selector.setCurrentIndex(modes.selector.findData("imaging"))
    modes.attached.list.setCurrentRow(modes.attached.rows.index(("raman", 0)))
    modes.attached.remove()
    modes.selector.setCurrentIndex(modes.selector.findData("raman"))
    assert GRID_KEY not in panel.value().metadata
    assert not owner._grid_regions


def test_attached_imaging_grids_keep_individual_focus(mda_panel):
    panel, owner = mda_panel
    modes = panel.grid_modes
    panel.setValue(MDASequence(grid_plan=dict(top=10, bottom=0, left=0, right=10,
                                            fov_width=5, fov_height=5)))
    for z in (10, 30):
        modes.bounds_focus.restore(dict(enabled=True, points={
            "top_left": [0, 10, z], "bottom_right": [10, 0, z + 10]}))
        modes.attached.add()
    sequence = panel.value()
    events = list(iter_grid_events(sequence))
    assert {e.index["p"] for e in events} == {0, 1}
    for event in events:
        z = (10, 30)[event.index["p"]]
        assert event.z_pos == pytest.approx(z + (event.x_pos + 10 - event.y_pos) / 2)


def test_separate_grid_options_initialize_and_switch(mda_panel):
    panel, owner = mda_panel
    modes = panel.grid_modes
    assert [modes.selector.itemData(i) for i in range(modes.selector.count())] == [
        "imaging", "raman", "galvo"]
    assert modes.selector.isVisibleTo(panel.grid_plan)
    overlap_section = panel.grid_plan.overlap.parentWidget()
    overlap_label = panel.grid_plan._bottom_stuff._form_layout.labelForField(overlap_section)
    for mode in ("raman", "galvo", "imaging", "raman", "imaging"):
        modes.selector.setCurrentIndex(modes.selector.findData(mode))
        assert modes.mode == mode
        assert modes.raman.isHidden() == (mode != "raman")
        assert modes.galvo.isHidden() == (mode != "galvo")
        assert modes.imaging.isHidden() == (mode == "galvo")
        assert overlap_section.isHidden() == (mode == "raman")
        assert overlap_label.isHidden() == (mode == "raman")
