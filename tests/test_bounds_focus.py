from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qtpy.QtWidgets import QApplication, QLabel
from useq import MDASequence

from napari_raman_widget.bounds_focus import BoundsFocus, linear_tilt
from napari_raman_widget.grid_focus import GridFocus
from napari_raman_widget.pause_shutter import PausableCameraEngine
from napari_raman_widget.raman_grid_editor import RamanGridEditor
from raman_mda_engine.grid_plan import iter_grid_events, surface_z


def test_diagonal_pair_interpolates_and_single_mark_is_flat():
    one = linear_tilt([[10, 20, 3]])
    assert surface_z(one, 100, 200) == 3
    pair = linear_tilt([[10, 20, 3], [30, 40, 11]])
    assert surface_z(pair, 20, 30) == pytest.approx(7)
    assert surface_z(pair, 30, 20) == pytest.approx(7)


def test_marks_drive_both_acquisition_paths(monkeypatch):
    from qtpy import QtGui, QtWidgets
    for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
        if not hasattr(QtGui, name):
            monkeypatch.setattr(QtGui, name, getattr(QtWidgets, name), raising=False)
    from pymmcore_widgets.mda._xy_bounds import CoreXYBoundsControl
    from qtpy.QtGui import QIcon
    monkeypatch.setattr("pymmcore_widgets.mda._xy_bounds.icon", lambda *a, **k: QIcon())
    app = QApplication.instance() or QApplication([])
    core = Mock()
    bounds = CoreXYBoundsControl(core)
    grid = SimpleNamespace(_core_xy_bounds=bounds, mode=lambda: SimpleNamespace(value="bounds"))
    panel = SimpleNamespace(grid_plan=grid, valueChanged=Mock(), _ready=True)
    owner = Mock(core=core, status=QLabel(), _acquisition_controller=None, _grid_regions=[])
    focus = BoundsFocus(panel, owner)
    selector = GridFocus(panel, owner)
    selector.restore({"mode": "bounds"})
    focus.is_selected = lambda: selector.mode.currentData() == "bounds"
    for key, x, y in [('top_left', 0, 20), ('bottom_right', 20, 0), ('top_right', 20, 20)]:
        core.getXYPosition.return_value = x, y
        core.getZPosition.return_value = 10 + x / 2 + y
        getattr(bounds, 'btn_' + key).click()
    settings = focus.settings()
    focus.restore(None)
    focus.restore(settings)
    assert focus.points['top_right'] == [20, 20, 40]
    selector.restore({"mode": "fixed", "z_um": 120})
    assert focus.surface() is None
    assert not focus.settings()["enabled"]
    selector.restore({"mode": "bounds"})
    assert focus.surface() is not None
    sequence = MDASequence(grid_plan={**bounds.value(), "fov_width": 10, "fov_height": 10},
                           stage_positions=[dict(z=120)], channels=[dict(config='BF', z_offset=2)],
                           z_plan=dict(relative=[-1, 1]),
                           metadata={"confocal_control": {"bounds_focus": settings}})
    engine = object.__new__(PausableCameraEngine)
    engine._mmc = core
    engine.use_hardware_sequencing = False
    events = list(engine.event_iterator(sequence))
    assert len({event.index["g"] for event in events}) > 1
    for event in events:
        expected = 10 + event.x_pos / 2 + event.y_pos + 2 + [-1, 1][event.index['z']]
        assert event.z_pos == pytest.approx(expected)
    absolute = sequence.replace(z_plan=dict(absolute=[7, 9]))
    assert [e.z_pos for e in iter_grid_events(absolute)] == [e.z_pos for e in absolute]

    owner.core.getImageWidth.return_value = owner.core.getImageHeight.return_value = 16
    editor = object.__new__(RamanGridEditor)
    editor.owner, editor.native = owner, grid
    editor.modes = SimpleNamespace(mode="raman", bounds_focus=focus, panel=panel)
    editor.definition = lambda origin: dict(x=[0, 20, 3], y=[20, 0, 3], order="row_wise_snake", z=None)
    editor.add()
    events = list(iter_grid_events(owner._grid_regions[0]["sequence"]))
    assert len(events) == 9
    for event in events:
        assert event.z_pos == pytest.approx(10 + event.x_pos / 2 + event.y_pos)

    bounds.go_middle.setChecked(True)
    bounds.btn_top_left.click()
    assert focus.settings() == settings
    bounds.left.setValue(-5)
    assert "top_left" not in focus.points
    bounds.close()
    selector.close()


def test_raman_grid_ignores_removed_fitted_surface_settings():
    owner = Mock(core=Mock(), _acquisition_controller=None, _grid_regions=[])
    owner.core.getImageWidth.return_value = owner.core.getImageHeight.return_value = 16
    owner.grid_z_input.text.return_value = "42"
    owner.grid_tilt_check.isChecked.return_value = True
    editor = object.__new__(RamanGridEditor)
    editor.owner = owner
    editor.native = SimpleNamespace(mode=lambda: SimpleNamespace(value="bounds"))
    editor.modes = SimpleNamespace(mode="raman", bounds_focus=SimpleNamespace(surface=lambda: None),
                                   focus=SimpleNamespace(selected_z=lambda: 42))
    editor.definition = lambda origin: dict(x=[0, 20, 3], y=[20, 0, 3], order="row_wise_snake", z=None)
    editor.add()
    events = list(iter_grid_events(owner._grid_regions[0]["sequence"]))
    assert len(events) == 9
    assert all(event.z_pos == 42 for event in events)
    owner.grid_tilt_check.isChecked.assert_not_called()
    owner._grid_tilt_reference_points.assert_not_called()


def test_tracking_applies_tile_focus_and_carries_focus_correction():
    from unittest.mock import MagicMock
    from useq import MDAEvent
    from raman_mda_engine import RamanEngine

    engine = MagicMock(spec=RamanEngine)
    engine._autofocus = False
    engine._segment_and_track = True
    engine._updated_positions = {(0, 0), (0, 1)}
    engine._last_best_z = {0: 52.0}
    engine._last_bounds_focus = {0: 50.0}
    engine._bounds_focus_correction = 2.0
    engine._autofocus_due.return_value = False
    engine._channel_offset_for_event.return_value = 0
    for pos, tile, nominal in ((0, 1, 55.0), (0, 0, 50.0), (1, 0, 20.0)):
        event = MDAEvent(index={"p": pos, "g": tile}, x_pos=tile, y_pos=pos, z_pos=nominal,
                         metadata={"bounds_focus_z_um": nominal})
        RamanEngine._setup_event_impl(engine, event)
        engine.try_set_ZPosition.assert_called_with(nominal + 2.0)
