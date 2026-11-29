from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qtpy.QtWidgets import QApplication, QLabel
from useq import MDASequence

from napari_raman_widget.grid_focus import GridFocus


@pytest.fixture
def focus():
    app = QApplication.instance() or QApplication([])
    core = Mock()
    core.getFocusDevice.return_value = "Z"
    core.getZPosition.return_value = 123.456
    widget = GridFocus(SimpleNamespace(_ready=True, valueChanged=Mock()),
                       SimpleNamespace(core=core, status=QLabel()))
    yield widget
    widget.close()


def sequence(**kwargs):
    return MDASequence(grid_plan=dict(rows=2, columns=2),
                       stage_positions=[dict(x=1, y=2, z=10)], **kwargs)


def test_capture_overrides_old_z_and_centers_relative_stack(focus):
    original = sequence(z_plan=dict(relative=[-2, 0, 2]))
    assert focus.apply(original).stage_positions[0].z == 123.456
    focus.capture_current()
    updated = focus.apply(original)
    assert {round(e.z_pos, 3) for e in updated} == {121.456, 123.456, 125.456}
    assert original.stage_positions[0].z == 10
    assert updated.stage_positions[0].x == 1
    focus.owner.core.setPosition.assert_not_called()
    settings = focus.settings()
    focus.restore()
    focus.restore(settings)
    assert focus.apply(original).stage_positions[0].z == 123.456


def test_current_focus_is_read_again_and_frozen_into_sequence(focus):
    focus.restore({"mode": "current"})
    first = focus.apply(sequence())
    focus.owner.core.getZPosition.return_value = 200
    second = focus.apply(sequence())
    assert first.stage_positions[0].z == 123.456
    assert second.stage_positions[0].z == 200
    assert focus.z.value() == 200
    focus.stage_changed("Z", 205)
    assert focus.z.value() == 205
    focus.stage_changed("Other stage", 999)
    assert focus.z.value() == 205


@pytest.mark.parametrize("settings", [None, {"mode": "positions", "z_um": 10}])
def test_default_and_legacy_settings_use_current_stage_z(focus, settings):
    focus.restore(settings)
    assert focus.mode.count() == 2
    assert focus.settings()["mode"] == "current"
    assert focus.apply(sequence()).stage_positions[0].z == 123.456


def test_absolute_planes_and_non_grid_unchanged(focus):
    focus.restore({"mode": "fixed", "z_um": 100})
    absolute = sequence(z_plan=dict(absolute=[5, 8]))
    assert {e.z_pos for e in focus.apply(absolute)} == {5, 8}
    plain = MDASequence(stage_positions=[dict(z=9)])
    assert focus.apply(plain) is plain
    empty = MDASequence(grid_plan=dict(rows=1, columns=1))
    assert focus.apply(empty).stage_positions[0].z == 100


def test_capture_failure_preserves_setting(focus):
    focus.restore({"mode": "fixed", "z_um": 10})
    focus.owner.core.getFocusDevice.return_value = ""
    focus.capture_current()
    assert focus.settings() == {"mode": "fixed", "z_um": 10}
    assert "No focus stage" in focus.owner.status.text()


def test_bounds_option_tracks_geometry_and_restores_selection(focus):
    geometry = SimpleNamespace(value="bounds")
    focus.panel.grid_plan = SimpleNamespace(mode=lambda: geometry)
    focus.sync_geometry()
    assert focus.mode.itemText(0) == "Interpolate from bounds"
    assert focus.mode.currentData() == "bounds"
    focus.restore({"mode": "bounds"})
    assert focus.mode.currentData() == "bounds"
    geometry.value = "number"
    focus.sync_geometry()
    assert focus.mode.findData("bounds") == -1
    assert focus.mode.currentData() == "current"
    geometry.value = "bounds"
    focus.sync_geometry()
    assert focus.mode.currentData() == "bounds"
    focus.restore({"mode": "fixed", "z_um": 77})
    focus.sync_geometry()
    assert focus.selected_z() == 77
