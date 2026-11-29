from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qtpy.QtWidgets import QApplication
from useq import GridWidthHeight, MDASequence

from napari_raman_widget.grid_calibration import extend_grid_calibration
from napari_raman_widget.mda_timing import estimate_mda_time


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_pixel_size_controls_grid_even_when_model_exists(app):
    from pymmcore_widgets.useq_widgets._grid import GridPlanWidget

    core = Mock()
    core.getImageWidth.return_value = 1000
    core.getImageHeight.return_value = 500
    core.getPixelSizeUm.return_value = .2
    owner = SimpleNamespace(core=core, vandermonde=([[0, 0], [0, 1], [1, 0]], 1),
                            _ensure_current_vandermonde=Mock(return_value="10x"))
    widget = GridPlanWidget()
    checkbox, status = extend_grid_calibration(widget, owner)
    widget.setValue(GridWidthHeight(width=1000, height=500))
    plan = widget.value()
    assert (plan.fov_width, plan.fov_height) == (200, 100)
    assert plan.num_positions() == 25
    owner._ensure_current_vandermonde.assert_not_called()
    core.getPixelSizeUm.return_value = .5
    plan = widget.value()
    assert (plan.fov_width, plan.fov_height) == (500, 250)
    assert plan.num_positions() == 4
    assert "0.5" in status.text()
    pixel_input = widget.grid_pixel_size_um
    pixel_input.setValue(.25)
    widget.setValue(GridWidthHeight(width=1000, height=500, overlap=(20, 20)))
    plan = widget.value()
    assert (plan.fov_width, plan.fov_height) == (250, 125)
    positions = list(plan)
    xs = sorted({p.x for p in positions})
    ys = sorted({p.y for p in positions})
    assert xs[1] - xs[0] == pytest.approx(200)
    assert ys[1] - ys[0] == pytest.approx(100)
    assert "manual" in status.text()
    checkbox.setChecked(True)
    assert not pixel_input.isEnabled()
    calibrated = widget.value()
    assert (calibrated.fov_width, calibrated.fov_height) == (1000, 500)
    assert calibrated.num_positions() == 4
    checkbox.setChecked(False)
    assert pixel_input.isEnabled()
    assert pixel_input.value() == .25
    assert widget.value().fov_width == 250
    widget.close()


@pytest.mark.parametrize("order", ["tpgcz", "ptgcz", "tpcgz"])
@pytest.mark.parametrize("interval", [0, 100])
def test_collapsed_grid_matches_full_event_timing(monkeypatch, order, interval):
    monkeypatch.setattr("napari_raman_widget.mda_timing.remembered_overhead_seconds", lambda _: None)
    sequence = MDASequence(
        axis_order=order, grid_plan=dict(rows=3, columns=4),
        stage_positions=[dict(x=0, y=0), dict(x=10, y=10)],
        channels=[dict(config="BF", exposure=20),
                  dict(config="FL", exposure=100, do_stack=False, acquire_every=2)],
        z_plan=dict(range=2, step=1), time_plan=dict(loops=3, interval=interval))
    fast = estimate_mda_time(sequence, [], 0, [], [0, 1])
    # A non-cell source deliberately selects the original full event path.
    full = estimate_mda_time(sequence, [SimpleNamespace(role="autofocus")], 0, [], [0, 1])
    assert fast.imaging_frames == full.imaging_frames
    assert fast.active_seconds == pytest.approx(full.active_seconds)
    assert fast.duration_seconds == pytest.approx(full.duration_seconds)


def test_overlap_microns_and_loaded_percent_plan(app):
    from pymmcore_widgets.useq_widgets._grid import GridPlanWidget

    core = Mock()
    core.getImageWidth.return_value = 1000
    core.getImageHeight.return_value = 500
    core.getPixelSizeUm.return_value = .2
    widget = GridPlanWidget()
    checkbox, _ = extend_grid_calibration(widget, SimpleNamespace(core=core))
    widget.setValue(GridWidthHeight(width=1000, height=500))
    widget.grid_overlap_units.setCurrentIndex(1)
    widget.overlap.setValue(20)
    plan = widget.value()
    assert plan.overlap == (10, 20)
    positions = list(plan)
    xs = sorted({p.x for p in positions})
    ys = sorted({p.y for p in positions})
    assert xs[1] - xs[0] == pytest.approx(180)
    assert ys[1] - ys[0] == pytest.approx(80)
    widget.grid_pixel_size_um.setValue(.4)
    assert widget.value().overlap == (5, 10)
    widget.setValue(plan)
    assert widget.grid_overlap_units.currentText() == "%"
    assert widget.value().overlap == (10, 20)
    widget.overlap.setValue(15)
    assert widget.value().overlap == (15, 15)
    assert checkbox.parentWidget() is widget.overlap.parentWidget()
    widget.setMode("bounds")
    assert not widget.relative_to.isVisible()
    widget.close()


def test_million_tiles_does_not_iterate_grid(monkeypatch):
    from useq import GridRowsColumns
    monkeypatch.setattr(GridRowsColumns, "iter_grid_positions",
                        lambda *a, **k: pytest.fail("Expanded the grid for a summary"))
    sequence = MDASequence(grid_plan=dict(rows=1000, columns=1000),
                           channels=[dict(config="BF", exposure=10)])
    result = estimate_mda_time(sequence, [], 0, [], [0], max_events=10)
    assert result.imaging_frames == 1_000_000


def test_complex_live_preview_has_a_budget():
    sequence = MDASequence(axis_order="gct", grid_plan=dict(rows=10, columns=10),
                           channels=["BF"], time_plan=dict(loops=10, interval=1))
    with pytest.raises(ValueError, match="Live timing preview omitted"):
        estimate_mda_time(sequence, [], 0, [], [0], max_events=10)


def test_absolute_bounds_preview_matches_acquisition(app):
    from pymmcore_widgets.useq_widgets._grid import GridPlanWidget
    from useq import GridFromEdges
    from raman_mda_engine.grid_plan import iter_grid_events

    core = Mock()
    core.getImageWidth.return_value = 100
    core.getImageHeight.return_value = 100
    core.getPixelSizeUm.return_value = 1
    widget = GridPlanWidget()
    extend_grid_calibration(widget, SimpleNamespace(core=core))
    widget.setValue(GridFromEdges(left=0, right=250, bottom=0, top=180))
    plan = widget.value()
    preview = [(p.x, p.y) for p in plan]
    assert sorted(set(x for x, _ in preview)) == [-25, 75, 175, 275]
    assert sorted(set(y for _, y in preview)) == [-10, 90, 190]
    sequence = MDASequence.model_validate_json(
        MDASequence(grid_plan=plan, channels=["BF"]).model_dump_json())
    assert [(e.x_pos, e.y_pos) for e in iter_grid_events(sequence)] == preview
    widget.setValue(sequence.grid_plan)
    assert [(p.x, p.y) for p in widget.value()] == preview
    widget.close()


@pytest.mark.parametrize("engine_name", ["camera", "raman", "pausable_raman"])
@pytest.mark.parametrize("nested", [False, True])
def test_engine_setup_preserves_calibrated_fov_and_full_corner_coverage(monkeypatch, engine_name, nested):
    from pymmcore_plus.mda import MDAEngine
    from raman_mda_engine import RamanEngine
    from napari_raman_widget.pause_shutter import PausableCameraEngine, PausableRamanEngine
    from raman_mda_engine.grid_plan import iter_grid_events

    cls = dict(camera=PausableCameraEngine, raman=RamanEngine, pausable_raman=PausableRamanEngine)[engine_name]
    grid = dict(left=0, right=250, bottom=0, top=180,
                fov_width=100, fov_height=100, overlap=20)
    sequence = MDASequence(channels=["BF"], **(
        dict(stage_positions=[dict(sequence=dict(grid_plan=grid))]) if nested else dict(grid_plan=grid)))
    before = [(e.x_pos, e.y_pos) for e in iter_grid_events(sequence)]
    engine = object.__new__(cls)
    engine._mmc = Mock()
    engine._mmc.getImageWidth.return_value = 100
    engine._mmc.getImageHeight.return_value = 100
    engine._mmc.getPixelSizeUm.return_value = 2  # Deliberately differs from calibration.
    engine._mmc.getROI.return_value = (0, 0, 200, 200)
    engine._z_correction = {}
    engine._update_config_device_props = Mock()
    monkeypatch.setattr(MDAEngine, "get_summary_metadata", lambda self, mda_sequence: mda_sequence.model_dump())
    # Exercise the actual upstream setup that previously overwrote the FOV,
    # dispatching its update hook through each application engine's MRO.
    metadata = MDAEngine.setup_sequence(engine, sequence)
    after = [(e.x_pos, e.y_pos) for e in iter_grid_events(sequence)]
    assert after == before
    plan = sequence.stage_positions[0].sequence.grid_plan if nested else sequence.grid_plan
    assert (plan.fov_width, plan.fov_height) == (100, 100)
    restored = MDASequence.model_validate(metadata)
    assert [(e.x_pos, e.y_pos) for e in iter_grid_events(restored)] == before
    xs, ys = zip(*after)
    assert min(xs) - 50 <= -50 and max(xs) + 50 >= 300
    assert min(ys) - 50 <= -50 and max(ys) + 50 >= 230


def test_engine_fills_only_unspecified_field_dimensions():
    from napari_raman_widget.pause_shutter import PausableCameraEngine
    sequence = MDASequence(grid_plan=dict(rows=2, columns=2, fov_width=77),
        stage_positions=[dict(sequence=dict(grid_plan=dict(rows=2, columns=2, fov_height=88)))])
    engine = object.__new__(PausableCameraEngine)
    engine._mmc = Mock()
    engine._mmc.getImageWidth.return_value = 120
    engine._mmc.getImageHeight.return_value = 80
    engine._update_grid_fov_sizes(.5, sequence)
    assert (sequence.grid_plan.fov_width, sequence.grid_plan.fov_height) == (77, 40)
    child = sequence.stage_positions[0].sequence.grid_plan
    assert (child.fov_width, child.fov_height) == (60, 88)
