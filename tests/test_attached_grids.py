from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget
from useq import MDASequence

from napari_raman_widget.attached_grids import AttachedGrids


@pytest.fixture
def attached():
    app = QApplication.instance() or QApplication([])
    container = QWidget()
    panel = SimpleNamespace(tab_wdg=Mock(), grid_plan=object(), value=Mock(),
                            valueChanged=Mock())
    modes = SimpleNamespace(panel=panel, mode="imaging", owner=SimpleNamespace(),
                            bounds_focus=SimpleNamespace(settings=lambda: {}))
    widget = AttachedGrids(modes, QVBoxLayout(container))
    yield widget
    container.close()


@pytest.mark.parametrize("geometry", [
    dict(top=2762.1, bottom=2485, left=16002.4, right=15805.8),
    dict(width=200, height=300),
])
def test_missing_field_size_does_not_crash_saved_grid_summary(attached, geometry):
    sequence = MDASequence(grid_plan=geometry)
    with pytest.raises(ValueError, match="field of view"):
        sequence.grid_plan.num_positions()
    attached.restore({"saved": {"imaging": [dict(grid=geometry, positions=[])],
                                "galvo": []}, "managed": ["imaging"]})
    attached.refresh()
    assert "needs camera field size" in attached.list.item(0).text()
    assert attached.rows == [("imaging", 0)]
    attached.list.setCurrentRow(0)
    attached.remove()
    assert attached.list.count() == 0


def test_missing_field_size_cannot_be_attached(attached):
    attached.modes.panel.value.return_value = MDASequence(
        grid_plan=dict(top=300, bottom=0, left=0, right=200))
    with pytest.raises(ValueError, match="without a camera field size"):
        attached._add()
    assert attached.saved["imaging"] == []
    assert not attached.capturing


def test_calibrated_bounds_survive_save_restore_and_compile(attached):
    from raman_mda_engine.grid_centering import install_grid_centering
    install_grid_centering()  # Normally installed by the grid editor.
    sequence = MDASequence(grid_plan=dict(top=300, bottom=0, left=0, right=200,
                                        fov_width=100, fov_height=100),
                           stage_positions=[dict(z=42)])
    attached.modes.panel.value.return_value = sequence
    attached._add()
    attached.restore(attached.settings())
    attached.refresh()
    assert "12 camera fields" in attached.list.item(0).text()
    compiled = attached.apply_imaging(sequence)
    assert len(list(compiled)) == 12
    assert all(event.z_pos == 42 for event in compiled)


@pytest.mark.parametrize("order", ["cg", "cpg", "tcg", "gc", "pgc", "tgc"])
def test_attached_imaging_grids_obey_channel_tile_order(attached, order):
    from raman_mda_engine.grid_plan import imaging_grid_events
    from napari_raman_widget.pause_shutter import PausableCameraEngine
    sequence = MDASequence(axis_order=order, channels=["BF", "FL"],
                           time_plan=dict(loops=2, interval=0) if "t" in order else None)
    entries = [dict(grid=dict(rows=1, columns=n, fov_width=10, fov_height=10),
                    positions=[dict(x=i * 100, y=0, z=42)], bounds_focus={})
               for i, n in enumerate((2, 3))]
    attached.restore(dict(saved=dict(imaging=entries, galvo=[]), managed=["imaging"]))
    compiled = attached.apply_imaging(sequence)
    compiled = MDASequence.model_validate_json(compiled.model_dump_json())
    times = range(2 if "t" in order else 1)
    if order.index("c") < order.index("g"):
        expected = [(t, c, p, g) for t in times
                    for c in range(2) for p, count in enumerate((2, 3)) for g in range(count)]
    else:
        expected = [(t, c, p, g) for t in times
                    for p, count in enumerate((2, 3)) for g in range(count) for c in range(2)]
    def indices(events):
        return [(e.index.get("t", 0), e.index["c"], e.index["p"], e.index["g"]) for e in events]
    assert indices(imaging_grid_events(compiled)) == expected
    engine = object.__new__(PausableCameraEngine)
    engine._mmc = Mock()
    engine._mmc.getFocusDevice.return_value = ""
    engine.use_hardware_sequencing = False
    assert indices(engine.event_iterator(compiled)) == expected
    assert compiled.metadata["confocal_control"]["imaging_axis_order"] == order
    assert indices(compiled) == expected


@pytest.mark.parametrize("order", ["gc", "cg"])
@pytest.mark.parametrize("do_stack", [False, True])
def test_grid_order_keeps_z_channel_offsets_and_shutter_boundaries(attached, order, do_stack):
    from raman_mda_engine.grid_plan import imaging_grid_events
    sequence = MDASequence(axis_order="t" + order + "z", time_plan=dict(loops=2, interval=0),
        z_plan=dict(relative=[-1, 1]), channels=[dict(config="BF", z_offset=2), dict(config="FL", z_offset=5, do_stack=do_stack)],
        keep_shutter_open_across=["g"])
    attached.restore(dict(saved=dict(imaging=[dict(
        grid=dict(rows=1, columns=2, fov_width=10, fov_height=10),
        positions=[dict(x=0, y=0, z=42)], bounds_focus={})], galvo=[]), managed=["imaging"]))
    compiled = attached.apply_imaging(sequence)
    actual = list(imaging_grid_events(compiled))
    # Independent native global-grid reference has the same single origin.
    reference = sequence.replace(grid_plan=dict(rows=1, columns=2, fov_width=10, fov_height=10),
        stage_positions=[dict(x=0, y=0, z=42)], axis_order="tp" + order + "z")
    def comparable(e):
        return (dict(e.index), e.channel.config, e.x_pos, e.y_pos, e.z_pos, e.keep_shutter_open)
    assert list(map(comparable, actual)) == list(map(comparable, imaging_grid_events(reference)))
