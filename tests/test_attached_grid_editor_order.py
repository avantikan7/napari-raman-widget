import pytest
from useq import MDASequence

from test_galvo_grid import app, mda_panel
from raman_mda_engine.grid_plan import imaging_grid_events


@pytest.mark.parametrize("order", ["gc", "cg"])
def test_attached_grid_editor_roundtrip_preserves_order(mda_panel, order):
    panel, owner = mda_panel
    panel.setValue(MDASequence(axis_order=order, channels=["BF", "Rhodamine"],
        grid_plan=dict(rows=1, columns=3, fov_width=10, fov_height=10)))
    panel.tab_wdg.setChecked(panel.stage_positions, False)
    panel.tab_wdg.setChecked(panel.grid_plan, True)
    panel.axis_order.setCurrentText(order)
    panel.grid_modes.attached.add()
    assert len(panel.grid_modes.attached.saved["imaging"]) == 1
    expected = ([(g, c) for g in range(3) for c in range(2)] if order == "gc" else
                [(g, c) for c in range(2) for g in range(3)])
    for _ in range(2):
        sequence = panel.value()
        assert [(e.index["g"], e.index["c"]) for e in imaging_grid_events(sequence)] == expected
        panel.setValue(MDASequence.model_validate_json(sequence.model_dump_json()))
        # A native current-position row may be visible; ignore that internal
        # position axis when comparing the requested channel/grid ordering.
        assert panel.axis_order.currentText().replace("p", "") == order
