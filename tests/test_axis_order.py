import pytest
from qtpy.QtWidgets import QApplication
from pymmcore_widgets.useq_widgets._mda_sequence import MDASequenceWidget
from useq import MDASequence

from napari_raman_widget.axis_order import PositionAxisOrderMixin


class Editor(PositionAxisOrderMixin, MDASequenceWidget):
    pass


@pytest.fixture
def editor():
    app = QApplication.instance() or QApplication([])
    widget = Editor()
    widget.setValue(MDASequence(
        axis_order="pc", stage_positions=[dict(x=0), dict(x=10)],
        channels=["BF", "FL"],
    ))
    yield widget
    widget.close()


def test_positions_and_channels_can_be_reordered(editor):
    editor.tab_wdg.setCurrentWidget(editor.stage_positions)
    assert editor.axis_order.isEnabled()
    editor.axis_order.setCurrentText("cp")
    sequence = editor.value()
    assert tuple(sequence.axis_order) == ("c", "p")
    assert [(event.index["c"], event.index["p"]) for event in sequence] == [
        (0, 0), (0, 1), (1, 0), (1, 1),
    ]
    editor.setValue(sequence)
    assert editor.axis_order.currentText() == "cp"


def test_order_survives_toggling_other_axes(editor):
    editor.axis_order.setCurrentText("cp")
    editor.tab_wdg.setChecked(editor.time_plan, True)
    assert editor.axis_order.currentText().replace("t", "") == "cp"
    editor.tab_wdg.setChecked(editor.time_plan, False)
    assert editor.axis_order.currentText() == "cp"


def test_single_axis_and_locked_editor_are_disabled(editor):
    editor._locked = True
    editor._update_available_axis_orders()
    assert not editor.axis_order.isEnabled()
    editor._locked = False
    editor.tab_wdg.setChecked(editor.channels, False)
    assert editor.axis_order.currentText() == "p"
    assert not editor.axis_order.isEnabled()


def test_imaging_grid_channel_first_order_and_round_trip(editor):
    editor.setValue(MDASequence(axis_order="cg", channels=["BF", "FL"],
        grid_plan=dict(rows=2, columns=3, fov_width=10, fov_height=10)))
    assert editor.axis_order.findText("cg") >= 0
    editor.axis_order.setCurrentText("cg")
    sequence = editor.value()
    assert tuple(sequence.axis_order) == ("c", "g")
    assert [(e.index["c"], e.index["g"]) for e in sequence] == [
        (c, g) for c in range(2) for g in range(6)]
    editor.setValue(MDASequence.model_validate_json(sequence.model_dump_json()))
    assert editor.axis_order.currentText() == "cg"
    editor.tab_wdg.setChecked(editor.time_plan, True)
    assert editor.axis_order.currentText().replace("t", "") == "cg"
    editor.tab_wdg.setChecked(editor.time_plan, False)
    assert editor.axis_order.currentText() == "cg"
