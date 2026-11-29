from unittest.mock import patch

import pytest
from qtpy.QtWidgets import QApplication
from pymmcore_widgets.mda._save_widget import SaveGroupBox

from napari_raman_widget.save_directory import (
    AcquisitionSaveDirectoryMixin, DEFAULT_SAVE_DIRECTORY,
)


class PlanLoader:
    def setValue(self, metadata):
        # The upstream MDA editor restores this control on every plan load.
        self.save_info.setValue(metadata)


class Editor(AcquisitionSaveDirectoryMixin, PlanLoader):
    def __init__(self):
        self.save_info = SaveGroupBox()


@pytest.fixture
def editor():
    app = QApplication.instance() or QApplication([])
    panel = Editor()
    yield panel
    panel.save_info.close()


def test_default_survives_repeated_plan_updates(editor):
    for _ in range(3):
        editor.setValue({})
        assert editor.save_info.save_dir.text() == DEFAULT_SAVE_DIRECTORY
    with patch('pymmcore_widgets.mda._save_widget.QFileDialog.getExistingDirectory', return_value='') as dialog:
        editor.save_info._on_browse_clicked()
        assert dialog.call_args.args[2] == DEFAULT_SAVE_DIRECTORY


def test_selected_directory_survives_updates_while_save_unchecked(editor):
    editor.setValue({})
    with patch('pymmcore_widgets.mda._save_widget.QFileDialog.getExistingDirectory', return_value='C:/selected'):
        editor.save_info._on_browse_clicked()
    assert not editor.save_info.isChecked()
    editor.setValue({})
    assert editor.save_info.save_dir.text() == 'C:/selected'


def test_explicit_loaded_directory_is_respected(editor):
    editor.setValue({})
    editor.setValue({'save_dir': 'C:/loaded', 'should_save': True})
    assert editor.save_info.save_dir.text() == 'C:/loaded'
    assert editor.save_info.isChecked()
