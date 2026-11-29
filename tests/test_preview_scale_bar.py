"""Preview calibration must update even when the table suppresses core events."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from napari.components import ViewerModel
from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QObject, Signal
from qtpy.QtTest import QTest

for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
    if not hasattr(QtGui, name):
        setattr(QtGui, name, getattr(QtWidgets, name))

spec = importlib.util.spec_from_file_location(
    "preview_scale_under_test",
    Path(__file__).parents[1] / "napari_raman_widget" / "live_preview.py",
)
preview_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview_module)


class Events(QObject):
    pixelSizeChanged = Signal(float)
    configSet = Signal(str, str)
    systemConfigurationLoaded = Signal()


def test_calibration_without_notification():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QWidget()
    viewer = ViewerModel()
    core = SimpleNamespace(events=Events(), pixel_size=0.0)
    core.getPixelSizeUm = lambda: core.pixel_size
    layer = viewer.add_image(np.zeros((20, 20)), name="preview")
    preview_module.install_preview_scale_bar(window, viewer, core)
    controller = window._raman_preview_scale_bar
    try:
        assert not viewer.scale_bar.visible
        # PixelSizeTable saves the new value inside block_core(events).
        core.pixel_size = 0.25
        QTest.qWait(700)
        assert viewer.scale_bar.visible
        np.testing.assert_allclose(layer.scale, [0.25, 0.25])
        assert viewer.scale_bar.unit == "um"
        core.pixel_size = 0.5
        QTest.qWait(700)
        np.testing.assert_allclose(layer.scale, [0.5, 0.5])
        core.pixel_size = 0
        core.events.pixelSizeChanged.emit(0)
        assert not viewer.scale_bar.visible
        viewer.layers.remove(layer)
        core.pixel_size = 0.1
        layer = viewer.add_image(np.zeros((20, 20)), name="preview")
        assert viewer.scale_bar.visible
        np.testing.assert_allclose(layer.scale, [0.1, 0.1])
        preview_module.install_preview_scale_bar(window, viewer, core)
        assert window._raman_preview_scale_bar is controller
        controller.disconnect()
        core.pixel_size = 0.2
        QTest.qWait(700)
        np.testing.assert_allclose(layer.scale, [0.1, 0.1])
    finally:
        controller.disconnect()
        window.close()
