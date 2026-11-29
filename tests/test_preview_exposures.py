"""Exercise the MDA/preview exposure link with real Qt widgets and a fake camera."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

from qtpy import QtGui, QtWidgets
from qtpy.QtCore import QObject, Signal

for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
    if not hasattr(QtGui, name):
        setattr(QtGui, name, getattr(QtWidgets, name))

spec = importlib.util.spec_from_file_location(
    "preview_under_test",
    Path(__file__).parents[1] / "napari_raman_widget" / "live_preview.py",
)
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


class Events(QObject):
    configSet = Signal(str, str)
    channelGroupChanged = Signal(str)
    systemConfigurationLoaded = Signal()
    exposureChanged = Signal(str, float)


class Core:
    def __init__(self):
        self.events = Events()
        self.channel = "BF"
        self.group = "Channel"
        self.exposure = 10.0
        self.running = False
        self.mda = SimpleNamespace(is_running=lambda: self.running)
        self.defaults = {"BF": "10", "GFP": "200", "Unknown": "nan"}

    def getCameraDevice(self):
        return "Camera"

    def getLoadedDevices(self):
        return ["Camera"]

    def getChannelGroup(self):
        return self.group

    def getCurrentConfig(self, group):
        return self.channel

    def getConfigData(self, group, channel):
        return [("Camera", "Exposure", self.defaults[channel])]

    def getExposure(self, *_args):
        return self.exposure

    def setExposure(self, value):
        self.exposure = value
        self.events.exposureChanged.emit("Camera", value)

    def switch(self, channel):
        self.channel = channel
        # Presets can change hardware exposure before configSet is emitted.
        if channel != "Unknown":
            self.setExposure(float(self.defaults[channel]))
        self.events.configSet.emit(self.group, channel)


class PreviewExposureTests(unittest.TestCase):
    def test_repeated_edits_with_exposure_in_selected_preset(self):
        from pymmcore_plus import CMMCorePlus
        from pymmcore_widgets.useq_widgets import ChannelTable
        from qtpy.QtTest import QTest
        from useq import Channel

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = QtWidgets.QWidget()
        core = CMMCorePlus()
        # The pinned pymmcore uses device ABI 71; newer system installs use 75.
        # Prefer the compatible demo bundle, but honor an explicit test override.
        if os.name == "nt" and not os.environ.get("MICROMANAGER_PATH"):
            # Sandboxed test runners may redirect LOCALAPPDATA.
            for local_data in (Path(os.environ["LOCALAPPDATA"]),
                               Path.home() / "AppData/Local"):
                demo_bundle = local_data / (
                    "pymmcore-plus/pymmcore-plus/mm/Micro-Manager_2.0.3_20250310"
                )
                if demo_bundle.is_dir():
                    core.setDeviceAdapterSearchPaths([str(demo_bundle)])
                    break
        self.addCleanup(core.unloadAllDevices)
        core.loadSystemConfiguration(str(
            Path(__file__).parents[2] / "raman-mda-engine/tests/test-config.cfg"
        ))
        camera = core.getCameraDevice()
        core.setExposure(10)
        core.defineConfig("Channel", "BF", camera, "Exposure", core.getProperty(camera, "Exposure"))
        core.setConfig("Channel", "BF")
        core.waitForConfig("Channel", "BF")
        widget = preview.ExposureWidget(parent=window, mmcore=core)
        controller = preview.PreviewChannelExposures(window, core)
        channels = ChannelTable(parent=window)
        channels.setChannelGroups({"Channel": ["BF"]})
        channels.setValue([Channel(config="BF", exposure=10)])
        controller.bind_mda(channels, loaded=True)
        editor = channels.table().cellWidget(0, channels.table().indexOf(channels.EXPOSURE))
        try:
            for exposure in (32, 74):
                editor.selectAll()
                QTest.keyClicks(editor, str(exposure))
                self.assertEqual(core.getCurrentConfig("Channel"), "")
                self.assertEqual(core.getExposure(), exposure)
                self.assertEqual(widget.spinBox.value(), exposure)
            widget.spinBox.setValue(53)
            self.assertEqual(editor.value(), 53)
        finally:
            controller.disconnect()
            window.close()
        self.assertIsNotNone(app)

    def test_mda_and_preview_share_camera_channel_edits(self):
        from pymmcore_widgets.useq_widgets import ChannelTable
        from useq import Channel

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = QtWidgets.QWidget()
        core = Core()
        widget = preview.ExposureWidget(parent=window, mmcore=core)
        controller = preview.PreviewChannelExposures(window, core)
        channels = ChannelTable(parent=window)
        channels.setChannelGroups({"Channel": ["BF", "GFP", "RM"]})
        channels.setValue([Channel(config=name, exposure=ms) for name, ms in
                           [("BF", 32), ("GFP", 150), ("RM", 800)]])
        controller.bind_mda(channels, loaded=True)
        self.assertEqual(widget.spinBox.value(), 32)
        table = channels.table()
        table.setRowData(1, {"exposure": 240})
        self.assertEqual(core.exposure, 32)
        core.switch("GFP")
        self.assertEqual(widget.spinBox.value(), 240)
        widget.spinBox.setValue(125)
        self.assertEqual([c.exposure for c in channels.value()], [32, 125, 800])
        table.setRowData(1, {"exposure": 75})
        self.assertEqual(widget.spinBox.value(), 75)
        core.running = True
        core.setExposure(999)
        self.assertEqual(channels.value()[1].exposure, 75)
        core.running = False
        channels.setValue([Channel(config="GFP", exposure=42)])
        controller.mda_plan_loaded()
        self.assertEqual(widget.spinBox.value(), 42)
        widget.spinBox.setValue(63)
        channels.setValue([])
        core.switch("BF")
        self.assertEqual(widget.spinBox.value(), 10)
        widget.spinBox.setValue(19)
        channels._add_row()
        self.assertEqual(channels.value()[0].exposure, 19)
        controller.disconnect()
        window.close()
        self.assertIsNotNone(app)

    def test_preview_alone_leaves_exposure_to_the_camera(self):
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        window = QtWidgets.QWidget()
        core = Core()
        widget = preview.ExposureWidget(parent=window, mmcore=core)
        controller = preview.PreviewChannelExposures(window, core)
        widget.spinBox.setValue(35)
        core.switch("GFP")
        self.assertEqual(widget.spinBox.value(), 200)
        widget.spinBox.setValue(450)
        core.switch("BF")
        self.assertEqual(core.exposure, 10)
        core.switch("GFP")
        self.assertEqual(core.exposure, 200)
        core.switch("Unknown")
        widget.spinBox.setValue(77)
        core.switch("GFP")
        core.switch("Unknown")
        self.assertEqual(core.exposure, 200)
        controller.disconnect()
        core.switch("BF")
        self.assertEqual(core.exposure, 10)
        window.close()
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
