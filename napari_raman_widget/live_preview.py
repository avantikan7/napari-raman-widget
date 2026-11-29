"""Manage live-preview channel controls, exposures, and image calibration."""

from math import isfinite

from pymmcore_widgets import ChannelGroupWidget, ChannelWidget, ExposureWidget
from qtpy.QtCore import QObject, QSignalBlocker, Qt, QTimer, Slot


def ensure_preview_layer(viewer, core):
    """Create the live feed's image layer without starting camera acquisition."""
    if "preview" in viewer.layers:
        return viewer.layers["preview"]
    width, height = int(core.getImageWidth()), int(core.getImageHeight())
    if width <= 0 or height <= 0:
        return None

    import numpy as np

    pixel_size = core.getPixelSizeUm() or 1.0
    bit_depth = int(core.getImageBitDepth())
    dtype = np.uint8 if bit_depth <= 8 else np.uint16 if bit_depth <= 16 else np.uint32
    layer = viewer.add_image(
        np.zeros((height, width), dtype=dtype),
        name="preview",
        metadata={"mode": "preview"},
        scale=(pixel_size, pixel_size),
        contrast_limits=(0, 2 ** max(1, bit_depth) - 1),
    )
    viewer.reset_view()
    return layer


class LivePreviewChannelLock(QObject):
    def __init__(self, window, core):
        super().__init__(window)
        self._window = window
        self._core = core
        self._saved = {}
        self._connections = (
            (core.events.continuousSequenceAcquisitionStarted, self._started),
            (core.events.sequenceAcquisitionStopped, self._sync),
            (core.events.systemConfigurationLoaded, self._sync),
        )
        for signal, slot in self._connections:
            signal.connect(slot)
        window.destroyed.connect(self.disconnect)
        self._sync()

    @Slot()
    def _started(self):
        self._set_locked(True)

    @Slot()
    def _sync(self):
        self._set_locked(self._core.isSequenceRunning())

    def _set_locked(self, locked):
        if locked:
            for kind in (ChannelWidget, ChannelGroupWidget):
                for widget in self._window.findChildren(kind):
                    if widget not in self._saved:
                        # Preserve explicit disabling, independently of ancestors.
                        self._saved[widget] = not widget.testAttribute(
                            Qt.WA_ForceDisabled
                        )
                        widget.setEnabled(False)
        else:
            for widget, enabled in self._saved.items():
                widget.setEnabled(enabled)
            self._saved.clear()

    @Slot()
    def disconnect(self):
        connections = self._connections
        self._connections = ()
        for signal, slot in connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                # Qt may already have disconnected or deleted objects on shutdown.
                pass


def install_live_preview_channel_lock(window, core):
    """Install once per Micro-Manager window, including an already-live core."""
    lock = getattr(window, "_raman_live_channel_lock", None)
    if lock is None:
        lock = LivePreviewChannelLock(window, core)
        window._raman_live_channel_lock = lock
    if getattr(window, "_raman_channel_exposures", None) is None:
        window._raman_channel_exposures = PreviewChannelExposures(window, core)
    return lock


class PreviewChannelExposures(QObject):
    """Share user-selected camera exposures between preview and MDA."""

    def __init__(self, window, core):
        super().__init__(window)
        self._core = core
        self._exposures = {}
        self._channels = None
        self._selected_channel = ""
        self._rows = {}
        self._syncing = False
        self._connections = [
            (core.events.configSet, self._channel_changed),
            (core.events.channelGroupChanged, self._group_changed),
            (core.events.systemConfigurationLoaded, self._reset),
        ]
        # ExposureWidget blocks spinBox signals when synchronizing from the core.
        # Listen to edits here so MDA, autofocus, and preset changes cannot replace
        # the user's preview values with their own camera exposures.
        for widget in window.findChildren(ExposureWidget):
            def edited(value, widget=widget):
                self._remember(widget._camera, value)
            self._connections.append((widget.spinBox.valueChanged, edited))
        for signal, slot in self._connections:
            signal.connect(slot)
        window.destroyed.connect(self.disconnect)
        self._group_changed(core.getChannelGroup())

    def _remember(self, camera, exposure):
        core = self._core
        if core.mda.is_running() or camera != core.getCameraDevice():
            return
        group = core.getChannelGroup()
        channel = self._preview_channel(group)
        if channel and isfinite(exposure) and exposure > 0:
            self._exposures[group, channel, camera] = float(exposure)
            if self._channels is not None and channel != "RM":
                table = self._channels.table()
                self._syncing = True
                try:
                    for row in range(table.rowCount()):
                        data = table.rowData(row)
                        if (data.get("group"), data.get("config")) == (group, channel):
                            table.setRowData(row, {"exposure": exposure})
                finally:
                    self._syncing = False
                self._sync_mda()

    def bind_mda(self, channels, *, loaded=False):
        self._channels = channels
        channels.valueChanged.connect(self._sync_mda)
        channels.destroyed.connect(self._forget_mda)
        self._sync_mda(loaded=loaded)

    @Slot()
    def _forget_mda(self):
        self._channels = None
        self._rows.clear()

    def mda_plan_loaded(self):
        self._sync_mda(loaded=True)

    def _sync_mda(self, *, loaded=False):
        core = self._core
        if self._syncing or core.mda.is_running():
            return
        camera = core.getCameraDevice()
        if not camera:
            return
        group = core.getChannelGroup()
        active = (group, self._preview_channel(group), camera)
        table = self._channels.table()
        rows = {}
        self._syncing = True
        try:
            for row in range(table.rowCount()):
                data = table.rowData(row)
                channel = data.get("config")
                exposure = data.get("exposure")
                if not channel or channel == "RM" or exposure is None:
                    continue
                key = data.get("group"), channel, camera
                cell = table.cellWidget(row, table.indexOf(self._channels.EXPOSURE))
                cell.setKeyboardTracking(True)
                previous = self._rows.get(cell)
                if not loaded and (previous is None or previous[0] != key):
                    # BF starts at 33.33 ms; later user edits take precedence.
                    default = 33.33 if channel == "BF" else exposure
                    cell.setValue(self._exposures.get(key, default))
                    exposure = cell.value()
                rows[cell] = key, exposure
                if loaded or previous != rows[cell]:
                    self._exposures[key] = exposure
                    if key == active:
                        self._apply_preview_exposure(camera, exposure)
            self._rows = rows
        finally:
            self._syncing = False

    def _preview_channel(self, group):
        # Changing a property included in the preset can make MMCore report
        # no exact preset match even while that channel is still selected.
        return (self._core.getCurrentConfig(group) or self._selected_channel) if group else ""

    def _apply_preview_exposure(self, camera, exposure):
        core = self._core
        if core.getExposure() != exposure:
            core.setExposure(exposure)
        # Some camera adapters do not emit exposureChanged on a write.
        actual = core.getExposure()
        for widget in self.parent().findChildren(ExposureWidget):
            if widget._camera == camera and widget.spinBox.value() != actual:
                with QSignalBlocker(widget.spinBox):
                    widget.spinBox.setValue(actual)

    def _channel_changed(self, group, channel):
        core = self._core
        if group != core.getChannelGroup():
            return
        self._selected_channel = channel
        if self._channels is None or core.mda.is_running() or not channel or channel == "RM":
            return
        camera = core.getCameraDevice()
        if not camera:
            return
        # Only the MDA link should override what the channel preset itself did.
        key = group, channel, camera
        if not any(row_key == key for row_key, _ in self._rows.values()):
            return
        exposure = self._exposures.get(key)
        if exposure is not None and isfinite(exposure) and exposure > 0:
            self._apply_preview_exposure(camera, exposure)

    def _group_changed(self, group):
        self._selected_channel = ""
        if group:
            self._channel_changed(group, self._core.getCurrentConfig(group))

    def _reset(self):
        self._exposures.clear()
        self._group_changed(self._core.getChannelGroup())
        if self._channels is not None:
            self.mda_plan_loaded()

    @Slot()
    def disconnect(self):
        connections, self._connections = self._connections, []
        if self._channels is not None:
            connections.extend([
                (self._channels.valueChanged, self._sync_mda),
                (self._channels.destroyed, self._forget_mda),
            ])
            self._forget_mda()
        for signal, slot in connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass


class PreviewScaleBar(QObject):
    """Show the pixel-size table's current calibration in the preview canvas."""

    def __init__(self, window, viewer, core):
        super().__init__(window)
        self._viewer = viewer
        self._core = core
        self._connections = (
            (core.events.pixelSizeChanged, self._sync),
            (core.events.configSet, self._sync),
            (core.events.systemConfigurationLoaded, self._sync),
            (viewer.layers.events.inserted, self._sync),
            (viewer.layers.events.removed, self._sync),
        )
        for signal, slot in self._connections:
            signal.connect(slot)
        viewer.scale_bar.unit = "um"
        viewer.scale_bar.position = "bottom_right"
        viewer.scale_bar.box = True
        # The pixel-size table saves edits with core events blocked. Poll as
        # well so calibration changes reach paused and live previews alike.
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._sync)
        self._timer.start()
        window.destroyed.connect(self.disconnect)
        self._sync()

    def _sync(self, *_args):
        pixel_size = float(self._core.getPixelSizeUm())
        valid = isfinite(pixel_size) and pixel_size > 0
        preview = self._viewer.layers["preview"] if "preview" in self._viewer.layers else None
        if preview is not None:
            scale = (pixel_size, pixel_size) if valid else (1.0, 1.0)
            if tuple(preview.scale) != scale:
                preview.scale = scale
        self._viewer.scale_bar.visible = valid and preview is not None

    @Slot()
    def disconnect(self):
        self._timer.stop()
        connections, self._connections = self._connections, ()
        for signal, slot in connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass


def install_preview_scale_bar(window, viewer, core):
    if getattr(window, "_raman_preview_scale_bar", None) is None:
        window._raman_preview_scale_bar = PreviewScaleBar(window, viewer, core)
    else:
        window._raman_preview_scale_bar._sync()
