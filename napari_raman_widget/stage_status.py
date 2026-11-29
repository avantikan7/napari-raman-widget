"""Event-driven focus position beside napari's cursor status."""

import math

from qtpy.QtCore import QTimer, Signal, Slot
from qtpy.QtWidgets import QLabel


class TemperatureStatusLabel(QLabel):
    alarm = Signal(str)

    def __init__(self, parent=None):
        super().__init__("Laser: -- °C", parent)
        self._monitor = None
        self._alarm_id = 0
        self.setContentsMargins(6, 0, 12, 0)
        self.setToolTip("Laser temperature from Dev1/AI0 (PTC ACT T MON). Cutoff: >32 °C.")
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._refresh)

    def bind(self, monitor):
        self.unbind()
        self.setToolTip("Laser temperature from Dev1/AI0 (PTC ACT T MON). Cutoff: >32 °C when connected.")
        self._monitor = monitor
        self._timer.start()
        self._refresh()

    def unbind(self):
        self._timer.stop()
        self._monitor = None
        self._alarm_id = 0
        self.setText("Laser: -- °C")
        self.setStyleSheet("")

    @Slot()
    def _refresh(self):
        if self._monitor is None:
            return
        reading = self._monitor.reading
        value = "--" if reading.celsius is None else f"{reading.celsius:.2f}"
        voltage = reading.voltage
        source = f" (AI0 {voltage:.3f} V)" if voltage is not None and math.isfinite(voltage) else ""
        self.setText(f"Laser: {value} °C{source}")
        self.setStyleSheet("color: #ff6666;" if reading.error else "")
        if reading.alarm_id > self._alarm_id:
            self._alarm_id = reading.alarm_id
            self.alarm.emit(reading.alarm)


class StageStatusLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._core = None
        self._z_device = ""
        self._z = None
        self.setToolTip(
            "Last reported Z stage position in micrometers. "
            "Updates when the microscope reports a position change."
        )
        self.setContentsMargins(6, 0, 12, 0)
        self._render()

    def bind(self, core):
        self.unbind()
        self._core = core
        core.events.stagePositionChanged.connect(self._on_z)
        core.events.systemConfigurationLoaded.connect(self._refresh)
        self._refresh()

    def unbind(self):
        if self._core is not None:
            for signal, callback in (
                (self._core.events.stagePositionChanged, self._on_z),
                (self._core.events.systemConfigurationLoaded, self._refresh),
            ):
                try:
                    signal.disconnect(callback)
                except (RuntimeError, ValueError, TypeError):
                    pass
        self._core = None
        self._z_device = ""
        self._z = None
        self._render()

    @Slot()
    def _refresh(self):
        self._z = None
        self._z_device = ""
        try:
            self._z_device = self._core.getFocusDevice()
            if self._z_device:
                self._z = self._core.getPosition(self._z_device)
        except Exception:
            pass
        self._render()

    @Slot(str, float)
    def _on_z(self, device, z):
        if self._core is not None and device == self._z_device:
            self._z = z
            self._render()

    def _render(self):
        value = (
            f"{self._z:.2f}"
            if self._z is not None and math.isfinite(self._z)
            else "--"
        )
        self.setText(f"Z: {value} µm")
