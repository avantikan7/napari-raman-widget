import math
import threading
import time
from unittest.mock import Mock

import pytest
from pymmcore_plus import CMMCorePlus

from napari_raman_widget.laser_source import DEVICE, MASK, LaserSource
from napari_raman_widget.laser_temperature import (
    LaserTemperatureMonitor, TemperatureReading, temperature_c,
)


def voltage_at(celsius):
    return math.exp(3892 * (1 / (celsius + 273.15) - 1 / 298.15))


@pytest.mark.parametrize("celsius", [10, 25, 31.99, 32, 32.01, 50])
def test_ntc_conversion(celsius):
    assert temperature_c(voltage_at(celsius)) == pytest.approx(celsius)
    assert temperature_c(1.0) == pytest.approx(25)
    assert voltage_at(32) == pytest.approx(0.7412, abs=0.0001)


@pytest.mark.parametrize("voltage", [0, -1, 6, float("nan"), float("inf"), 1e-100])
def test_invalid_monitor_voltage(voltage):
    with pytest.raises(ValueError):
        temperature_c(voltage)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep", Mock())
    import nidaqmx
    from napari_raman_widget import laser_temperature

    task = Mock()
    task.read.return_value = 1.0
    monkeypatch.setattr(nidaqmx, "Task", Mock(return_value=task))
    thread = Mock()
    thread.is_alive.return_value = False
    monkeypatch.setattr(laser_temperature.threading, "Thread", Mock(return_value=thread))
    core = Mock(wraps=CMMCorePlus())
    core.getProperty.return_value = "Dev1/port0"
    core.getStateLabels.return_value = tuple(map(str, range(256)))
    core.getStateFromLabel.side_effect = lambda device, label: int(label)
    writes = [135]
    core.getState.side_effect = lambda device: writes[-1]
    core.setState.side_effect = lambda device, state: writes.append(state)
    core.waitForDevice.return_value = None
    core.defineConfig("Channel", "BF", DEVICE, "Label", "4")
    core.defineConfig("Channel", "RM", DEVICE, "State", "7")
    return core, task, writes


def test_preview_reports_hot_temperature_without_claiming_laser_shutdown(rig):
    from nidaqmx.constants import TerminalConfiguration

    _, task, writes = rig
    task.read.return_value = voltage_at(33)
    preview = LaserTemperatureMonitor()
    preview.start()
    task.ai_channels.add_ai_voltage_chan.assert_called_once_with(
        "Dev1/ai0", min_val=0, max_val=6, terminal_config=TerminalConfiguration.DIFF,
    )
    assert preview.reading.celsius == pytest.approx(33)
    assert "exceeds" in preview.reading.error
    assert preview.reading.alarm_id == 0
    assert writes == [135]
    preview.close()
    task.close.assert_called_once()


def test_hot_trip_preserves_other_bits_and_requires_manual_restart(rig):
    core, task, writes = rig
    source = LaserSource(core, monitor_temperature=True)
    monitor = source.temperature_monitor
    assert source.enabled
    task.read.return_value = voltage_at(31.99)
    monitor._sample()
    assert source.enabled
    task.read.return_value = voltage_at(32.01)
    monitor._sample()
    assert source.enabled
    assert monitor.reading.voltage == pytest.approx(
        (1.0 + voltage_at(31.99) + voltage_at(32.01)) / 3
    )
    assert monitor.reading.celsius == pytest.approx(temperature_c(monitor.reading.voltage))
    for _ in range(3):
        monitor._sample()
    assert not source.enabled
    assert writes[-1] == 131
    assert monitor.reading.alarm_id == 1
    assert "32" in monitor.reading.alarm
    assert list(core.getConfigData("Channel", "BF")) == [(DEVICE, "Label", "0")]
    assert list(core.getConfigData("Channel", "RM")) == [(DEVICE, "State", "3")]
    with pytest.raises(RuntimeError, match="exceeds"):
        source.set_enabled(True)
    monitor._sample()
    assert monitor.reading.alarm_id == 1  # No repeated popup while hot.
    source.restore_after_mda()
    assert not writes[-1] & MASK
    task.read.return_value = 1.0
    monitor._sample()
    source.restore_after_mda()
    assert not source.enabled and not writes[-1] & MASK
    source.set_enabled(True)
    assert source.enabled
    source.close()
    assert not writes[-1] & MASK
    task.close.assert_called_once()


@pytest.mark.parametrize("reading", [voltage_at(36), 0, float("nan"), RuntimeError("AI timeout")])
def test_bad_startup_never_enables_laser(rig, reading):
    core, task, writes = rig
    if isinstance(reading, Exception):
        task.read.side_effect = reading
    else:
        task.read.return_value = reading
    source = LaserSource(core, monitor_temperature=True)
    assert all(not value & MASK for value in writes[1:])
    assert not source.enabled
    assert source.temperature_monitor.reading.alarm_id == 1
    source.close()


def test_off_is_not_rolled_back_when_preset_write_fails(rig):
    core, task, writes = rig
    source = LaserSource(core, monitor_temperature=True)
    core.defineConfig.side_effect = RuntimeError("preset failed")
    task.read.return_value = voltage_at(40)
    for _ in range(4):
        source.temperature_monitor._sample()
    assert not source.enabled and not writes[-1] & MASK
    assert "could not be confirmed" in source.temperature_monitor.reading.alarm
    source.restore_after_mda()
    assert not writes[-1] & MASK
    core.defineConfig.side_effect = None
    task.read.return_value = 1.0  # Retry incomplete shutdown even after cooling.
    source.temperature_monitor._sample()
    assert "Laser switched off" in source.temperature_monitor.reading.alarm
    source.close()


def test_daq_setup_failure_leaves_source_off_and_releases_task(rig):
    core, task, writes = rig
    task.ai_channels.add_ai_voltage_chan.side_effect = RuntimeError("AI0 reserved")
    with pytest.raises(RuntimeError, match="AI0 reserved"):
        LaserSource(core, monitor_temperature=True)
    assert not writes[-1] & MASK
    task.close.assert_called_once()


def test_exact_limit_does_not_trip(rig):
    core, task, _ = rig
    source = LaserSource(core, monitor_temperature=True)
    task.read.return_value = voltage_at(32)
    for _ in range(4):
        source.temperature_monitor._sample()
    assert source.enabled
    source.close()


def test_stale_reading_blocks_enable_and_mda_restore(rig):
    core, task, writes = rig
    source = LaserSource(core, monitor_temperature=True)
    source.temperature_monitor.reading = TemperatureReading(25, 1, time.monotonic() - 2, "")
    with pytest.raises(RuntimeError, match="stale"):
        source.set_enabled(True)
    source.restore_after_mda()
    assert not source.enabled and not writes[-1] & MASK
    source.close()


def test_background_shutdown_does_not_need_qt_event_loop(monkeypatch):
    import nidaqmx

    task = Mock()
    task.read.return_value = 1.0
    monkeypatch.setattr(nidaqmx, "Task", Mock(return_value=task))
    tripped = threading.Event()
    monitor = LaserTemperatureMonitor()
    monitor.start(tripped.set)
    try:
        task.read.return_value = voltage_at(40)
        assert tripped.wait(2)
        assert monitor.reading.celsius > 32
    finally:
        monitor.close()
    assert monitor._thread is None
    task.close.assert_called_once()


@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_status_label_shows_temperature_and_emits_one_alarm(qapp):
    from napari_raman_widget.stage_status import TemperatureStatusLabel

    label = TemperatureStatusLabel()
    monitor = LaserTemperatureMonitor()
    monitor._task = Mock()
    monitor._task.read.return_value = 0.98
    monitor._sample()
    alarms = []
    label.alarm.connect(alarms.append)
    label.bind(monitor)
    assert label.text() == "Laser: 25.46 °C (AI0 0.980 V)"
    monitor.reading = TemperatureReading(36, voltage_at(36), time.monotonic(), "hot", 1, "Laser off")
    label._refresh()
    label._refresh()
    assert alarms == ["Laser off"]
    assert "36.00" in label.text()
    label.unbind()
    assert not label._timer.isActive()
    assert "--" in label.text()
    label.deleteLater()
    qapp.processEvents()


def test_warning_popup_reports_trip_and_shutdown_failure(monkeypatch, qapp):
    from qtpy import QtGui, QtWidgets

    for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
        if not hasattr(QtGui, name):
            monkeypatch.setattr(QtGui, name, getattr(QtWidgets, name), raising=False)
    from napari_raman_widget.widget import HardwareWidget

    # Windows Qt's headless platform crashes in native dialog show(); keep
    # real dialog construction/content and intercept only window presentation.
    show = Mock()
    monkeypatch.setattr(QtWidgets.QMessageBox, "show", show)
    monkeypatch.setattr(QtWidgets.QMessageBox, "raise_", Mock())
    owner = QtWidgets.QWidget()
    owner.laser_source_toggle = QtWidgets.QCheckBox(owner)
    owner.status = QtWidgets.QLabel(owner)
    owner._temperature_warning = None
    HardwareWidget._on_temperature_alarm(owner, "Laser temperature 36 °C. Laser switched off.")
    popup = owner._temperature_warning
    show.assert_called_once()
    assert "36 °C" in popup.text()
    assert not owner.laser_source_toggle.isChecked()
    HardwareWidget._on_temperature_alarm(owner, "Laser shutdown could not be confirmed: write failed")
    assert owner._temperature_warning is popup
    assert owner.laser_source_toggle.text() == "Off (unconfirmed)"
    popup.close()
    owner.deleteLater()
    qapp.processEvents()
