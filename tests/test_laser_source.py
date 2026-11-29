from unittest.mock import Mock

import pytest
from pymmcore_plus import CMMCorePlus

from napari_raman_widget.laser_source import DEVICE, LaserSource, set_laser_shutter


@pytest.mark.parametrize("other_bits", [0, 2, 4, 6, 254])
def test_shutter_changes_only_line_zero(other_bits):
    core = Mock()
    core.getProperty.return_value = "Dev1/port0"
    writes = [other_bits]
    core.getState.side_effect = lambda device: writes[-1]
    core.setState.side_effect = lambda device, state: writes.append(state)

    set_laser_shutter(core, True)
    set_laser_shutter(core, False)

    assert writes == [other_bits, other_bits + 1, other_bits]
    core.setConfig.assert_not_called()


@pytest.mark.parametrize("seed_bit", [0, 8])
def test_source_edges_and_channel_presets(seed_bit, monkeypatch):
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep", Mock())
    # Use the real MM preset store with a simulated digital output.
    core = Mock(wraps=CMMCorePlus())
    core.getProperty.return_value = "Dev1/port0"
    core.getStateLabels.return_value = tuple(map(str, range(256)))
    core.getStateFromLabel.side_effect = lambda dev, label: int(label)
    writes = [135 | seed_bit]
    core.getState.side_effect = lambda dev: writes[-1]
    core.setState.side_effect = lambda dev, state: writes.append(state)
    core.waitForDevice.return_value = None
    core.defineConfig("Channel", "BF", DEVICE, "Label", str(seed_bit))
    core.defineConfig("Channel", "RM", DEVICE, "Label", str(1 | seed_bit))
    core.defineConfig("Channel", "RM_ND", DEVICE, "State", str(3 | seed_bit))
    core.defineConfig("Channel", "BF", DEVICE, "OutputChannel", "Dev1/port0")

    source = LaserSource(core)
    assert writes == [135 | seed_bit, 131 | seed_bit, 131, 139, 143]
    assert list(core.getConfigData("Channel", "BF")) == [(DEVICE, "Label", "12")]
    # Simulate cleanup changing the port. Preserve the final shutter/filter bits.
    core.setState(DEVICE, 130 | seed_bit)
    source.restore_after_mda()
    assert writes[-2:] == [138, 142]

    def preset_values():
        return [list(core.getConfigData("Channel", name))[0][2]
                for name in ("BF", "RM", "RM_ND")]

    assert preset_values() == ["12", "13", "15"]
    core.setState(DEVICE, 5 | seed_bit)  # RM preset applied after connecting.
    source.set_enabled(False)
    assert writes[-1] == 1
    assert preset_values() == ["0", "1", "3"]
    core.setState(DEVICE, 135 | seed_bit)
    source.restore_after_mda()
    assert writes[-1] == 131
    core.setState.side_effect = RuntimeError("write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        source.set_enabled(True)
    assert preset_values() == ["0", "1", "3"]
    core.setState.side_effect = lambda dev, state: writes.append(state)

    source.set_enabled(True)
    source.close()
    assert writes[-4:] == [139, 143, 139, 131]
    assert (DEVICE, "OutputChannel", "Dev1/port0") in list(core.getConfigData("Channel", "BF"))
    assert preset_values() == ["0", "1", "3"]


@pytest.mark.parametrize("enabled, initial, expected", [
    (True, 131, [139, 143]),
    (False, 143, [139, 131]),
])
def test_switch_order_and_two_second_delay(monkeypatch, enabled, initial, expected):
    core = Mock()
    core.getProperty.return_value = "Dev1/port0"
    core.getAvailableConfigs.return_value = []
    writes = [initial]
    events = []
    core.getState.side_effect = lambda device: writes[-1]

    def write(device, state):
        writes.append(state)
        events.append(("write", state))

    core.setState.side_effect = write
    core.waitForDevice.side_effect = lambda device: events.append(("wait", device))
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep",
                        lambda seconds: events.append(("sleep", seconds)))
    source = LaserSource(core)
    writes[:] = [initial]
    events.clear()
    source.set_enabled(enabled)
    assert events == [("write", expected[0]), ("wait", DEVICE),
                      ("sleep", 2.0), ("write", expected[1]), ("wait", DEVICE)]
    events.clear()
    source.restore_after_mda()
    assert events == []  # No extra delay when both lines already match.


def test_temperature_fault_during_seed_delay_prevents_source_enable(monkeypatch):
    core = Mock()
    core.getProperty.return_value = "Dev1/port0"
    core.getAvailableConfigs.return_value = []
    writes = [0]
    core.getState.side_effect = lambda device: writes[-1]
    core.setState.side_effect = lambda device, state: writes.append(state)
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep", Mock())
    source = LaserSource(core)
    source.set_enabled(False)
    writes.clear()
    writes.append(0)
    source.temperature_monitor = Mock()
    source.temperature_monitor.require_safe.side_effect = [None, RuntimeError("hot")]
    with pytest.raises(RuntimeError, match="hot"):
        source.set_enabled(True)
    assert writes == [0, 8, 8, 0]
    assert not source.enabled


@pytest.mark.parametrize("enabled, initial", [(True, 0), (False, 12)])
def test_failed_first_write_does_not_switch_second_line(monkeypatch, enabled, initial):
    core = Mock()
    core.getProperty.return_value = "Dev1/port0"
    core.getAvailableConfigs.return_value = []
    writes = [0]
    core.getState.side_effect = lambda device: writes[-1]
    core.setState.side_effect = lambda device, state: writes.append(state)
    delay = Mock()
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep", delay)
    source = LaserSource(core)
    writes[:] = [initial]
    core.setState.reset_mock()
    core.setState.side_effect = None  # Adapter ignores the first write.
    delay.reset_mock()
    with pytest.raises(RuntimeError, match="did not retain"):
        source.set_enabled(enabled)
    core.setState.assert_called_once_with(DEVICE, 8)
    delay.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_connect_keeps_preconnected_laser_state(monkeypatch, tmp_path, enabled):
    from napari_raman_widget.hardware_connection import ResumableConfiguration

    cfg = tmp_path / "rig.cfg"
    cfg.write_text("Property,Core,Initialize,0\nDevice,DigitalIO,NI100X,DigitalIO\n"
                   "Property,DigitalIO,IOChannel,Dev1/port0\nProperty,Core,Initialize,1\n"
                   "ConfigGroup,Channel,BF,DigitalIO,Label,0\n"
                   "ConfigGroup,System,Startup,DigitalIO,Label,1\n")
    loader = ResumableConfiguration(cfg)
    core = Mock(wraps=CMMCorePlus())
    core.loadDevice = Mock()
    core.initializeDevice = Mock()
    core.setProperty = Mock()
    core.getLoadedDevices.return_value = ["Core", DEVICE]
    core.getDeviceType.return_value = 0
    core.getParentLabel.return_value = ""
    core.getProperty.return_value = "Dev1/port0"
    core.getStateLabels.return_value = tuple(map(str, range(256)))
    core.getStateFromLabel.side_effect = lambda device, value: int(value)
    writes = [0]
    core.getState.side_effect = lambda device: writes[-1]
    core.setState.side_effect = lambda device, value: writes.append(value)
    core.waitForDevice = Mock()
    loader.prepare_laser(core)
    delay = Mock()
    monkeypatch.setattr("napari_raman_widget.laser_source.sleep", delay)
    source = LaserSource(core, initially_enabled=False)
    source.set_enabled(enabled)
    before = len(writes)
    delay.reset_mock()
    loader.resume(core, cfg, laser=source)
    bits = 12 if enabled else 0
    assert writes[before:] == [bits | 1]  # Startup changes only the shutter.
    assert list(core.getConfigData("Channel", "BF")) == [(DEVICE, "Label", str(bits))]
    core.initializeDevice.assert_called_once_with(DEVICE)
    core.unloadAllDevices.assert_not_called()
    delay.assert_not_called()
