import sys
from unittest.mock import Mock, call, patch

import pytest

@pytest.mark.parametrize("unload_fails", [False, True])
def test_shutdown_releases_body_after_camera_configuration_failure(unload_fails, monkeypatch, tmp_path):
    from qtpy import QtGui, QtWidgets

    for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
        if not hasattr(QtGui, name):
            monkeypatch.setattr(QtGui, name, getattr(QtWidgets, name), raising=False)
    from napari_raman_widget.widget import HardwareWidget

    core = Mock()
    core.getLoadedDevices.return_value = ["Hamamatsu"]
    core.getParentLabel.return_value = ""
    core.initializeDevice.side_effect = RuntimeError("Hamamatsu failed to initialize")
    cfg = tmp_path / "microscope.cfg"
    cfg.write_text("Device,Hamamatsu,HamamatsuHam,HamamatsuHam_DCAM\nProperty,Core,Initialize,1\n")
    owner = Mock(
        core=None,
        collector=None,
        _pending_collector=None,
        main_window=None,
        _configuration_load_failed=False,
        _configuration_loader=None,
        _connection_steps=set(),
        _connection_attempt=0,
        _acquisition_controller=None,
        _laser_source=None,
        _unified_mda=None,
        _raman_visualization_engine=None,
        _raman_mda_writer=None,
        mda_writer=None,
    )
    owner.cfg_path.text.return_value = str(cfg)
    owner.disconnect.side_effect = lambda: HardwareWidget.disconnect(owner)
    core_class = Mock()
    core_class.instance.return_value = core
    with patch("pymmcore_plus.CMMCorePlus", core_class), patch(
        "cns_control.utils.stop_live_acquisitions"
    ), patch("napari_raman_widget.widget.time.sleep"):
        HardwareWidget.connect(owner)

    assert owner._configuration_load_failed is True, owner.status.setText.call_args
    assert owner.core is core
    assert "Hamamatsu" in owner.status.setText.call_args.args[0]
    core.reset_mock()
    if unload_fails:
        core.unloadAllDevices.side_effect = RuntimeError("body busy")

    with patch("cns_control.utils.stop_live_acquisitions") as stop:
        HardwareWidget._disconnect_on_shutdown(owner)
    stop.assert_not_called()
    core.stopSequenceAcquisition.assert_not_called()
    core.unloadAllDevices.assert_called_once_with()
    if unload_fails:
        assert owner.core is core  # Keep ownership so shutdown can retry.
        assert owner._configuration_load_failed is True
        core.unloadAllDevices.side_effect = None
        HardwareWidget._disconnect_on_shutdown(owner)
    assert owner.core is None
    assert owner._configuration_load_failed is False
    HardwareWidget._disconnect_on_shutdown(owner)
    assert core.unloadAllDevices.call_count == (2 if unload_fails else 1)


def test_connect_retries_camera_then_lightfield_without_reset(monkeypatch, tmp_path):
    from types import ModuleType
    from pymmcore_plus import DeviceType
    from qtpy import QtGui, QtWidgets

    for name in ("QAction", "QActionGroup", "QUndoCommand", "QUndoStack"):
        if not hasattr(QtGui, name):
            monkeypatch.setattr(QtGui, name, getattr(QtWidgets, name), raising=False)
    from napari_raman_widget import widget

    cfg = tmp_path / "microscope.cfg"
    cfg.write_text("Device,Body,OlympusIX83,Olympus IX83\n"
                   "Device,Hamamatsu,HamamatsuHam,HamamatsuHam_DCAM\n"
                   "Property,Core,Initialize,1\n")
    core = Mock()
    core.getLoadedDevices.return_value = ["Body", "Hamamatsu"]
    core.getDeviceType.side_effect = lambda label: (
        DeviceType.HubDevice if label == "Body" else DeviceType.CameraDevice
    )
    core.getParentLabel.return_value = ""
    core.mda.is_running.return_value = False
    core.initializeDevice.side_effect = [None, RuntimeError("camera off"), None]
    core_class = Mock()
    core_class.instance.return_value = core
    monkeypatch.setattr("pymmcore_plus.CMMCorePlus", core_class)
    collector = Mock()
    collector.connect.side_effect = [RuntimeError("LightField off"), None]
    princeton = ModuleType("raman_control.princeton")
    princeton.SpectraCollector = Mock(return_value=collector)
    monkeypatch.setitem(sys.modules, "raman_control.princeton", princeton)
    for name in ("_enable_raman_mda_options", "_configure_z_stage_step",
                 "install_live_preview_channel_lock", "install_lazy_mda_viewer",
                 "ensure_preview_layer", "install_preview_scale_bar"):
        monkeypatch.setattr(widget, name, Mock())
    monkeypatch.setattr(widget.time, "sleep", Mock())
    monkeypatch.setattr("cns_control.utils.stop_live_acquisitions", Mock())
    monkeypatch.setattr("napari_raman_widget.unified_mda.install_unified_mda", Mock())
    laser = Mock()
    monkeypatch.setattr(widget, "LaserSource", laser)
    owner = Mock(core=None, collector=None, _pending_collector=None, daq=None, main_window=None,
                 _configuration_loader=None, _configuration_load_failed=False,
                 _connection_steps=set(), _connection_attempt=0, _acquisition_controller=None,
                 _laser_source=None, transformer=None, _saved_galvo_center=None)
    owner.cfg_path.text.return_value = str(cfg)
    owner.tf_path.text.return_value = ""
    owner.lightfield_config.text.return_value = "experiment.lfe"
    owner._load_vandermonde.return_value = ""
    owner.viewer.window.add_plugin_dock_widget.return_value = (None, Mock())

    widget.HardwareWidget.connect(owner)
    assert owner._configuration_load_failed
    owner.connect_btn.setText.assert_called_with("Retry connection")
    widget.HardwareWidget.connect(owner)
    assert not owner._configuration_load_failed
    assert owner.collector is None
    owner.connect_btn.setEnabled.assert_called_with(True)
    widget.HardwareWidget.connect(owner)
    assert owner.collector is collector
    assert owner.daq is collector.daq
    owner.connect_btn.setEnabled.assert_called_with(False)
    core.unloadAllDevices.assert_called_once_with()
    core.unloadDevice.assert_called_once_with("Hamamatsu")
    assert core.initializeDevice.call_args_list == [
        call("Body"), call("Hamamatsu"), call("Hamamatsu"),
    ]
    assert princeton.SpectraCollector.call_count == 1
    assert collector.connect.call_count == 2
    laser.assert_called_once_with(core, monitor_temperature=True)
    owner.viewer.window.add_plugin_dock_widget.assert_called_once()
    assert core.setConfig.call_count == 2  # Warm-up was not repeated.
