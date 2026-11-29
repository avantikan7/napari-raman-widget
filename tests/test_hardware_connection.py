from pathlib import Path
from unittest.mock import Mock, call

import pytest
from pymmcore_plus import CMMCorePlus, DeviceType

from napari_raman_widget.hardware_connection import ResumableConfiguration


@pytest.mark.parametrize("supported", [False, True])
def test_optional_zero_calibration_works_across_core_versions(tmp_path, supported):
    cfg = tmp_path / "calibration.cfg"
    cfg.write_text("PixelSizeAngle_dxdz,60x,0.0\nPixelSizeAngle_dydz,60x,0.0\n"
                   "PixelSizeOptimalZ_Um,60x,0.0\nProperty,Core,AutoShutter,1\n")
    methods = ["setPixelSizedxdz", "setPixelSizedydz", "setPixelSizeOptimalZUm"]
    core = Mock(spec=["waitForSystem", "updateSystemStateCache", "events", "setProperty",
                      "_last_config", *(methods if supported else [])])
    loader = ResumableConfiguration(cfg)
    loader.resume(core, cfg)
    core.setProperty.assert_called_once_with("Core", "AutoShutter", "1")
    assert core._last_config == str(cfg.resolve())
    for name in methods:
        if supported:
            getattr(core, name).assert_called_once_with("60x", 0.0)
    assert loader.position == len(loader.steps)


def test_nonzero_unsupported_calibration_is_not_silently_discarded(tmp_path):
    cfg = tmp_path / "calibration.cfg"
    cfg.write_text("Property,Core,AutoShutter,1\nPixelSizeAngle_dxdz,60x,0.2\n")
    core = Mock(spec=["setProperty", "events", "waitForSystem", "updateSystemStateCache"])
    loader = ResumableConfiguration(cfg)
    with pytest.raises(RuntimeError, match="nonzero correction"):
        loader.resume(core, cfg)
    assert loader.position == 1
    core.setPixelSizedxdz = Mock()
    loader.resume(core, cfg)
    core.setProperty.assert_called_once()
    core.setPixelSizedxdz.assert_called_once_with("60x", 0.2)


def test_native_hamamatsu_failure_resets_sdk_between_unload_and_reload(tmp_path, monkeypatch):
    from napari_raman_widget import hardware_connection

    cfg = tmp_path / "camera.cfg"
    cfg.write_text("Device,Camera,HamamatsuHam,HamamatsuHam_DCAM\nProperty,Core,Initialize,1\n")
    core = Mock()
    core.getLoadedDevices.return_value = ["Camera"]
    core.getParentLabel.return_value = ""
    core.getDeviceLibrary.return_value = "HamamatsuHam"
    core.initializeDevice.side_effect = [RuntimeError("Native module failed to load (6)"), None]
    reset = Mock()
    core.attach_mock(reset, "reset_dcam")
    monkeypatch.setattr(hardware_connection, "_reset_failed_hamamatsu_runtime", reset)
    loader = ResumableConfiguration(cfg)
    progress = Mock()
    loader.on_progress = progress
    with pytest.raises(RuntimeError, match="Native module failed"):
        loader.resume(core, cfg)
    core.reset_mock()
    loader.resume(core, cfg)
    calls = core.mock_calls
    assert calls.index(call.unloadDevice("Camera")) < calls.index(call.reset_dcam(core))
    assert calls.index(call.reset_dcam(core)) < calls.index(call.loadDevice("Camera", "HamamatsuHam", "HamamatsuHam_DCAM"))
    core.unloadAllDevices.assert_not_called()
    progress.assert_any_call("Initializing Camera")


def test_dcam_reset_refuses_to_disrupt_another_hamamatsu(monkeypatch):
    from napari_raman_widget.hardware_connection import _reset_failed_hamamatsu_runtime
    import ctypes

    monkeypatch.setattr("sys.platform", "win32")
    library = Mock()
    monkeypatch.setattr(ctypes, "WinDLL", library, raising=False)
    core = Mock()
    core.getLoadedDevices.return_value = ["Core", "OtherCamera"]
    core.getDeviceLibrary.return_value = "HamamatsuHam"
    with pytest.raises(RuntimeError, match="another Hamamatsu"):
        _reset_failed_hamamatsu_runtime(core)
    library.assert_not_called()


@pytest.mark.parametrize("failed_device", ["Body", "Hamamatsu", "Stage"])
def test_retry_keeps_initialized_devices_and_resumes_remaining(tmp_path, failed_device):
    cfg = tmp_path / "microscope.cfg"
    cfg.write_text("\n".join([
        "Property,Core,Initialize,0",
        "Device,Body,OlympusIX83,Olympus IX83",
        "Device,Hamamatsu,HamamatsuHam,HamamatsuHam_DCAM",
        "Device,Stage,Prior,XYStage",
        "Property,Core,Initialize,1",
        "Property,Core,Camera,Hamamatsu",
        "ConfigGroup,System,Startup,Hamamatsu,Binning,2",
    ]))
    loader = ResumableConfiguration(cfg)
    core = Mock()
    core.getLoadedDevices.return_value = ["Body", "Hamamatsu", "Stage"]
    core.getParentLabel.return_value = ""
    core.getDeviceType.side_effect = lambda label: (
        DeviceType.HubDevice if label == "Body" else DeviceType.CameraDevice
    )
    def initialize(label):
        if label == failed_device:
            raise RuntimeError("powered off")
    core.initializeDevice.side_effect = initialize
    with pytest.raises(RuntimeError, match=f"Initializing {failed_device}"):
        loader.resume(core, cfg)
    completed = set(loader.initialized)
    core.reset_mock()
    core.initializeDevice.side_effect = None
    loader.resume(core, cfg)
    assert core.initializeDevice.call_args_list == [
        call(label) for label in ["Body", "Hamamatsu", "Stage"] if label not in completed
    ]
    core.unloadAllDevices.assert_not_called()
    assert core.loadDevice.call_count == 1
    assert core.loadDevice.call_args.args[0] == failed_device
    core.unloadDevice.assert_called_once_with(failed_device)
    core.setProperty.assert_has_calls([
        call("Core", "Camera", "Hamamatsu"), call("Hamamatsu", "Binning", "2")
    ])
    core.events.systemConfigurationLoaded.emit.assert_called_once_with()


def test_retry_load_and_post_init_commands_without_replay(tmp_path):
    cfg = tmp_path / "microscope.cfg"
    cfg.write_text("Device,Body,DemoCamera,DHub\nDevice,Camera,DemoCamera,DCam\n"
                   "Property,Camera,Binning,2\nProperty,Camera,Exposure,20\n")
    loader = ResumableConfiguration(cfg)
    core = Mock()
    core.loadDevice.side_effect = [None, RuntimeError("adapter unavailable"), None]
    with pytest.raises(RuntimeError, match="adapter unavailable"):
        loader.resume(core, cfg)
    core.setProperty.side_effect = [None, RuntimeError("device unavailable"), None]
    with pytest.raises(RuntimeError, match="device unavailable"):
        loader.resume(core, cfg)
    loader.resume(core, cfg)
    assert core.loadDevice.call_args_list == [call("Body", "DemoCamera", "DHub"),
                                            call("Camera", "DemoCamera", "DCam"),
                                            call("Camera", "DemoCamera", "DCam")]
    assert core.setProperty.call_args_list == [call("Camera", "Binning", "2"),
                                             call("Camera", "Exposure", "20"),
                                             call("Camera", "Exposure", "20")]
    with pytest.raises(ValueError, match="Disconnect"):
        loader.resume(core, tmp_path / "other.cfg")


def test_demo_configuration_matches_native_loader(tmp_path):
    source = Path(__file__).parents[2] / "raman-mda-engine/tests/test-config.cfg"
    cfg = tmp_path / "demo.cfg"
    cfg.write_text(source.read_text() + "\nConfigPixelSize,60x,Camera,Binning,1\n"
                   "PixelSizeAngle_dxdz,60x,0.0\nPixelSizeAngle_dydz,60x,0.0\n"
                   "PixelSizeOptimalZ_Um,60x,0.0\n")
    native, resumed = CMMCorePlus(), CMMCorePlus()
    try:
        native.loadSystemConfiguration(str(cfg))
        ResumableConfiguration(cfg).resume(resumed, cfg)
        assert resumed.systemConfigurationFile() == str(cfg.resolve())
        assert set(resumed.getLoadedDevices()) == set(native.getLoadedDevices())
        for role in ("Camera", "Shutter", "Focus", "XYStage", "AutoFocus"):
            assert getattr(resumed, f"get{role}Device")() == getattr(native, f"get{role}Device")()
        assert list(resumed.getAvailableConfigGroups()) == list(native.getAvailableConfigGroups())
        assert resumed.getChannelGroup() == native.getChannelGroup()
        for group in native.getAvailableConfigGroups():
            for preset in native.getAvailableConfigs(group):
                assert list(resumed.getConfigData(group, preset)) == list(native.getConfigData(group, preset))
        assert list(resumed.getAvailablePixelSizeConfigs()) == list(native.getAvailablePixelSizeConfigs())
        assert resumed.getImageWidth() == native.getImageWidth()
        assert resumed.getImageHeight() == native.getImageHeight()
    finally:
        native.unloadAllDevices()
        resumed.unloadAllDevices()
