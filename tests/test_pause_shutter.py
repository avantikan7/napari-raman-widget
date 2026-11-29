from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pymmcore_plus.mda import MDAEngine
from raman_mda_engine import RamanEngine

from napari_raman_widget.pause_shutter import PausableCameraEngine, PausableRamanEngine


@pytest.mark.parametrize("saved_z", [None, 100])
def test_camera_position_offsets_reach_stage(saved_z):
    from threading import RLock
    from useq import MDASequence
    core = MagicMock()
    core.getZPosition.return_value = 100
    core.getFocusDevice.return_value = "Z"
    engine = PausableCameraEngine(core)
    engine.use_hardware_sequencing = False
    engine._pause_lock = RLock()
    engine._paused_channel = None
    engine._closed_shutters = []
    sequence = MDASequence(stage_positions=[dict(z=saved_z)],
                           channels=[dict(config="GFP", z_offset=-5), "BF"],
                           time_plan=dict(loops=2, interval=0))
    for event in engine.event_iterator(sequence):
        engine.setup_event(event)
        assert core.setZPosition.call_args.args == (95 if event.channel.config == "GFP" else 100,)


@pytest.mark.parametrize("during_event", [True, False])
@pytest.mark.parametrize("resume", [True, False])
def test_camera_pause(during_event, resume):
    engine = object.__new__(PausableCameraEngine)
    core = engine._mmc = MagicMock()
    core.getShutterDevice.return_value = "camera"
    core.getShutterOpen.return_value = True
    engine._autoshutter_was_set = True
    with patch.multiple(MDAEngine, setup_sequence=MagicMock(), setup_event=MagicMock(),
                        teardown_event=MagicMock(), teardown_sequence=MagicMock()):
        engine.setup_sequence(None)
        engine.setup_event(None)
        core.mda.is_paused.return_value = during_event
        if during_event:
            engine.on_pause_toggled(True)
            core.setShutterOpen.assert_not_called()
        engine.teardown_event(None)
        if not during_event:
            engine.on_pause_toggled(True)
        core.setShutterOpen.assert_called_once_with("camera", False)
        if resume:
            engine.on_pause_toggled(False)
            engine.setup_event(None)
            core.setShutterOpen.assert_called_with("camera", True)
        engine.teardown_sequence(None)
        if not resume:
            core.setShutterOpen.assert_called_once_with("camera", False)


@pytest.mark.parametrize("laser", ["laser", None])
def test_raman_pause(laser):
    engine = object.__new__(PausableRamanEngine)
    core = engine._mmc = MagicMock()
    engine._rm_channel = "RM"
    engine._raman_shutters = lambda event: ("camera", laser)
    engine._is_raman_event = lambda event: True
    engine._channel_group_for_event = lambda event: "Channel"
    core.getShutterOpen.side_effect = lambda device: device == "laser"
    with patch.multiple(RamanEngine, setup_sequence=MagicMock(), setup_event=MagicMock()):
        engine.setup_sequence(None)
        engine._last_event = SimpleNamespace(keep_shutter_open=True)
        engine.on_pause_toggled(True)
        if laser:
            core.setShutterOpen.assert_called_once_with("laser", False)
        else:
            core.setConfig.assert_called_once_with("Channel", "BF")
        engine.setup_event(engine._last_event)
        if laser:
            core.setShutterOpen.assert_called_with("laser", True)
        else:
            core.setConfig.assert_called_with("Channel", "RM")
