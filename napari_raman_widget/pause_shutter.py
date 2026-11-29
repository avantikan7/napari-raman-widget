"""Shutter handling at the MDA runner's pause boundaries."""

from threading import RLock

from pymmcore_plus.mda import MDAEngine
from raman_mda_engine import RamanEngine
from raman_mda_engine.grid_centering import PreserveGridFov


class _PauseShutter:
    def setup_sequence(self, sequence):
        metadata = super().setup_sequence(sequence)
        self._pause_lock = RLock()
        self._event_active = False
        self._last_event = None
        self._closed_shutters = []
        self._paused_channel = None
        return metadata

    def on_pause_toggled(self, paused):
        lock = getattr(self, "_pause_lock", None)
        if lock is None:
            return
        with lock:
            if paused and not self._event_active:
                self._close_for_pause()

    def _pause_devices(self):
        return (self._mmc.getShutterDevice(),)

    def _close_for_pause(self):
        for device in self._pause_devices():
            if device and self._mmc.getShutterOpen(device):
                self._mmc.setShutterOpen(device, False)
                self._closed_shutters.append(device)
        self._mmc.waitForSystem()

    def setup_event(self, event):
        with self._pause_lock:
            self._event_active = True
            if self._paused_channel is not None:
                self._mmc.setConfig(*self._paused_channel)
                self._mmc.waitForSystem()
                self._paused_channel = None
            for device in self._closed_shutters:
                self._mmc.setShutterOpen(device, True)
            if self._closed_shutters:
                self._mmc.waitForSystem()
            self._closed_shutters.clear()
        return super().setup_event(event)

    def teardown_event(self, event):
        super().teardown_event(event)
        with self._pause_lock:
            self._last_event = event
            self._event_active = False
            if self._mmc.mda.is_paused():
                self._close_for_pause()

    def teardown_sequence(self, sequence):
        try:
            if hasattr(self, "_pause_lock"):
                with self._pause_lock:
                    self._event_active = True
                    if self._closed_shutters and self._autoshutter_was_set:
                        self._mmc.setAutoShutter(True)
        finally:
            super().teardown_sequence(sequence)


class PausableCameraEngine(_PauseShutter, PreserveGridFov, MDAEngine):
    def event_iterator(self, events):
        from useq import MDASequence
        from raman_mda_engine.grid_plan import imaging_grid_events
        if isinstance(events, MDASequence):
            initial_z = self._mmc.getZPosition() if self._mmc.getFocusDevice() else None
            events = imaging_grid_events(events, initial_z=initial_z)
        yield from super().event_iterator(events)


class PausableRamanEngine(_PauseShutter, RamanEngine):
    def _pause_devices(self):
        event = self._last_event
        if event is None or not self._is_raman_event(event):
            return super()._pause_devices()
        camera, laser = self._raman_shutters(event)
        if not laser and event.keep_shutter_open and self._paused_channel is None:
            group = self._channel_group_for_event(event)
            self._mmc.setConfig(group, "BF")
            self._mmc.waitForSystem()
            self._paused_channel = (group, self._rm_channel)
        return camera, laser
