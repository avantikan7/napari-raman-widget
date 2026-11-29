"""Sequence the source and seed enables on Micro-Manager's shared digital port."""

import threading
from time import sleep

DEVICE = "DigitalIO"
MASK = 1 << 2
SEED_MASK = 1 << 3
SWITCH_DELAY_SECONDS = 2.0
SHUTTER_MASK = 1 << 0


def set_laser_shutter(core, open_):
    """Write line 0 without applying a channel preset or moving the ND filter."""
    port = core.getProperty(DEVICE, "IOChannel")
    if port.strip("/").lower() != "dev1/port0":
        raise ValueError(f"{DEVICE} controls {port}, expected Dev1/port0")
    state = core.getState(DEVICE)
    desired = state | SHUTTER_MASK if open_ else state & ~SHUTTER_MASK
    core.setState(DEVICE, desired)
    core.waitForDevice(DEVICE)
    if core.getState(DEVICE) != desired:
        raise RuntimeError("DigitalIO did not retain the requested shutter state")


def _with_source(state, enabled):
    mask = MASK | SEED_MASK
    return state | mask if enabled else state & ~mask


class LaserSource:
    def __init__(self, core, *, monitor_temperature=False, initially_enabled=True):
        self.core = core
        self._lock = threading.RLock()
        self._enabled = False
        self.temperature_monitor = None
        port = core.getProperty(DEVICE, "IOChannel")
        if port.strip("/").lower() != "dev1/port0":
            raise ValueError(f"{DEVICE} controls {port}, expected Dev1/port0")
        self.labels = core.getStateLabels(DEVICE)
        # The NI adapter rebuilds its task when OutputChannel is assigned.
        # On this fixed-port rig, reselecting it during BF cleanup can drop
        # the enable line even when the BF preset contains the correct bit.
        ports = [
            (preset, value)
            for preset in core.getAvailableConfigs("Channel")
            for device, prop, value in core.getConfigData("Channel", preset)
            if device == DEVICE and prop == "OutputChannel"
        ]
        self._removed_ports = []
        try:
            if all(value.strip("/").lower() == "dev1/port0" for _, value in ports):
                for preset, value in ports:
                    core.deleteConfig("Channel", preset, DEVICE, "OutputChannel")
                    self._removed_ports.append((preset, value))
            self.set_enabled(False)
            if monitor_temperature:
                from .laser_temperature import LaserTemperatureMonitor

                self.temperature_monitor = LaserTemperatureMonitor()
                self.temperature_monitor.start(lambda: self.set_enabled(False))
            if initially_enabled and (self.temperature_monitor is None or (
                not self.temperature_monitor.reading.error
                and not self.temperature_monitor.reading.alarm_id
            )):
                self.set_enabled(True)
        except Exception:
            if self.temperature_monitor is not None:
                self.temperature_monitor.close()
            self._restore_port_settings()
            raise

    def _restore_port_settings(self):
        for preset, value in self._removed_ports:
            self.core.defineConfig("Channel", preset, DEVICE, "OutputChannel", value)
        self._removed_ports.clear()

    def set_enabled(self, enabled):
        with self._lock:
            self._set_enabled(enabled)

    @property
    def enabled(self):
        return self._enabled

    def _write_source(self, enabled):
        core = self.core
        state = core.getState(DEVICE)
        if state == _with_source(state, enabled):
            return
        masks = (SEED_MASK, MASK) if enabled else (MASK, SEED_MASK)
        for index, mask in enumerate(masks):
            if index:
                sleep(SWITCH_DELAY_SECONDS)
                if enabled and self.temperature_monitor is not None:
                    self.temperature_monitor.require_safe()
            # Other shared-port outputs may change during the delay.
            state = core.getState(DEVICE)
            desired = state | mask if enabled else state & ~mask
            core.setState(DEVICE, desired)
            core.waitForDevice(DEVICE)
            if bool(core.getState(DEVICE) & mask) != bool(enabled):
                raise RuntimeError("DigitalIO did not retain the requested laser enable state")

    def _set_enabled(self, enabled):
        if enabled and self.temperature_monitor is not None:
            self.temperature_monitor.require_safe()
        core = self.core
        if not enabled:
            # Latch off before any fallible operation; MDA cleanup must not
            # re-enable the source even if a port/preset update fails.
            self._enabled = False
        current = core.getState(DEVICE)
        if not enabled:
            self._write_source(False)
        changes = []
        # Channel presets write the entire port when applied, including in MDA.
        for preset in core.getAvailableConfigs("Channel"):
            for device, prop, value in core.getConfigData("Channel", preset):
                if device != DEVICE or prop not in ("State", "Label"):
                    continue
                state = core.getStateFromLabel(DEVICE, value) if prop == "Label" else int(value)
                target = _with_source(state, enabled)
                if state != target:
                    new_value = self.labels[target] if prop == "Label" else str(target)
                    changes.append((preset, prop, value, new_value))

        applied = []
        try:
            for preset, prop, old, new in changes:
                core.defineConfig("Channel", preset, DEVICE, prop, new)
                applied.append((preset, prop, old))
            if enabled:
                self._write_source(True)
        except Exception:
            if not enabled:
                # Keep all successful off writes; retry remaining presets on
                # the next temperature poll. Never roll back to laser-on.
                raise
            self._enabled = False
            if core.getState(DEVICE) != current:
                self._write_source(False)
            for preset, prop, old in reversed(applied):
                core.defineConfig("Channel", preset, DEVICE, prop, old)
            raise
        self._enabled = enabled

    def apply_port_setting(self, prop, value):
        """Apply startup shutter/filter bits while preserving the live laser outputs."""
        with self._lock:
            state = self.core.getStateFromLabel(DEVICE, value) if prop == "Label" else int(value)
            live = self.core.getState(DEVICE)
            laser_bits = MASK | SEED_MASK
            target = (state & ~laser_bits) | (live & laser_bits)
            if target != live:
                self.core.setState(DEVICE, target)
                self.core.waitForDevice(DEVICE)

    def restore_after_mda(self):
        """Reassert the user's selection after all engine cleanup writes."""
        with self._lock:
            if self._enabled and self.temperature_monitor is not None:
                try:
                    self.temperature_monitor.require_safe()
                except RuntimeError:
                    self._set_enabled(False)
                    return
            try:
                self._write_source(self._enabled)
            except Exception:
                self._enabled = False
                self._write_source(False)
                raise

    def close(self):
        self.set_enabled(False)
        if self.temperature_monitor is not None:
            self.temperature_monitor.close()
        self._restore_port_settings()
