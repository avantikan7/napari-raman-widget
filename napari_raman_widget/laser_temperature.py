"""PTC2.5K-CH ACT T MON on Dev1/ai0, with an independent polling thread."""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass


LIMIT_C = 32.0
POLL_SECONDS = 0.25


def temperature_c(voltage):
    """BTU02 10 kohm NTC, beta=3892 K; measured 1 V at 25 C.

    PTC ACT T MON mirrors the sensor voltage (100 uA bias inferred from
    1 V / 10 kohm). Use the datasheet beta equation, not a linear V/C scale.
    EYP-TPA-0780-03000-4006-BTU02-0000, thermistor specifications.
    """
    if not math.isfinite(voltage) or not 0 < voltage < 6:
        raise ValueError("AI0 temperature voltage is invalid (expected 0 < V < 6)")
    inverse_kelvin = 1 / 298.15 + math.log(voltage / 1.0) / 3892.0
    if inverse_kelvin <= 0:
        raise ValueError("AI0 temperature voltage is outside the thermistor range")
    return 1 / inverse_kelvin - 273.15


@dataclass(frozen=True)
class TemperatureReading:
    celsius: float | None = None
    voltage: float | None = None
    timestamp: float = 0
    error: str = "Temperature monitor is not running"
    alarm_id: int = 0
    alarm: str = ""


class LaserTemperatureMonitor:
    def __init__(self):
        self.reading = TemperatureReading()
        self._voltages = deque(maxlen=4)
        self._task = None
        self._thread = None
        self._stop = threading.Event()
        self._fault = False
        self._shutdown_error = ""

    def start(self, shutdown=None):
        import nidaqmx

        self._shutdown = shutdown
        self._task = nidaqmx.Task()
        try:
            self._task.ai_channels.add_ai_voltage_chan(
                "Dev1/ai0", min_val=0, max_val=6,
                terminal_config=nidaqmx.constants.TerminalConfiguration.DIFF,
            )
            self._sample()
            self._thread = threading.Thread(
                target=self._run, name="laser-temperature", daemon=True,
            )
            self._thread.start()
        except Exception:
            self._task.close()
            self._task = None
            raise

    def require_safe(self):
        reading = self.reading
        if reading.error:
            raise RuntimeError(reading.error)
        if time.monotonic() - reading.timestamp > 1.0:
            raise RuntimeError("Laser temperature reading is stale")

    def _sample(self):
        voltage = celsius = None
        error = ""
        try:
            sample = float(self._task.read(timeout=0.2))
            temperature_c(sample)  # Reject an invalid input before it can be averaged away.
            now = time.monotonic()
            while self._voltages and now - self._voltages[0][0] >= 1.0:
                self._voltages.popleft()
            self._voltages.append((now, sample))
            voltage = math.fsum(v for _, v in self._voltages) / len(self._voltages)
            celsius = temperature_c(voltage)
            if celsius > LIMIT_C:
                error = f"Laser temperature {celsius:.2f} °C exceeds {LIMIT_C:g} °C"
        except Exception as exc:
            self._voltages.clear()
            error = f"Laser temperature read failed: {exc}"
        if not error and self._shutdown_error:
            error = "Laser temperature shutdown is pending"
        previous = self.reading
        # Publish the fault before attempting shutdown, so enable requests fail.
        self.reading = TemperatureReading(
            celsius, voltage, time.monotonic(), error,
            previous.alarm_id, previous.alarm,
        )
        shutdown_error = ""
        if error and self._shutdown is not None:
            try:
                # Retry while faulty; never depend on a GUI timer or popup.
                self._shutdown()
            except Exception as exc:
                shutdown_error = f"Laser shutdown could not be confirmed: {exc}"
            if not self._fault or shutdown_error != self._shutdown_error:
                outcome = shutdown_error or "Laser switched off (port0/line2)."
                self.reading = TemperatureReading(
                    celsius, voltage, self.reading.timestamp, error,
                    previous.alarm_id + 1,
                    f"{error}.\n\n{outcome}\n"
                    "The laser will not restart automatically."
                )
        self._fault = bool(error)
        self._shutdown_error = shutdown_error

    def _run(self):
        while not self._stop.wait(POLL_SECONDS):
            self._sample()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                raise RuntimeError("Temperature monitor has not stopped; retry disconnect")
            self._thread = None
        if self._task is not None:
            self._task.close()
            self._task = None
        self.reading = TemperatureReading()
