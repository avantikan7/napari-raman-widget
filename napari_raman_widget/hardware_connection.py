"""Checkpointed Micro-Manager configuration loading for hardware retries."""

from pathlib import Path


def _reset_failed_hamamatsu_runtime(core):
    """Release DCAM's failed initialization before rediscovering powered-on cameras.

    unloadDevice alone need not uninitialize the vendor runtime after Initialize
    failed. Never reset this process-wide SDK while another Hamamatsu is loaded.
    """
    import ctypes
    import sys

    if sys.platform != "win32":
        return
    for label in core.getLoadedDevices():
        if label != "Core" and core.getDeviceLibrary(label).startswith("Hamamatsu"):
            raise RuntimeError("Cannot reset DCAM while another Hamamatsu device is loaded")
    dcam = ctypes.WinDLL("dcamapi.dll")
    uninit = dcam.dcamapi_uninit
    uninit.argtypes = []
    uninit.restype = ctypes.c_int32
    # An already-uninitialized SDK can return an error; the subsequent adapter
    # initialization is the authoritative result of rediscovery.
    uninit()


# Parse the complete file before touching hardware. Never silently drop a command.
_COMMANDS = {
    "Device": ("loadDevice", (str, str, str)),
    "Property": ("setProperty", (str, str, str)),
    "Parent": ("setParentLabel", (str, str)),
    "Delay": ("setDeviceDelayMs", (str, float)),
    "FocusDirection": ("setFocusDirection", (str, int)),
    "Label": ("defineStateLabel", (str, int, str)),
    "ConfigPixelSize": ("definePixelSizeConfig", (str, str, str, str)),
    "PixelSize_um": ("setPixelSizeUm", (str, float)),
    "PixelSizeAngle_dxdz": ("setPixelSizedxdz", (str, float)),
    "PixelSizeAngle_dydz": ("setPixelSizedydz", (str, float)),
    "PixelSizeOptimalZ_Um": ("setPixelSizeOptimalZUm", (str, float)),
}

# These optional calibration fields were added after the MMCore bundled with
# pymmcore-plus 0.13.4. Zero means no correction; nonzero values must not be lost.
_OPTIONAL_ZERO_CALIBRATION = {
    "setPixelSizedxdz", "setPixelSizedydz", "setPixelSizeOptimalZUm",
}


class ResumableConfiguration:
    """Retain each successful command and device initialization until disconnect.

    A retry uses the original file snapshot, so edits cannot silently invalidate
    already initialized devices. Changing configurations requires disconnecting.
    """

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.steps = []
        self.position = 0
        self.initialized = set()
        self.initialization_order = None
        self.recovery = []
        self.roles_assigned = set()
        self.notified = False
        self.on_progress = None
        self.startup = []
        for number, raw in enumerate(self.path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            command, *args = line.split(",")
            try:
                method, values = self._parse(command, args)
            except Exception as error:
                raise ValueError(f"Configuration line {number}: {line}: {error}") from error
            self.steps.append((f"line {number}: {line}", method, values))
            if command == "ConfigGroup" and args[:2] == ["System", "Startup"]:
                self.startup.append(tuple(args[2:]) if len(args) == 5 else (*args[2:], ""))
        # Native loading applies System/Startup after reading the file. Checkpoint
        # its individual settings too, rather than repeating successful moves.
        self.steps.extend([
            ("wait for devices", "waitForSystem", ()),
            ("refresh device state", "updateSystemStateCache", ()),
        ])
        self.steps.extend((f"startup: {device}.{prop}", "setProperty", (device, prop, value))
                          for device, prop, value in self.startup)
        self.steps.extend([
            ("wait for startup", "waitForSystem", ()),
            ("refresh startup state", "updateSystemStateCache", ()),
        ])

    def prepare_laser(self, core):
        """Load DigitalIO and its channel settings once, before the full connection."""
        from .laser_source import DEVICE

        retained = []
        preinit = True
        loaded = False
        try:
            for step in self.steps:
                _, method, args = step
                if method == "unloadAllDevices":
                    continue  # A later bulk reset would drop the active laser.
                if method == "_initialize":
                    if not loaded:
                        raise ValueError("Configuration has no DigitalIO device")
                    core.initializeDevice(DEVICE)
                    preinit = False
                device_setup = (method == "loadDevice" or preinit and method == "setProperty"
                                or method == "defineStateLabel")
                channel_setting = (method == "defineConfig" and args[0] == "Channel"
                                   and args[2] == DEVICE)
                channel_group = method == "defineConfigGroup" and args == ("Channel",)
                if (device_setup and args[0] == DEVICE) or channel_setting or channel_group:
                    getattr(core, method)(*args)
                    if method == "loadDevice":
                        loaded = True
                else:
                    retained.append(step)
            if preinit:
                raise ValueError("Configuration has no device initialization step")
        except Exception:
            if loaded:
                core.unloadDevice(DEVICE)
            raise
        self.initialized.add(DEVICE)
        self.steps = retained

    @staticmethod
    def _parse(command, args):
        if command == "Property" and args[:2] == ["Core", "Initialize"]:
            if args == ["Core", "Initialize", "0"]:
                return "unloadAllDevices", ()
            if args == ["Core", "Initialize", "1"]:
                return "_initialize", ()
            raise ValueError("Invalid Core Initialize value")
        if command == "ConfigGroup":
            if len(args) == 1:
                return "defineConfigGroup", tuple(args)
            if len(args) == 4:
                args = [*args, ""]
            if len(args) == 5:
                return "defineConfig", tuple(args)
            raise ValueError("Invalid configuration preset")
        if command == "PixelSizeAffine":
            if len(args) != 7:
                raise ValueError("Expected preset and six affine values")
            return "setPixelSizeAffine", (args[0], [float(v) for v in args[1:]])
        if command == "Property" and len(args) == 2:
            args = [*args, ""]
        if command not in _COMMANDS:
            raise ValueError(f"Unsupported configuration command {command!r}")
        method, converters = _COMMANDS[command]
        if len(args) != len(converters):
            raise ValueError(f"Expected {len(converters)} arguments")
        return method, tuple(convert(value) for convert, value in zip(converters, args))

    def _initialize(self, core):
        from pymmcore_plus import DeviceType

        if self.initialization_order is None:
            devices = [label for label in core.getLoadedDevices() if label != "Core"]
            # Ports and hubs must be ready before the devices using them.
            priority = {DeviceType.SerialDevice: 0, DeviceType.HubDevice: 1}
            devices.sort(key=lambda label: priority.get(core.getDeviceType(label), 2))
            ordered = []
            visiting = set()

            def add(label):
                if label in ordered:
                    return
                if label in visiting:
                    raise ValueError(f"Circular device dependency: {label}")
                visiting.add(label)
                parent = core.getParentLabel(label)
                if parent in devices:
                    add(parent)
                ordered.append(label)
                visiting.remove(label)

            for label in devices:
                add(label)
            self.initialization_order = ordered
        for label in self.initialization_order:
            if label not in self.initialized:
                # Recreate only the adapter that failed. SDKs may retain a failed
                # initialization handle until Shutdown/unloadDevice is called.
                while self.recovery:
                    method, args = self.recovery[0]
                    if self.on_progress:
                        self.on_progress(f"Retrying {label}: {method}")
                    if method == "_reset_hamamatsu":
                        _reset_failed_hamamatsu_runtime(core)
                    else:
                        getattr(core, method)(*args)
                    self.recovery.pop(0)
                try:
                    if self.on_progress:
                        self.on_progress(f"Initializing {label}")
                    core.initializeDevice(label)
                except Exception as error:
                    self.recovery = [("unloadDevice", (label,))]
                    if ("Native module failed to load" in str(error)
                            and core.getDeviceLibrary(label) == "HamamatsuHam"):
                        self.recovery.append(("_reset_hamamatsu", ()))
                    self.recovery.extend(
                        (method, args) for _, method, args in self.steps[:self.position]
                        if method in {"loadDevice", "setProperty", "setParentLabel"}
                        and args[0] == label
                    )
                    raise RuntimeError(f"Initializing {label}: {error}") from error
                self.initialized.add(label)
        # initializeDevice does not assign the default roles that bulk
        # initialization assigns. Explicit roles later in the file override these.
        roles = {DeviceType.CameraDevice: "Camera", DeviceType.ShutterDevice: "Shutter",
                 DeviceType.XYStageDevice: "XYStage", DeviceType.AutoFocusDevice: "AutoFocus",
                 DeviceType.SLMDevice: "SLM", DeviceType.GalvoDevice: "Galvo"}
        for label in core.getLoadedDevices():
            role = roles.get(core.getDeviceType(label))
            if role and label not in self.roles_assigned:
                getattr(core, f"set{role}Device")(label)
                self.roles_assigned.add(label)

    def resume(self, core, path, laser=None):
        if Path(path).expanduser().resolve() != self.path:
            raise ValueError("Disconnect before choosing a different microscope configuration")
        while self.position < len(self.steps):
            description, method, args = self.steps[self.position]
            try:
                if self.on_progress:
                    self.on_progress(description)
                if method == "_initialize":
                    self._initialize(core)
                elif (laser is not None and method == "setProperty"
                      and args[0] == "DigitalIO" and args[1] in ("Label", "State")):
                    laser.apply_port_setting(*args[1:])
                elif method in _OPTIONAL_ZERO_CALIBRATION and not hasattr(core, method):
                    if args[1] != 0:
                        raise RuntimeError(
                            f"This Micro-Manager version does not support {method} "
                            f"with nonzero correction {args[1]}; update Micro-Manager "
                            "to apply this calibration"
                        )
                else:
                    getattr(core, method)(*args)
            except Exception as error:
                raise RuntimeError(f"{description}: {error}") from error
            self.position += 1
        # Match CMMCorePlus's configuration bookkeeping and loaded notification.
        if not self.notified:
            if hasattr(core, "_last_config"):
                core._last_config = str(self.path)
            else:
                core._last_sys_config = str(self.path)
            core.events.systemConfigurationLoaded.emit()
            self.notified = True
