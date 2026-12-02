# run_napari.py
"""Entry point: launches napari with the CNS Raman widget docked on the right."""

import os
import sys
from pathlib import Path

# Make the LipidDrop workspace components import from this checked-out workspace
# even when the app is launched directly with pythonw.exe (without a .bat file).
WORKSPACE = Path(__file__).resolve().parents[1]
for component in (
    WORKSPACE / "napari-raman-widget",
    WORKSPACE / "raman-control",
    WORKSPACE / "raman-mda-engine",
    WORKSPACE / "cns-control" / "src",
):
    path = str(component)
    if path not in sys.path:
        sys.path.insert(0, path)

APP_ID = "avantikan7.LipidDropImaging.Adipocyte"
LAUNCHER_PATH = WORKSPACE / "LipidDropImaging-next.exe"
if not LAUNCHER_PATH.exists():
    LAUNCHER_PATH = WORKSPACE / "LipidDropImaging.exe"

if sys.platform == "win32":
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)

# The Windows desktop launcher has no console. Give napari and its readers
# writable streams before they install progress and notification handlers.
if sys.stdout is None or sys.stderr is None:
    log_dir = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LipidDrop" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stream = (log_dir / "desktop.log").open("a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream

from napari_raman_widget.logging_config import configure_pymmcore_process_log

# This must run before importing napari or the hardware widget: either may
# eventually import pymmcore-plus, whose rotating log path is fixed at import.
configure_pymmcore_process_log()

import napari

from napari_raman_widget import HardwareWidget


def _apply_windows_native_icon(qt_window, icon_path: Path) -> None:
    """Force the native HWND to use the LipidDrop icon on the Windows taskbar."""
    if sys.platform != "win32":
        return

    import ctypes

    user32 = ctypes.windll.user32
    IMAGE_ICON = 1
    LR_LOADFROMFILE = 0x0010
    WM_SETICON = 0x0080
    ICON_SMALL = 0
    ICON_BIG = 1

    hwnd = int(qt_window.winId())
    big = user32.LoadImageW(
        None, str(icon_path), IMAGE_ICON, 32, 32, LR_LOADFROMFILE
    )
    small = user32.LoadImageW(
        None, str(icon_path), IMAGE_ICON, 16, 16, LR_LOADFROMFILE
    )
    if big:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, big)
    if small:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, small)

    # Keep handles alive for the life of the window/process.
    qt_window._lipiddrop_icon_handles = (big, small)


def _apply_windows_shell_identity(qt_window, icon_path: Path) -> None:
    """Advertise LipidDrop's taskbar identity and relaunch icon to Explorer."""
    if sys.platform != "win32":
        return

    try:
        import pythoncom
        from win32com.propsys import propsys, pscon

        store = propsys.SHGetPropertyStoreForWindow(
            int(qt_window.winId()), propsys.IID_IPropertyStore
        )
        if LAUNCHER_PATH.exists():
            launch_command = f'"{LAUNCHER_PATH.resolve()}"'
            icon_resource = f"{LAUNCHER_PATH.resolve()},0"
        else:
            launch_command = (
                f'"{Path(sys.executable).resolve()}" '
                f'"{Path(__file__).resolve()}"'
            )
            icon_resource = f"{Path(icon_path).resolve()},0"
        # Microsoft recommends setting relaunch metadata before the AppUserModelID.
        store.SetValue(
            pscon.PKEY_AppUserModel_RelaunchCommand,
            propsys.PROPVARIANTType(launch_command, pythoncom.VT_BSTR),
        )
        store.SetValue(
            pscon.PKEY_AppUserModel_RelaunchIconResource,
            propsys.PROPVARIANTType(icon_resource, pythoncom.VT_BSTR),
        )
        store.SetValue(
            pscon.PKEY_AppUserModel_ID,
            propsys.PROPVARIANTType(APP_ID, pythoncom.VT_BSTR),
        )
        store.Commit()
        qt_window._lipiddrop_shell_identity = (
            APP_ID,
            launch_command,
            icon_resource,
        )
    except Exception as error:
        # The custom Qt/native icon still applies if Windows property APIs fail.
        print(f"[LipidDrop taskbar identity] {error}")


if __name__ == "__main__":
    viewer = napari.Viewer()
    viewer.axes.visible = False  # napari-micromanager axes crash workaround

    from qtpy.QtCore import QTimer
    from qtpy.QtGui import QIcon
    from qtpy.QtWidgets import QApplication

    assets = WORKSPACE / "assets"
    icon_path = (
        assets / "lipid-adipocyte-taskbar.ico"
        if sys.platform == "win32"
        else assets / "lipid-adipocyte-taskbar.png"
    )
    icon = QIcon(str(icon_path))

    app = QApplication.instance()
    app.setApplicationName("LipidDrop Imaging")
    app.setApplicationDisplayName("LipidDrop Imaging")
    app.setWindowIcon(icon)

    qt_window = viewer.window._qt_window
    qt_window.setWindowTitle("LipidDrop Imaging")
    qt_window.setWindowIcon(icon)

    widget = HardwareWidget(viewer)
    raman_dock = viewer.window.add_dock_widget(
        widget,
        name="Raman",
        area="right",
        allowed_areas=("right",),
        add_vertical_stretch=False,
    )
    from napari_raman_widget.workflow_docks import tabify_workflow_docks

    # Use real dock tabs, not floating workflow windows. The hardware widget is
    # the anchor; Fixed-cell and Live lipolysis are tabified beside it.
    tabify_workflow_docks(widget, raman_dock)

    # Napari/Qt may update the native window during startup, so apply the native
    # taskbar icon once now and once again after the event loop begins.
    _apply_windows_native_icon(qt_window, icon_path)
    _apply_windows_shell_identity(qt_window, icon_path)
    QTimer.singleShot(
        0,
        lambda: (
            _apply_windows_native_icon(qt_window, icon_path),
            _apply_windows_shell_identity(qt_window, icon_path),
        ),
    )

    from napari_raman_widget.intensity_histogram import install_histogram
    install_histogram(viewer, widget)
    QTimer.singleShot(0, widget.connect)
    napari.run()

