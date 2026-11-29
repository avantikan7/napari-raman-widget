"""Small Qt UI helpers used across the widget."""
from weakref import ref

from qtpy.compat import isalive
from qtpy.QtCore import QEvent, QObject, QTimer
from qtpy.QtWidgets import QAbstractSpinBox, QApplication, QGroupBox, QWidget


class SpinBoxWheelFilter(QObject):
    """Let wheel events over numeric fields scroll their containing panel."""

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Wheel and isinstance(watched, QAbstractSpinBox):
            event.ignore()
            return True
        return False


def defer_napari_notification_focus():
    """Keep napari's notification timers away from widgets being destroyed."""
    from napari._qt import qt_event_loop

    app = QApplication.instance()
    handler = getattr(qt_event_loop, "_focus_changed", None)
    if handler is None or hasattr(app, "_raman_focus_timer"):
        return
    try:
        app.focusChanged.disconnect(handler)
    except (RuntimeError, TypeError):
        return  # This napari version did not install the affected callback.

    # Qt emits focusChanged(old, None) inside QWidget's destructor. In PyQt5,
    # old.window().findChildren(...) can crash while wrapping its dying children.
    # Resolve the surviving windows on the next event-loop turn instead.
    window = app.activeWindow()
    previous = ref(window) if window is not None else None

    def update():
        nonlocal previous
        old = previous() if previous is not None else None
        new = app.activeWindow()
        if old is new:
            return
        previous = ref(new) if new is not None else None
        if old is not None and isalive(old):
            handler(old, None)
        if new is not None:
            handler(None, new)

    timer = QTimer(app)
    timer.setSingleShot(True)
    timer.timeout.connect(update)
    timer.setInterval(0)
    app.focusWindowChanged.connect(timer.start)
    app._raman_focus_timer = timer


def make_collapsible(title: str, expanded: bool = True) -> QGroupBox:
    """A checkable QGroupBox that hides its contents when unchecked."""
    box = QGroupBox(title)
    box.setCheckable(True)
    box.setChecked(expanded)

    def _toggle(checked):
        for child in box.findChildren(QWidget):
            child.setVisible(checked)
    box.toggled.connect(_toggle)

    if not expanded:
        QTimer.singleShot(0, lambda: _toggle(False))

    return box
