"""Explicit focus origin for native imaging grids."""
from math import isfinite

from qtpy.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QPushButton, QWidget
from superqt.utils import signals_blocked
from useq import Position


class GridFocus(QWidget):
    def __init__(self, panel, owner):
        super().__init__()
        self.panel, self.owner = panel, owner
        form = QFormLayout(self)
        self.mode = QComboBox()
        self.mode.addItem("Current stage Z", "current")
        self.mode.addItem("Fixed Z", "fixed")
        self.z = QDoubleSpinBox()
        self.z.setRange(-1e7, 1e7)
        self.z.setDecimals(3)
        self.z.setSuffix(" µm")
        self.z.setKeyboardTracking(False)
        self.capture = QPushButton("Use current Z")
        self.note = QLabel("Current stage Z uses the stage height when the acquisition is prepared. "
                           "Fixed Z uses the entered Focus position for all tiles. "
                           "Interpolate from bounds uses the focused Z values captured when marking bounds; without marks it uses current stage Z. "
                           "Relative Z-stacks use the selected focus as their reference; "
                           "absolute Z-stacks use their specified Z heights instead. "
                           "These controls do not move the stage.")
        self.note.setWordWrap(True)
        form.addRow("Grid focus Z", self.mode)
        form.addRow("Focus position", self.z)
        form.addRow(self.capture)
        form.addRow(self.note)
        self.mode.currentIndexChanged.connect(self.changed)
        self.z.valueChanged.connect(self.changed)
        self.capture.clicked.connect(self.capture_current)
        self.z.setEnabled(False)
        owner.core.events.stagePositionChanged.connect(self.stage_changed)

    def sync_geometry(self, *_):
        grid = getattr(self.panel, "grid_plan", None)
        bounds = grid is not None and grid.mode().value == "bounds"
        selected = self.mode.currentData()
        with signals_blocked(self.mode):
            index = self.mode.findData("bounds")
            if bounds and index < 0:
                self.mode.insertItem(0, "Interpolate from bounds", "bounds")
                selected = "bounds"
            elif not bounds and index >= 0:
                self.mode.removeItem(index)
            index = self.mode.findData(selected)
            self.mode.setCurrentIndex(index if index >= 0 else self.mode.findData("current"))
        self.z.setEnabled(self.mode.currentData() == "fixed")

    def selected_z(self):
        return self.z.value() if self.mode.currentData() == "fixed" else self.current_z()

    def stage_changed(self, device, z):
        if (self.mode.currentData() == "current"
                and device == self.owner.core.getFocusDevice() and isfinite(z)):
            with signals_blocked(self.z):
                self.z.setValue(z)
            self.changed()

    def changed(self, *_):
        self.z.setEnabled(self.mode.currentData() == "fixed")
        if self.panel._ready:
            self.panel.valueChanged.emit()

    def current_z(self):
        if not self.owner.core.getFocusDevice():
            raise ValueError("No focus stage is configured")
        z = float(self.owner.core.getZPosition())
        if not isfinite(z):
            raise ValueError("Focus stage returned an invalid Z position")
        return z

    def capture_current(self):
        try:
            z = self.current_z()
        except (ValueError, RuntimeError) as error:
            self.owner.status.setText(f"Status: cannot read focus Z — {error}")
            return
        self.restore({"mode": "fixed", "z_um": z})
        self.changed()

    def settings(self):
        return {"mode": self.mode.currentData(), "z_um": self.z.value()}

    def restore(self, settings=None):
        self.sync_geometry()
        settings = settings or {}
        index = self.mode.findData(settings.get("mode", "bounds" if self.mode.findData("bounds") >= 0 else "current"))
        with signals_blocked(self.mode), signals_blocked(self.z):
            self.mode.setCurrentIndex(max(0, index))
            self.z.setValue(settings.get("z_um", 0))
        self.z.setEnabled(self.mode.currentData() == "fixed")

    def apply(self, sequence):
        mode = self.mode.currentData()
        if (sequence.grid_plan is None
                or (sequence.z_plan is not None and not sequence.z_plan.is_relative)):
            return sequence
        z = self.selected_z()
        if mode == "current":
            with signals_blocked(self.z):
                self.z.setValue(z)
        # Materialize the origin in the run so later stage movement cannot
        # silently change a reviewed/scheduled acquisition's focus.
        positions = sequence.stage_positions or (Position(),)
        return sequence.replace(stage_positions=[p.replace(z=z) for p in positions])
