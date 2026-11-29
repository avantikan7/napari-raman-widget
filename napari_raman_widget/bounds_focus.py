"""Capture focused stage coordinates from the native absolute-bounds editor."""
from math import isfinite

import numpy as np
from qtpy.QtWidgets import QLabel, QPushButton
from superqt.utils import signals_blocked


def linear_tilt(points):
    """Least-squares plane, flat perpendicular to a line of collinear marks."""
    xyz = np.asarray(points, dtype=float)
    # Center local differences so large stage coordinates do not make two
    # diagonal marks appear to constrain two independent slope directions.
    local = xyz - xyz[0]
    mean = local.mean(axis=0)
    centered = local - mean
    center = xyz[0] + mean
    slopes = np.linalg.lstsq(centered[:, :2], centered[:, 2], rcond=1e-8)[0]
    return dict(degree=1, origin=center[:2].tolist(), scale=[1., 1.],
                coefficients=[float(center[2]), *slopes.tolist()])


class BoundsFocus:
    def __init__(self, panel, owner):
        self.panel = panel
        self.owner = owner
        self.bounds = bounds = panel.grid_plan._core_xy_bounds
        self.points = {}
        self.is_selected = lambda: False
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        bounds._bounds_wdg.layout().addRow(self.summary)
        self.clear_marks_btn = QPushButton("Clear marks")
        self.clear_marks_btn.setToolTip(
            "Clear captured XYZ marks and focus interpolation, and reset all scan bounds to zero."
        )
        self.clear_marks_btn.clicked.connect(self.clear_marks)
        bounds._bounds_wdg.layout().addRow(self.clear_marks_btn)
        # The native mark/visit dispatcher calls _mark only in capture mode.
        bounds._mark = self.mark
        for edge in ("top", "bottom", "left", "right"):
            getattr(bounds, edge).valueChanged.connect(lambda _, name=edge: self.edited(name))
        self.changed()

    def mark(self, top=None, left=None):
        edges = []
        if top is not None:
            edges.append("top" if top else "bottom")
        if left is not None:
            edges.append("left" if left else "right")
        key = "_".join(edges)
        core = self.owner.core
        try:
            x, y = map(float, core.getXYPosition())
            if not all(map(isfinite, (x, y))):
                raise ValueError("invalid XY position")
        except (ValueError, RuntimeError) as error:
            self.owner.status.setText(f"Cannot mark bounds: {error}")
            return
        try:
            if not core.getFocusDevice():
                raise ValueError("no focus stage configured")
            z = float(core.getZPosition())
            if not isfinite(z):
                raise ValueError("invalid focus Z")
            self.points[key] = [x, y, z]
        except (ValueError, RuntimeError) as error:
            self.points.pop(key, None)
            self.owner.status.setText(f"Marked XY without focus: {error}")
        for edge in edges:
            control = getattr(self.bounds, edge)
            with signals_blocked(control):
                control.setValue(y if edge in ("top", "bottom") else x)
        self.bounds._bounds_wdg.valueChanged.emit()
        self.changed()

    def clear_marks(self):
        self.points.clear()
        for edge in ("top", "bottom", "left", "right"):
            control = getattr(self.bounds, edge)
            with signals_blocked(control):
                control.setValue(0)
        self.bounds._bounds_wdg.valueChanged.emit()
        self.changed()

    def edited(self, edge):
        if self.panel._ready:
            self.points = {key: xyz for key, xyz in self.points.items() if edge not in key.split("_")}
            self.changed()

    def changed(self):
        marks = "\n".join(
            f"{name.replace('_', ' ')}: X={point[0]:g}, Y={point[1]:g}, Z={point[2]:g}"
            for name, point in self.points.items()
        )
        self.summary.setText(f"Marked positions (µm):\n{marks}" if marks else "No focus marks")
        self.clear_marks_btn.setEnabled(bool(self.points) or any(
            getattr(self.bounds, edge).value()
            for edge in ("top", "bottom", "left", "right")
        ))
        if self.panel._ready:
            self.panel.valueChanged.emit()

    def surface(self):
        if self.is_selected() and self.points and self.panel.grid_plan.mode().value == "bounds":
            return linear_tilt(list(self.points.values()))
        return None

    def settings(self):
        return dict(enabled=self.is_selected(), points=dict(self.points), surface=self.surface())

    def restore(self, settings):
        settings = settings or {}
        self.points = dict(settings.get("points", {}))
        self.changed()
