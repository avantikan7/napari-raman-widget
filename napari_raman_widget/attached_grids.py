"""Shared, persistent list of grids attached to the MDA editor."""
from copy import deepcopy

from qtpy.QtWidgets import QLabel, QListWidget, QPushButton, QHBoxLayout, QMessageBox
from useq import MDASequence


class AttachedGrids:
    def __init__(self, modes, layout):
        self.modes = modes
        self.saved = {"imaging": [], "galvo": []}
        self.managed = set()
        layout.addWidget(QLabel("Attached grids — shared across grid modes"))
        self.list = QListWidget()
        self.list.setMaximumHeight(160)
        layout.addWidget(self.list)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QHBoxLayout()
        for title, callback in (("Add current grid", self.add),
                                ("Remove selected grid", self.remove),
                                ("Clear attached grids", self.clear)):
            button = QPushButton(title)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.rows = []

    def busy(self):
        controller = getattr(self.modes.owner, "_acquisition_controller", None)
        return bool(controller and controller.busy)

    def add(self):
        if self.busy():
            return
        try:
            self._add()
        except (ValueError, RuntimeError, OverflowError) as error:
            QMessageBox.warning(self.modes.panel, "Cannot add grid", str(error))

    def _add(self):
        modes = self.modes
        if modes.mode == "raman":
            count = len(getattr(modes.owner, "_grid_regions", []))
            modes.editor.add()
            if len(getattr(modes.owner, "_grid_regions", [])) == count:
                return
        elif modes.mode == "galvo":
            from raman_mda_engine.grid_plan import validate_grid
            plan = modes.galvo.plan()
            validate_grid(plan)
            self.saved["galvo"].append(deepcopy(plan))
            self.managed.add("galvo")
        else:
            # Capture the actual focus/origin along with the native tile plan.
            modes.panel.tab_wdg.setChecked(modes.panel.grid_plan, True)
            self.capturing = True
            try:
                sequence = modes.panel.value()
            finally:
                self.capturing = False
            grid = sequence.grid_plan
            if (grid is None or grid.fov_width is None or grid.fov_height is None
                    or grid.fov_width <= 0 or grid.fov_height <= 0):
                raise ValueError(
                    "Cannot attach an imaging grid without a camera field size. "
                    "Check the camera image dimensions and set a positive Pixel size "
                    "in the Grid tab (or select a valid Vandermonde calibration)."
                )
            self.saved["imaging"].append(dict(
                grid=grid.model_dump(mode="json"),
                bounds_focus=deepcopy(modes.bounds_focus.settings()),
                positions=[p.model_dump(mode="json") for p in sequence.stage_positions]))
            self.managed.add("imaging")
        modes.panel.tab_wdg.setChecked(modes.panel.grid_plan, True)
        self.changed()

    def remove(self):
        if self.busy():
            return
        row = self.list.currentRow()
        if not 0 <= row < len(self.rows):
            return
        mode, index = self.rows[row]
        if mode == "raman":
            self.modes.owner._grid_regions.pop(index)
            self.modes.owner._refresh_grid_region_list()
        else:
            self.saved[mode].pop(index)
        self.changed()

    def clear(self):
        if self.busy():
            return
        self.saved = {"imaging": [], "galvo": []}
        self.managed = {"imaging", "galvo"}
        if hasattr(self.modes.owner, "_grid_regions"):
            self.modes.owner._grid_regions.clear()
            self.modes.owner._refresh_grid_region_list()
        self.changed()

    def changed(self):
        self.refresh()
        self.modes.panel.valueChanged.emit()

    def refresh(self):
        selected = self.list.currentRow()
        self.list.clear()
        self.rows = []
        enabled = self.modes.panel.tab_wdg.isChecked(self.modes.panel.grid_plan)
        for mode in ("imaging", "raman", "galvo"):
            entries = (getattr(self.modes.owner, "_grid_regions", []) if mode == "raman"
                       else self.saved[mode])
            for index, entry in enumerate(entries):
                status = "will run" if enabled and mode == self.modes.mode else "inactive"
                if mode == "raman":
                    detail = entry["summary"]
                elif mode == "galvo":
                    r = entry["regions"][0]
                    detail = f"{r['x'][2]} × {r['y'][2]} points (V)"
                else:
                    grid = MDASequence(grid_plan=entry["grid"]).grid_plan
                    if (grid.fov_width is None or grid.fov_height is None
                            or grid.fov_width <= 0 or grid.fov_height <= 0):
                        status = "needs camera field size"
                        detail = "Remove and re-add after setting the grid pixel size and camera dimensions"
                    else:
                        detail = f"{grid.num_positions():,} camera fields; {len(entry['positions']) or 1} origin(s)"
                self.list.addItem(f"{mode.title()} {index + 1} — {status}: {detail}")
                self.rows.append((mode, index))
        self.list.setCurrentRow(min(selected, len(self.rows) - 1))
        implicit = self.modes.mode in self.saved and self.modes.mode not in self.managed
        self.note.setText("Grid scanning disabled; attached grids are retained." if not enabled else
            "The current editor grid will run. Add it to keep it in the shared list." if implicit else
            "Only grids of the selected acquisition type will run. Switch type to use its grids.")

    def settings(self):
        return dict(saved=deepcopy(self.saved), managed=sorted(self.managed))

    def restore(self, settings):
        self.saved = deepcopy(settings.get("saved", {"imaging": [], "galvo": []}))
        self.managed = set(settings.get("managed", []))

    def apply_imaging(self, sequence):
        if (self.modes.mode != "imaging" or "imaging" not in self.managed
                or getattr(self, "capturing", False)
                or not self.modes.panel.tab_wdg.isChecked(self.modes.panel.grid_plan)):
            return sequence
        from useq import Position
        order = list(sequence.axis_order)
        requested_order = "".join(order)
        if "p" not in order:
            order.insert(order.index("g") if "g" in order else 0, "p")
        split = order.index("p") + 1
        outer_order, inner_order = order[:split], order[split:]
        # useq expands a complete position subsequence inside each parent
        # event. Axes after p must therefore live in that subsequence, or a
        # parent channel loop will run before the grid regardless of gc/cg.
        positions = []
        for entry in self.saved["imaging"]:
            grid = MDASequence(grid_plan=entry["grid"]).grid_plan
            for data in entry["positions"] or [{}]:
                position = Position.model_validate(data)
                nested = position.sequence or MDASequence()
                metadata = deepcopy(nested.metadata)
                metadata.setdefault("confocal_control", {})["bounds_focus"] = entry.get("bounds_focus", {})
                updates = dict(grid_plan=grid, metadata=metadata, axis_order=inner_order)
                for axis, field in (("c", "channels"), ("z", "z_plan"), ("t", "time_plan")):
                    if axis in inner_order:
                        updates[field] = getattr(nested, field) or getattr(sequence, field)
                positions.append(position.replace(sequence=nested.replace(**updates)))
        metadata = deepcopy(sequence.metadata)
        metadata.setdefault("confocal_control", {})["imaging_axis_order"] = requested_order
        return sequence.replace(grid_plan=None, stage_positions=positions,
                                axis_order=outer_order if positions else order, metadata=metadata)
