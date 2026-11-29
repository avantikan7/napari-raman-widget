"""Imaging tiles and Raman point grids in the shared MDA Grid editor."""
from copy import deepcopy

from qtpy.QtWidgets import QComboBox, QFormLayout, QLabel, QSpinBox, QTabBar, QVBoxLayout, QWidget

from raman_mda_engine.grid_plan import GRID_KEY
from .experiment import METADATA_KEY


class GridModes:
    def __init__(self, panel, owner):
        self.panel = panel
        self.owner = owner
        self.mode = "imaging"
        self.drafts = {}
        self.loaded_grid = None
        from .bounds_focus import BoundsFocus
        self.bounds_focus = BoundsFocus(panel, owner)
        self.imaging = panel.grid_plan.takeWidget()
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.addWidget(QLabel("Grid acquisition type"))
        self.selector = QComboBox()
        self.selector.addItem("Imaging grid — camera fields", "imaging")
        self.selector.addItem("Raman grid — center points", "raman")
        self.selector.addItem("Raman galvo grid — voltage range", "galvo")
        layout.addWidget(self.selector)
        layout.addWidget(self.imaging)
        from .grid_focus import GridFocus
        self.focus = GridFocus(panel, owner)
        layout.addWidget(self.focus)
        self.bounds_focus.is_selected = lambda: self.focus.mode.currentData() == "bounds"
        panel.grid_plan.valueChanged.connect(self.focus.sync_geometry)
        self.focus.sync_geometry()
        self.raman = QWidget()
        self.raman_layout = QVBoxLayout(self.raman)
        self.raman_layout.setContentsMargins(0, 0, 0, 0)
        repeats_form = QFormLayout()
        self.repeats = QSpinBox()
        self.repeats.setRange(owner.mda_repeats_input.minimum(), owner.mda_repeats_input.maximum())
        self.repeats.setValue(owner.mda_repeats_input.value())
        self.repeats.setToolTip("Consecutive spectra at each grid point, independent of MDA time points.")
        self.repeats.valueChanged.connect(owner.mda_repeats_input.setValue)
        owner.mda_repeats_input.valueChanged.connect(self.repeats.setValue)
        repeats_form.addRow("Frames per Raman grid point", self.repeats)
        self.raman_layout.addLayout(repeats_form)
        note = QLabel("Add grids below, then click Run MDA. These are absolute stage grids; "
                      "the Positions list is kept separately and is not repeated for each grid.")
        note.setWordWrap(True)
        self.raman_layout.addWidget(note)
        from .raman_grid_editor import RamanGridEditor
        self.editor = RamanGridEditor(self)
        layout.addWidget(self.raman)
        from .galvo_grid_editor import GalvoGridEditor
        self.galvo = GalvoGridEditor(self)
        layout.addWidget(self.galvo)
        from .attached_grids import AttachedGrids
        self.attached = AttachedGrids(self, layout)
        panel.grid_plan.setWidget(container)
        self.selector.currentIndexChanged.connect(self.change_mode)
        self.refresh()

    def compile_regions(self, metadata):
        meta = metadata[METADATA_KEY]
        enabled = self.panel.tab_wdg.isChecked(self.panel.grid_plan)
        meta["grid_enabled"] = enabled
        meta["attached_grids"] = self.attached.settings()
        meta["galvo_grid_editor"] = self.galvo.settings()
        metadata.pop(GRID_KEY, None)
        meta["targets"] = [r for r in meta["targets"] if not r.get("fixed")]
        regions = getattr(self.owner, "_grid_regions", [])
        meta["attached_raman"] = None
        if regions:
            from useq import MDASequence, Position
            from .experiment import capture_targets
            from cns_control.utils import combine_grid_sequences
            sequence = combine_grid_sequences(region["sequence"] for region in regions)
            records = capture_targets(MDASequence(stage_positions=[Position()]), regions[0]["sources"])
            for record in records:
                record["fixed"] = True
                record["position_ids"] = []
            meta["attached_raman"] = dict(plan=deepcopy(sequence.metadata[GRID_KEY]), targets=records)
        if not enabled:
            meta["targets"] = [r for r in meta["targets"] if not r.get("fixed")]
            return
        if self.mode == "galvo":
            plans = self.attached.saved["galvo"]
            if "galvo" not in self.attached.managed:
                plans = [self.galvo.plan()]
            if plans:
                plan = deepcopy(plans[0])
                plan["regions"] = [deepcopy(r) for p in plans for r in p["regions"]]
                metadata[GRID_KEY] = plan
            meta["targets"] = []
        elif self.mode == "raman":
            meta["targets"] = []
            if regions:
                metadata[GRID_KEY] = deepcopy(meta["attached_raman"]["plan"])
                meta["targets"] = deepcopy(meta["attached_raman"]["targets"])
                meta["extensions"]["raman"].update(batch=False, pre_acq=False)

    def restore_regions(self, sequence):
        attached = sequence.metadata.get(METADATA_KEY, {}).get("attached_raman")
        plan = attached["plan"] if attached else sequence.metadata.get(GRID_KEY)
        if plan and plan.get("backend") == "galvo":
            return
        if not hasattr(self.owner, "_grid_regions"):
            return
        self.loaded_grid = deepcopy(plan)
        if plan is None:
            if self.mode == "raman" or "attached_raman" in sequence.metadata.get(METADATA_KEY, {}):
                self.owner._grid_regions = []
                self.owner._refresh_grid_region_list()
            return
        from useq import MDASequence
        from .experiment import SnapshotSource

        records = attached["targets"] if attached else sequence.metadata.get(METADATA_KEY, {}).get("targets", [])
        sources = [SnapshotSource(record) for record in records]
        shape = next((record["image_shape"] for record in records if record["role"] == "cell"),
                     (self.owner.core.getImageWidth(), self.owner.core.getImageHeight()))
        settings = dict(fov_x=shape[0] / 2, fov_y=shape[1] / 2, dense=True)
        self.owner.grid_dense_check.setChecked(True)
        self.owner._grid_regions = [dict(
            sequence=MDASequence(metadata={GRID_KEY: {"version": 1, "regions": [deepcopy(region)]}}),
            sources=sources, source_settings=settings.copy(),
            tilt_reference_points=None,
            tilt_degree=(region.get("tilt") or {}).get("degree", 1),
            snake_axis=region.get("snake_axis"),
            summary=f"{region['x'][2]} × {region['y'][2]} points; "
                    f"X {region['x'][0]:g}..{region['x'][1]:g}; "
                    f"Y {region['y'][0]:g}..{region['y'][1]:g}",
        ) for region in plan["regions"]]
        self.owner._refresh_grid_region_list()

    def restore(self, sequence):
        metadata = sequence.metadata
        self.attached.restore(metadata.get(METADATA_KEY, {}).get("attached_grids", {}))
        self.mode = ("galvo" if metadata.get(GRID_KEY, {}).get("backend") == "galvo" else "raman" if GRID_KEY in metadata else
                     metadata.get(METADATA_KEY, {}).get("grid_mode", "imaging"))
        if self.mode not in ("imaging", "raman", "galvo"):
            self.mode = "imaging"
        self.galvo.restore(metadata.get(METADATA_KEY, {}).get("galvo_grid_editor"))
        self.focus.restore(metadata.get(METADATA_KEY, {}).get("imaging_grid_focus"))
        self.bounds_focus.restore(metadata.get(METADATA_KEY, {}).get("bounds_focus"))
        self.selector.blockSignals(True)
        self.selector.setCurrentIndex(self.selector.findData(self.mode))
        self.selector.blockSignals(False)
        self.refresh()

    def refresh(self):
        raman = self.mode == "raman"
        self.imaging.setVisible(self.mode != "galvo")
        self.focus.setVisible(self.mode != "galvo")
        self.editor.set_visible(raman)
        self.raman.setVisible(raman)
        self.galvo.setVisible(self.mode == "galvo")
        self.galvo.update_summary()
        index = self.panel.tab_wdg.indexOf(self.panel.grid_plan)
        checkbox = self.panel.tab_wdg.tabBar().tabButton(index, QTabBar.LeftSide)
        checkbox.setVisible(True)
        self.attached.refresh()

    def change_mode(self):
        panel = self.panel
        if not panel._ready:
            return
        controller = getattr(self.owner, "_acquisition_controller", None)
        if controller and controller.busy:
            self.restore(panel.value())
            return
        desired = self.selector.currentData()
        positions_enabled = panel.tab_wdg.isChecked(panel.stage_positions)
        current = panel.value()
        self.drafts[self.mode] = current
        draft = self.drafts.get(desired)
        metadata = deepcopy(current.metadata)
        metadata.pop(GRID_KEY, None)
        meta = metadata.setdefault(METADATA_KEY, {})
        meta["grid_mode"] = desired
        meta["grid_enabled"] = self.panel.tab_wdg.isChecked(self.panel.grid_plan)
        meta["targets"] = []
        meta.pop("imaging_grid_focus", None)
        meta.pop("bounds_focus", None)
        meta.pop("wellplate_plan", None)
        if draft is not None:
            previous = draft.metadata.get(METADATA_KEY, {})
            for key in ("imaging_grid_editor", "imaging_position_list"):
                if key in previous:
                    meta[key] = deepcopy(previous[key])
            if "bounds_focus" in previous:
                meta["bounds_focus"] = deepcopy(previous["bounds_focus"])
            meta["targets"] = deepcopy(previous.get("targets", []))
            if "imaging_grid_focus" in previous:
                meta["imaging_grid_focus"] = deepcopy(previous["imaging_grid_focus"])
            if "raman_grid_editor" in previous:
                meta["raman_grid_editor"] = deepcopy(previous["raman_grid_editor"])
            if "galvo_grid_editor" in previous:
                meta["galvo_grid_editor"] = deepcopy(previous["galvo_grid_editor"])
            if "wellplate_plan" in previous:
                meta["wellplate_plan"] = deepcopy(previous["wellplate_plan"])
        source = draft if draft is not None else current
        source_meta = source.metadata.get(METADATA_KEY, {})
        positions = source_meta.get("grid_position_list", source_meta.get("imaging_position_list", source.stage_positions))
        grid = draft.grid_plan if draft is not None else None
        shutter_axes = tuple("g" if axis == "p" else axis
                             for axis in current.keep_shutter_open_across) if GRID_KEY in current.metadata else current.keep_shutter_open_across
        panel.setValue(current.replace(metadata=metadata, stage_positions=positions,
                                       grid_plan=grid, keep_shutter_open_across=shutter_axes))
        # Loading a sequence checks populated axes; changing grid type should
        # preserve the user's choice to include or exclude Positions.
        panel.tab_wdg.setChecked(panel.stage_positions, positions_enabled)
        panel.tab_wdg.setCurrentWidget(panel.grid_plan)
