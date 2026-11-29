"""Reduce acquired grid spectra to one calibrated intensity per spatial point."""
import re
from pathlib import Path

import numpy as np
from superqt.utils import ensure_main_thread

from raman_mda_engine.grid_plan import GRID_KEY, grid_indices


from raman_mda_engine.scan_timing import timed_method


class RamanGridImage:
    def __init__(self, sequence, shift, collector, *, frame_shape=None, pixel_size=1, output_dir=None):
        self.regions = sequence.metadata[GRID_KEY]["regions"]
        self.galvo = sequence.metadata[GRID_KEY].get("backend") == "galvo"
        self.center_volts = sequence.metadata[GRID_KEY].get("center_volts")
        self.shift = float(shift)
        self.collector = collector
        self.bin = None
        self.actual_shift = None
        self.values = {}
        self.error = None
        self.frame_shape = frame_shape
        self.pixel_size = pixel_size or 1
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.layers = {}
        self._rendered = {}
        self._dirty = {}
        self.viewer = None
        self.status = None
        self._active_key = None

    @ensure_main_thread
    def start(self, viewer, status, sequence):
        """Open the first blank map before the first spectrum arrives."""
        self.viewer, self.status = viewer, status
        self.preview_error = self._save_starting_layers(viewer)
        channel = sequence.metadata.get("raman", {}).get("channel", "RM")
        c = next((i for i, item in enumerate(sequence.channels) if item.config == channel), 0)
        planes = sequence.metadata.get("raman", {}).get("z", [0])
        z = planes[0] if isinstance(planes, (list, tuple)) and planes else 0
        key = (0, 0, z, c)
        self.values.setdefault(key, {})
        self.show(viewer, status, save=False, keys=[key])

    def _save_starting_layers(self, viewer):
        """Save only the preview in the PNG, plus separate source-layer files."""
        if self.output_dir is None:
            return
        errors = []
        try:
            from PIL import Image

            preview_layer = viewer.layers["preview"]
            visibility = [(layer, layer.visible) for layer in viewer.layers]
            try:
                for layer, _ in visibility:
                    layer.visible = layer is preview_layer
                preview = viewer.screenshot(canvas_only=True, flash=False)
            finally:
                for layer, visible in visibility:
                    layer.visible = visible
            Image.fromarray(preview).save(self.output_dir / "scan_preview.png")
        except Exception as error:
            errors.append(f"Could not save scan preview: {error}")
        directory = self.output_dir / "starting_layers"
        extensions = {"image": ".tif", "labels": ".tif", "points": ".csv", "shapes": ".csv"}
        for index, layer in enumerate(viewer.layers, start=1):
            name = re.sub(r"[^\w -]", "_", layer.name)[:80].strip() or "layer"
            path = directory / f"{index:03d}_{name}{extensions.get(layer._type_string, '')}"
            try:
                directory.mkdir(exist_ok=True)
                if not layer.save(str(path)):
                    errors.append(f"No writer saved layer {layer.name}")
            except Exception as error:
                errors.append(f"Could not save layer {layer.name}: {error}")
        return "; ".join(errors)

    @ensure_main_thread
    @timed_method("gui.grid_map_add")
    def add(self, event, spectra):
        """Keep only the selected bin, averaging repeats without retaining spectra."""
        if self.error is not None:
            return
        try:
            spectra = np.atleast_2d(np.asarray(spectra))
            if self.bin is None:
                axis = np.asarray(self.collector.get_wavenumbers(spectra.shape[-1]), dtype=float)
                if axis.ndim != 1 or len(axis) != spectra.shape[-1] or not np.all(np.isfinite(axis)):
                    raise ValueError("No valid Raman-shift calibration is available")
                if not axis.min() <= self.shift <= axis.max():
                    raise ValueError(f"Raman shift {self.shift:g} cm⁻¹ is outside the calibrated range ({axis.min():g}–{axis.max():g})")
                self.bin = int(np.argmin(abs(axis - self.shift)))
                self.actual_shift = float(axis[self.bin])
            p = event.index.get("p", 0)
            for region_index, region in enumerate(self.regions):
                nx, ny = region["x"][2], region["y"][2]
                if p >= nx * ny:
                    p -= nx * ny
                    continue
                order = region.get("order") or {"x": "row_wise_snake", "y": "column_wise_snake"}.get(region.get("snake_axis"), "column_wise")
                row, column = grid_indices(p, ny, nx, order)
                key = (region_index, event.index.get("t", 0), event.index.get("z", 0), event.index.get("c", 0))
                values = np.asarray(spectra[..., self.bin], dtype=float).ravel()
                values = values[np.isfinite(values)]
                points = self.values.setdefault(key, {})
                total, count = points.get((row, column), (0.0, 0))
                points[row, column] = (total + values.sum(), count + len(values))
                self._dirty.setdefault(key, set()).add((row, column))
                if self.viewer is not None:
                    self.show(self.viewer, self.status, save=False, keys=[key])
                break
        except Exception as error:
            # A display failure must not interrupt hardware acquisition or saving.
            self.error = str(error)
            if self.status is not None:
                self.status.setText(f"Status: Raman image unavailable — {error}")

    @ensure_main_thread
    @timed_method("gui.grid_map_render_or_export")
    def show(self, viewer, status, reference_layer=None, *, save=True, keys=None):
        if self.error:
            status.setText(f"Status: MDA completed; Raman image unavailable — {self.error}")
            return
        shape = self.frame_shape
        scale, translate = [self.pixel_size] * 2, [0, 0]
        if "preview" in getattr(viewer, "layers", ()):
            # Use the same canvas footprint throughout the live scan and at
            # completion, including changes to camera calibration or ROI.
            reference_layer = viewer.layers["preview"]
        if reference_layer is not None:
            # RGB's final component axis is not a spatial dimension in napari.
            shape = reference_layer.data.shape[-3:-1] if reference_layer.rgb else reference_layer.data.shape[-2:]
            scale = tuple(reference_layer.scale[-2:])
            translate = tuple(reference_layer.translate[-2:])
        save_errors = []
        reference_scale = np.asarray(scale, dtype=float)
        reference_translate = np.asarray(translate, dtype=float)
        first_display = not self.layers
        selected_keys = list(self.values) if keys is None else keys
        for key in selected_keys:
            region_index, t, z, c = key
            points = self.values[key]
            region = self.regions[region_index]
            nx, ny = region["x"][2], region["y"][2]
            # Fit native samples inside the camera footprint with square cells.
            # Galvo display retains its existing transposed orientation.
            display_shape = np.array((nx, ny) if self.galvo else (ny, nx))
            frame_shape = np.asarray(shape if shape is not None else display_shape)
            cell_size = float(np.min(frame_shape * np.abs(reference_scale) / display_shape))
            scale = np.full(2, cell_size)
            center = reference_translate + (frame_shape - 1) * reference_scale / 2
            translate = center - (display_shape - 1) * scale / 2
            data = self._render_map(key, display_shape)
            shift = self.actual_shift if self.actual_shift is not None else self.shift
            name = f"Raman {shift:g} cm⁻¹ — grid {region_index + 1}, t={t}, z={z}, c={c}"
            layer = self.layers.get(key)
            previous = self.layers.get(self._active_key)
            if layer is not None:
                if not save and previous is not None and previous is not layer:
                    self._inherit_contrast(viewer, layer, previous)
                layer.data = data
                layer.scale = scale
                layer.translate = translate
                layer.name = name
                layer.metadata["raman_shift_cm"] = self.actual_shift
            else:
                layer = viewer.add_image(data, name=name,
                             colormap="inferno", scale=scale, translate=translate,
                             rgb=False, visible=True, interpolation2d="nearest",
                             metadata={"requested_shift_cm": self.shift, "raman_shift_cm": self.actual_shift,
                                       "stage_grid_um": region, "native_grid_shape": (ny, nx),
                                       "display_coordinates": "preview canvas (not camera registration)",
                                       "resampling": "none",
                                       "display_flip_xy": True,
                                       "reduction": "mean of repeated spectra"})
                self._inherit_contrast(viewer, layer, previous)
                if self.galvo:
                    layer.metadata.pop("stage_grid_um", None)
                    layer.metadata.update(galvo_grid_volts=region, center_volts=self.center_volts,
                                          display_coordinates="preview canvas (not camera registration)",
                                          resampling="none", display_flip_xy=False, display_transpose_xy=True)
                self.layers[key] = layer
            if not save and self._active_key != key:
                changed_region = self._active_key is None or self._active_key[0] != key[0]
                if self._active_key in self.layers:
                    self.layers[self._active_key].visible = False
                layer.visible = True
                self._active_key = key
                if not self.galvo and changed_region:
                    self._frame_stage_map(viewer, layer)
            if save and points and self.output_dir is not None:
                stem = f"raman_shift_{self.actual_shift:g}cm-1_grid{region_index + 1}_t{t}_z{z}_c{c}"
                try:
                    export_layer = (self._galvo_export_layer(layer, key) if self.galvo
                                    else self._stage_export_layer(layer, key))
                    self._save_images(export_layer, self.output_dir / stem)
                except Exception as error:
                    save_errors.append(f"{stem}: {error}")
        if first_display and self.values and self.galvo:
            viewer.reset_view()
        elif first_display and self.values and save:
            self._frame_stage_map(viewer, layer)
        if save_errors:
            status.setText("Status: MDA completed; could not save Raman images — " + "; ".join(save_errors))

    @staticmethod
    def _frame_stage_map(viewer, layer):
        """Fit the active map, not the union with local camera/hidden layers.

        Fit only at startup or when entering another region, so incoming
        spectra and time/Z transitions do not undo the user's pan and zoom.
        """
        camera = getattr(viewer, "camera", None)
        if camera is None:
            return
        shape = np.asarray(layer.data.shape[-2:], dtype=float)
        scale = np.asarray(layer.scale[-2:], dtype=float)
        camera.center = tuple(np.asarray(layer.translate[-2:]) + (shape - 1) * scale / 2)
        # Same canvas/world-pixel convention as napari.reset_view, including
        # half a sample cell on each edge and a 5% margin.
        extent = shape * np.abs(scale)
        extent[extent == 0] = 1
        camera.zoom = .95 * float(np.min(np.asarray(viewer._canvas_size) / extent))
        camera.angles = (0, 0, 90)

    @staticmethod
    def _inherit_contrast(viewer, layer, previous):
        """Initialize once, then inherit the user's state on frame transitions."""
        continuous = True if previous is None else previous._keep_auto_contrast
        if previous is not None:
            layer._keep_auto_contrast = False
            layer.contrast_limits_range = tuple(previous.contrast_limits_range)
            layer.contrast_limits = tuple(previous.contrast_limits)
        layer._keep_auto_contrast = continuous
        # napari 0.5's continuous button does not observe this layer attribute.
        # Synchronize it only at initialization/transitions, never per update.
        window = getattr(viewer, "window", None)
        qt_viewer = getattr(window, "_qt_viewer", None)
        controls = getattr(qt_viewer, "controls", None)
        widgets = getattr(controls, "widgets", None)
        control = widgets.get(layer) if isinstance(widgets, dict) else None
        bar = getattr(control, "autoScaleBar", None)
        button = getattr(bar, "_auto_btn", None)
        if button is not None:
            button.setChecked(continuous)

    def _stage_export_layer(self, layer, key):
        """Keep quantitative stage exports independent of preview resizing."""
        from types import SimpleNamespace

        region = self.regions[key[0]]
        ny, nx = region["y"][2], region["x"][2]
        data = np.full((ny, nx), np.nan, dtype=np.float32)
        for (row, col), (total, count) in self.values[key].items():
            if region["y"][1] >= region["y"][0]:
                row = ny - 1 - row
            if region["x"][1] >= region["x"][0]:
                col = nx - 1 - col
            data[row, col] = total / count if count else np.nan
        scale, translate = [], []
        for axis in ("y", "x"):
            start, stop, count = region[axis]
            step = abs(stop - start) / (count - 1) if count > 1 else self.pixel_size
            scale.append(-step)
            translate.append(max(start, stop) if count > 1 else (start + stop) / 2)
        return SimpleNamespace(data=data, scale=scale, translate=translate,
                               contrast_limits=layer.contrast_limits, colormap=layer.colormap,
                               metadata={**layer.metadata, "display_coordinates": "stage Y/X (µm)",
                                         "resampling": "none"})

    def _galvo_export_layer(self, layer, key):
        """Save one quantitative pixel per grid point, with voltage axes."""
        from types import SimpleNamespace

        region = self.regions[key[0]]
        data = np.full((region["y"][2], region["x"][2]), np.nan, dtype=np.float32)
        for (row, col), (total, count) in self.values[key].items():
            data[row, col] = total / count if count else np.nan
        scale = [(region[a][1] - region[a][0]) / (region[a][2] - 1)
                 if region[a][2] > 1 else 1 for a in ("y", "x")]
        translate = [(region[a][0] + region[a][1]) / 2 if region[a][2] == 1 else region[a][0]
                     for a in ("y", "x")]
        return SimpleNamespace(data=data, scale=scale, translate=translate,
                               contrast_limits=layer.contrast_limits, colormap=layer.colormap,
                               metadata={**layer.metadata, "display_coordinates": "galvo voltage Y/X (V)",
                                         "resampling": "none", "display_flip_xy": False,
                                         "display_transpose_xy": False})

    def _render_map(self, key, shape):
        """Update only newly acquired blocks in the frame-sized image."""
        shape = tuple(map(int, shape))
        region = self.regions[key[0]]
        cached = self._rendered.get(key)
        points = self.values[key]
        if cached is None or cached[0].shape != shape:
            data = np.full(shape, np.nan, dtype=np.float32)
            indices = []
            for length, axis in zip(shape, ("x", "y") if self.galvo else ("y", "x")):
                start, stop, count = region[axis]
                index = np.minimum(((np.arange(length) + 0.5) * count / length).astype(int), count - 1)
                if stop < start:
                    index = count - 1 - index
                # Reflect the previous XY-reversed galvo display across its
                # bottom-left/upper-right diagonal: net native-grid transpose.
                # Render directly at the requested camera-sized footprint.
                indices.append(index if self.galvo else index[::-1])
            cached = (data, *indices)
            self._rendered[key] = cached
            changed = points.keys()
        else:
            changed = self._dirty.get(key, ())
        data, rows, columns = cached
        for row, column in changed:
            total, count = points[row, column]
            screen_row, screen_col = (column, row) if self.galvo else (row, column)
            data[np.ix_(rows == screen_row, columns == screen_col)] = total / count if count else np.nan
        self._dirty.pop(key, None)
        return data

    @staticmethod
    def _save_images(layer, path):
        """Save quantitative float pixels plus the displayed colormap as a PNG."""
        import tifffile
        from PIL import Image

        data = np.asarray(layer.data, dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        low, high = map(float, layer.contrast_limits)
        metadata = {**layer.metadata, "axes": "YX",
                    "scale": list(map(float, layer.scale)),
                    "translate": list(map(float, layer.translate)),
                    "contrast_limits": [low, high], "colormap": layer.colormap.name}
        tifffile.imwrite(str(path) + ".tif", data, photometric="minisblack", metadata=metadata)
        finite = np.isfinite(data)
        normalized = np.zeros_like(data)
        if high > low:
            normalized[finite] = np.clip((data[finite] - low) / (high - low), 0, 1)
        rgba = np.asarray(layer.colormap.map(normalized.ravel())).reshape((*data.shape, 4))
        rgba[~finite, 3] = 0
        Image.fromarray(np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)).save(str(path) + "_preview.png")
