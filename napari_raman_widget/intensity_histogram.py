"""Raw intensities for the current napari image slice."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from napari.layers import Image
from matplotlib.ticker import MaxNLocator, EngFormatter
from qtpy.QtCore import QTimer, Qt
from qtpy.QtWidgets import QComboBox, QLabel, QVBoxLayout, QWidget, QPushButton, QHBoxLayout, QDockWidget


class IntensityHistogram(QWidget):
    def __init__(self, viewer, owner=None):
        super().__init__()
        self.viewer = viewer
        self.layer = None
        self.source = QComboBox()
        self.source.setToolTip("Follow the selected image, or pin a source image while reviewing masks.")
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.value = QLabel("Move over the image")
        figure = Figure(figsize=(2.4, 1.1), dpi=90, facecolor="#272930")
        self.plot = figure.add_axes([.09, .27, .84, .65], facecolor="#272930")
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setMinimumSize(125, 85)
        self.canvas.setMaximumHeight(130)
        layout = QVBoxLayout(self)
        for widget in (self.source, self.info, self.value, self.canvas):
            layout.addWidget(widget)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.draw_plane)
        self.timer.timeout.connect(self.update_slider_readouts)
        self.source.currentIndexChanged.connect(self.choose)
        viewer.layers.events.inserted.connect(self.refresh_sources)
        viewer.layers.events.removed.connect(self.refresh_sources)
        viewer.layers.selection.events.active.connect(self.choose)
        viewer.dims.events.current_step.connect(self.schedule)
        viewer.dims.events.order.connect(self.schedule)
        viewer.dims.events.ndisplay.connect(self.schedule)
        viewer.mouse_move_callbacks.append(self.hover)
        self.add_sampling_controls()
        self.style_chart(owner)
        self.refresh_sources()

    def style_chart(self, owner):
        self.owner = owner
        self.setMinimumWidth(350)
        self.canvas.setMinimumSize(330, 195)
        self.canvas.setMaximumHeight(340)
        self.canvas.figure.set_facecolor("#232831")
        self.plot.set_position([.18, .25, .77, .68])
        self.value.setStyleSheet("background:#182029; color:#ffffff; font-size:13px; font-weight:600; padding:4px")
        self.info.setStyleSheet("color:#d2dbe4; font-size:12px")
        if owner is not None:
            owner.fixed_ld_cutoff.valueChanged.connect(lambda _value: self.schedule())
            owner.fixed_ld_method.currentIndexChanged.connect(lambda _index: self.schedule())

    def refresh_sources(self, *_):
        pinned = self.source.currentData()
        self.source.blockSignals(True)
        self.source.clear()
        self.source.addItem("Follow selected image")
        for layer in self.viewer.layers:
            if isinstance(layer, Image) and not layer.rgb and not layer.multiscale:
                self.source.addItem(layer.name, layer)
                if layer is pinned:
                    self.source.setCurrentIndex(self.source.count()-1)
        self.source.blockSignals(False)
        self.choose()

    def choose(self, *_):
        images = [self.source.itemData(i) for i in range(1, self.source.count())]
        layer = self.source.currentData()
        if layer is None:
            active = self.viewer.layers.selection.active
            if active in images:
                layer = active
            elif self.layer in images:
                layer = self.layer
            elif images:
                layer = images[-1]
        if layer is not self.layer:
            if self.layer is not None:
                self.layer.events.data.disconnect(self.schedule)
            self.layer = layer
            if layer is not None:
                layer.events.data.connect(self.schedule)
        self.schedule()

    def schedule(self, *_):
        if not self.timer.isActive():
            self.timer.start()

    def draw_plane(self):
        ax = self.plot
        ax.clear()
        self.marker = self.scope = self.cutoff = None
        ax.set_facecolor("#1b2028")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#37404c", linewidth=.6)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(colors="#d2dbe4", labelsize=9, length=0, pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.yaxis.set_major_formatter(EngFormatter(places=0, sep=""))
        ax.set_xlabel("Pixel intensity (raw)", color="#e4ebf0", fontsize=10)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position('top')
        ax.set_position([.18, .09, .77, .63])
        ax.set_ylabel("Number of pixels", color="#e4ebf0", fontsize=10)
        self.value.setText("Move over the image")
        layer = self.layer
        self.info.setText("Select a grayscale image")
        if layer is not None and self.viewer.dims.ndisplay == 2:
            self.align_saved_stack(layer)
            dims = self.viewer.dims
            offset = dims.ndim-layer.ndim
            shown = {i-offset for i in dims.displayed if i >= offset}
            idx = np.rint(layer.world_to_data(dims.point[-layer.ndim:])).astype(int)
            if len(shown)==2 and all(0 <= v < layer.data.shape[i] for i,v in enumerate(idx) if i not in shown):
                key = tuple(slice(None) if i in shown else v for i,v in enumerate(idx))
                plane = np.asarray(layer.data[key])
                vals = plane[np.isfinite(plane)]
                title, channel = self.plane_info(layer, idx)
                self.info.setText(f"{title}  |  {plane.dtype}")
                self.scope = (layer, tuple((i,int(v)) for i,v in enumerate(idx) if i not in shown))
                if vals.size:
                    counts, edges = np.histogram(vals, bins=128)
                    ax.stairs(counts, edges, fill=True, color="#409dab", alpha=.75)
                    ax.stairs(counts, edges, color="#8ee4de", linewidth=1.3)
                    owner = self.owner
                    if owner is not None and owner.fixed_ld_method.currentData() == "manual":
                        if channel and channel.upper() == "GFP":
                            cutoff = owner.fixed_ld_cutoff.value()
                            self.cutoff = cutoff
                            if edges[0] <= cutoff <= edges[-1]:
                                ax.axvline(cutoff, color="#ffd36b", linestyle="--", linewidth=1.5)
                                ax.set_title(f"GFP cutoff  {cutoff:g}", loc="right", color="#ffd36b", fontsize=9)
                    ax.set_xlim(edges[0], edges[-1])
                    self.marker = ax.axvline(edges[0], color="white", linewidth=1.1, visible=False)
        elif layer is not None:
            self.info.setText("Switch to 2D slice view")
        self.refresh_pins()
        self.canvas.draw_idle()

    sample_tips = {
        "Core": "Click inside the dimmer droplet to pin the intensity you want to retain.",
        "Gap": "Click between two droplets to pin the intensity you want the cutoff to exclude.",
        "Background": "Click nearby droplet-free background to pin its intensity as a reference.",
    }

    def add_sampling_controls(self):
        self.samples = {}
        self.headers = {}
        self.marker = None
        self.cutoff = None
        self.scope = None
        self.armed = None
        row = QHBoxLayout()
        self.buttons = {}
        for name in ("Core", "Gap", "Background"):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setToolTip(self.sample_tips[name])
            button.clicked.connect(lambda checked, n=name: self.arm(n if checked else None))
            row.addWidget(button)
            self.buttons[name] = button
        self.layout().insertLayout(self.layout().indexOf(self.canvas), row)
        self.viewer.mouse_drag_callbacks.append(self.pin)

    def arm(self, name):
        self.armed = name
        if name and self.layer is not None:
            self.viewer.layers.selection.active = self.layer
            self.layer.mode = "pan_zoom"
        for n, button in self.buttons.items():
            button.setChecked(n == name)

    def image_axes(self, layer):
        import tifffile
        from xml.etree import ElementTree
        path = layer.source.path
        if path and path not in self.headers:
            try:
                with tifffile.TiffFile(path) as tif:
                    series = tif.series[0]
                    pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
                    names = [ch.get("Name") for ch in pixels.findall("{*}Channel")]
                    self.headers[path] = (series.axes.lower(), series.shape, names)
            except (OSError, TypeError, ValueError, AttributeError, ElementTree.ParseError):
                self.headers[path] = ("", (), [])
        axes, shape, names = self.headers.get(path, ("", (), []))
        if layer.metadata.get("lipiddrop_display_axes") == "czyx" and axes == "zcyx":
            axes, shape = "czyx", (shape[1], shape[0], *shape[2:])
        if tuple(layer.data.shape) != tuple(shape):
            axes = ""
        return axes, shape, names

    def align_saved_stack(self, layer):
        axes, _, _ = self.image_axes(layer)
        if axes != "zcyx" or layer.ndim != 4:
            return
        if not np.allclose(layer.affine.affine_matrix, np.eye(5)) or not np.allclose(layer.rotate, np.eye(4)) or np.any(layer.shear):
            return
        dims = self.viewer.dims
        z, channel = dims.current_step[-4:-2]
        order = (1, 0, 2, 3)
        scale = np.asarray(layer.scale)[list(order)]
        translate = np.asarray(layer.translate)[list(order)]
        layer.metadata["lipiddrop_display_axes"] = "czyx"
        layer.data = layer.data.transpose(order)
        layer.scale = scale
        layer.translate = translate
        dims.set_current_step((dims.ndim-4, dims.ndim-3), (channel, z))
        previous = dict(self.samples)
        self.samples.clear()
        for (source, indices), readings in previous.items():
            if source is layer:
                indices = tuple(sorted((1-axis if axis in (0,1) else axis, value) for axis,value in indices))
                readings = {name: ((idx[1], idx[0], *idx[2:]), value) for name,(idx,value) in readings.items()}
            self.samples[(source, indices)] = readings

    def plane_info(self, layer, idx):
        import tifffile
        from xml.etree import ElementTree
        from .fixed_cell import STACK
        axes, shape, names = self.image_axes(layer)
        channel = None
        title = layer.name
        if "c" in axes:
            c = idx[axes.index("c")]
            if 0 <= c < len(names):
                channel = names[c]
                title = channel or f"Channel {c}"
        if layer.name == STACK:
            axes, title, channel = "zyx", "GFP/BODIPY", "GFP"
        elif channel == "GFP" and self.owner and layer is self.owner._fixed.get("source_layer") and c == self.owner._fixed.get("source_context", {}).get("c"):
            title = "GFP/BODIPY"
        if "z" in axes:
            i = axes.index("z")
            title += f"  |  Z {idx[i]+1} of {layer.data.shape[i]}"
        return title, channel

    def update_slider_readouts(self):
        """Describe each viewer axis using the source stack's coordinates."""
        widgets = self.viewer.window._qt_viewer.dims.slider_widgets
        dims = self.viewer.dims
        captions = [[] for _ in widgets]
        layer = self.layer
        if layer is not None:
            axes, shape, names = self.image_axes(layer)
            if tuple(shape) == tuple(layer.data.shape):
                coords = np.rint(layer.world_to_data(dims.point[-layer.ndim:])).astype(int)
                for i, axis in enumerate(axes):
                    row = dims.ndim - layer.ndim + i
                    if axis not in "zct" or not 0 <= row < len(widgets):
                        continue
                    index = coords[i]
                    label = {"z": "Z", "c": "Channel", "t": "Time"}[axis]
                    if 0 <= index < shape[i]:
                        label += f" {index + 1} of {shape[i]}"
                        if axis == "c" and index < len(names) and names[index]:
                            label += f" ({names[index]})"
                    else:
                        label += " outside source"
                    captions[row].append(label)
        from .fixed_cell import STACK
        if STACK in self.viewer.layers:
            stack = self.viewer.layers[STACK]
            if stack.ndim == 3 and len(widgets) >= 3:
                index = round(stack.world_to_data(dims.point[-3:])[0])
                if 0 <= index < stack.data.shape[0] and not any(t.startswith("Z ") for t in captions[-3]):
                    captions[-3].append(f"LD stack Z {index + 1} of {stack.data.shape[0]}")
        for widget, parts in zip(widgets, captions):
            label = getattr(widget, "_ld_readout", None)
            if label is None and parts:
                label = QLabel(widget)
                widget.layout().insertWidget(0, label)
                widget._ld_readout = label
            if label is not None:
                label.setText("  |  ".join(parts))
                label.setVisible(bool(parts))

    def pin(self, viewer, event):
        if self.armed is None or getattr(event, "button", None) != 1:
            return
        self.draw_plane()
        sample = self.read_pixel(viewer, event)
        if sample is None or self.scope is None:
            return
        idx, value = sample
        self.samples.setdefault(self.scope, {})[self.armed] = (idx, value)
        self.arm(None)
        self.refresh_pins()

    def refresh_pins(self):
        for name, button in self.buttons.items():
            sample = self.samples.get(self.scope, {}).get(name)
            button.setText(f"{name}  {sample[1]:g}" if sample else name)
            if sample:
                idx, value = sample
                button.setToolTip(f"X {idx[-1]}, Y {idx[-2]} | {value:g}. Click to replace.")

    def read_pixel(self, viewer, event):
        layer = self.layer
        if layer is None or viewer.dims.ndisplay != 2:
            return None
        idx = tuple(np.rint(layer.world_to_data(event.position[-layer.ndim:])).astype(int))
        if all(0 <= v < size for v,size in zip(idx,layer.data.shape)):
            return idx, np.asarray(layer.data[idx]).item()

    def hover(self, viewer, event):
        sample = self.read_pixel(viewer, event)
        if sample is None:
            self.value.setText("Outside image")
        else:
            idx, value = sample
            comparison = ""
            if self.cutoff is not None:
                relation = "above" if value > self.cutoff else "below" if value < self.cutoff else "equal to"
                comparison = f"  |  {relation} cutoff {self.cutoff:,g}"
            self.value.setText(f"Pixel intensity: {value:g}{comparison}\nX {idx[-1]}   Y {idx[-2]}")
        if self.marker is not None:
            self.marker.set_visible(sample is not None)
            if sample is not None:
                self.marker.set_xdata([value, value])
            self.canvas.draw_idle()


def install_histogram(viewer, owner=None):
    panel = IntensityHistogram(viewer, owner)
    dock = viewer.window.add_dock_widget(panel, name="Pixel intensity", area="left", add_vertical_stretch=False)
    window = viewer.window._qt_window
    for controls in window.findChildren(QDockWidget):
        if controls.windowTitle().casefold() == 'layer controls':
            window.tabifyDockWidget(controls, dock)
            dock.raise_()
            break
    viewer.window._qt_window.resizeDocks([dock], [395], Qt.Horizontal)
    return panel
