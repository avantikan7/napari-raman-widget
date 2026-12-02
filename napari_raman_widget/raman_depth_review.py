"""Offline review of a single-point Raman Z scan with its camera images."""
from pathlib import Path

import h5py
import numpy as np
import tifffile
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                            QPushButton, QSlider, QVBoxLayout, QWidget, QSpinBox)
from .large_dataset_viewing import AcquisitionIndex, ImageKey

BANDS = (1003, 1265, 1300, 1440, 1655, 1742)


class DepthReview(QDialog):
    def __init__(self, folder, parent=None, *, position=None, time=None, target_dir=None):
        super().__init__(parent)
        self.setStyleSheet('QDialog { background: #171a20; } QLabel, QSpinBox { color: #edf1f7; background: #20252d; }')
        folder = Path(folder)
        self.index = AcquisitionIndex.build(folder)
        self.keys = sorted(self.index.raman_files)
        if position is not None:
            self.keys = [k for k in self.keys if k.p==position and k.t==time]
        if not self.keys or len({(k.t, k.p) for k in self.keys}) != 1:
            raise ValueError("Choose a single-position, single-time-point depth scan.")
        channels = self.index.image_channel_names
        gfp = next((i for i, name in enumerate(channels) if 'gfp' in name.lower() or 'bodipy' in name.lower()), None)
        if gfp is None:
            raise ValueError(f"No named GFP/BODIPY camera channel in {channels}")
        self.images = []
        spectra, depths = [], []
        with h5py.File(folder / 'raman.h5') as handle:
            axis = handle['axes/wavenumber_cm_inverse'][:]
            order = np.argsort(axis)
            self.axis = axis[order]
            for key in self.keys:
                ref = self.index.raman_files[key]
                event = handle['raman/events'][ref.event]
                if int(event['spectra_count']) != 1:
                    raise ValueError("This review expects one spectrum per Z plane.")
                spectra.append(handle['raman/spectra'][int(event['spectra_start'])][order])
                depths.append(float(event['stage_xyz_um'][2]))
                self.images.append(ImageKey(key.t, key.p, gfp, key.z))
        self.spectra = np.asarray(spectra)
        self.depths = depths
        self.heights = []
        for band in BANDS:
            offset = self.axis - band
            center = abs(offset) <= 7
            left = (offset >= -28) & (offset <= -14)
            right = (offset >= 14) & (offset <= 28)
            if not all(np.any(window) for window in (left, center, right)):
                self.heights.append(np.full(len(self.keys), np.nan))
                continue
            a = self.spectra[:, left].mean(1)
            b = self.spectra[:, right].mean(1)
            frac = (offset[center] - offset[left].mean()) / (offset[right].mean() - offset[left].mean())
            self.heights.append((self.spectra[:, center] - a[:, None] - (b-a)[:, None]*frac).max(1))
        # Prefer the reviewed measurements when this run has one matching QC table.
        tables = list(folder.glob('mask*_QC_*/by_z.csv'))
        if len(tables) == 1 and target_dir is None:
            import csv
            with tables[0].open(newline='', encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            if (len(rows) == len(self.keys)
                    and all(int(row['z_index']) == key.z
                            and np.isclose(float(row['stage_z_um']), depth, rtol=0, atol=.001)
                            for row, key, depth in zip(rows, self.keys, depths))):
                self.heights = [np.array([float(row[f'{band}_local_height_counts']) for row in rows])
                                for band in BANDS]
        self.setWindowTitle(f"Raman depth review — {folder.name}")
        self.resize(1160, 760)
        body = QHBoxLayout(self)
        fig = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(fig)
        body.addWidget(self.canvas, 1)
        axes = fig.subplots(2, 2, gridspec_kw={'width_ratios':[1, 1.65]})
        fig.set_facecolor('#171a20')
        for ax in axes.flat:
            ax.set_facecolor('#20252d')
            ax.tick_params(colors='#d9dfe8')
            ax.xaxis.label.set_color('#edf1f7')
            ax.yaxis.label.set_color('#edf1f7')
            ax.title.set_color('#edf1f7')
            for spine in ax.spines.values():
                spine.set_color('#747e8f')
            ax.set_prop_cycle(color=['#70bcff','#ffa966','#72d696','#ff8289','#cda4ff','#f2d474'])
        self.image_ax, self.spec = axes[0]
        reference, self.bands = axes[1]
        for panel in (reference, self.image_ax):
            panel.set_axis_off()
        refdir = folder / 'depth_review_reference'
        if target_dir is not None:
            import json
            meta=json.loads((target_dir/"target.json").read_text(encoding="utf8"))
            with np.load(target_dir/"reference.npz",allow_pickle=False) as data:
                ref={name:data[name] for name in data.files}
            reference.imshow(ref["gfp"],cmap="gray",vmin=np.percentile(ref["gfp"],2),vmax=np.percentile(ref["gfp"],99.7))
            for name,color in (("cell","cyan"),("mask","magenta")):
                if ref[name].any(): reference.contour(ref[name],levels=[0.5],colors=color,linewidths=1)
            reference.set_title(f"Targeting GFP ? Z {meta['best_z_index']}\nCell {meta['cell_id']} ? LD mask {meta['mask_id']}",fontsize=9)
            self.setWindowTitle(f"{folder.name} ? cell {meta['cell_id']} ? LD mask {meta['mask_id']}")
        elif (refdir / 'gfp.tif').exists():
            img = tifffile.imread(refdir / 'gfp.tif')
            mask = tifffile.imread(refdir / 'mask.tif') > 0
            ys, xs = np.where(mask)
            reference.imshow(img, cmap='gray', vmin=np.percentile(img,2), vmax=np.percentile(img,99.7))
            reference.contour(mask, levels=[0.5], colors='magenta', linewidths=1.5)
            reference.set_xlim(xs.mean()-50, xs.mean()+50)
            reference.set_ylim(ys.mean()+50, ys.mean()-50)
            reference.set_title((refdir / 'caption.txt').read_text().strip(), fontsize=10)
        else:
            reference.set_title('No saved target reference')
        self.inspector = None
        self.membrane_ax = None
        membrane_file = refdir / 'membrane_reference.json'
        if target_dir is None and membrane_file.exists():
            import json
            info = json.loads(membrane_file.read_text())
            self.membrane_source = Path(info['source'])
            with tifffile.TiffFile(self.membrane_source) as tf:
                from xml.etree import ElementTree
                pixels = ElementTree.fromstring(tf.ome_metadata).find('.//{*}Pixels')
                names = [c.get('Name') for c in pixels.findall('{*}Channel')]
                self.membrane_channel = names.index(info['channel'])
                self.membrane_channels = len(names)
                if tf.series[0].axes != 'ZCYX':
                    raise ValueError('Expected a ZCYX membrane reference.')
            self.membrane_pages = {round(p['stage_z_um'], 3): p['z'] for p in info['planes']}
            dy, dx = info['shift_yx_px']
            grid = reference.get_subplotspec().subgridspec(1, 2)
            reference.set_subplotspec(grid[0])
            self.membrane_ax = fig.add_subplot(grid[1])
            self.membrane_ax.set_axis_off()
            self.membrane_ax.title.set_color('#edf1f7')
            reference.set_title('Mask 95 · pre-Raman GFP', fontsize=9)
            self.membrane_ax.set_xlim(np.asarray(reference.get_xlim()) - dx)
            self.membrane_ax.set_ylim(np.asarray(reference.get_ylim()) - dy)
            self.membrane_artist = None
            if all((refdir / f).is_file() for f in ('ld95_planes.tif','cell44_projected.tif')):
                from .mask_inspector import MaskInspector
                self.inspector = MaskInspector(refdir,self)
                self.gfp_channel = names.index('GFP')
                self.membrane_ax.set_xlim(auto=True)
                self.membrane_ax.set_ylim(auto=True)
        self.spec.set(xlabel='Raman shift (cm⁻¹)', ylabel='Counts', xlim=(900,1800))
        self.line, = self.spec.plot(self.axis,self.spectra[0],color='#f1f4fa', lw=1)
        for band, values in zip(BANDS,self.heights):
            curve, = self.bands.plot(depths,values,label=str(band))
            self.spec.axvline(band,color=curve.get_color(),alpha=.65,lw=1)
        self.bands.set(xlabel='Stage Z (µm)',ylabel='Local peak height (counts)')
        self.bands.legend(ncol=3,fontsize=8,facecolor='#20252d',edgecolor='#747e8f',labelcolor='#edf1f7')
        self.marker = self.bands.axvline(depths[0],color='#f1f4fa',ls='--')
        controls=QVBoxLayout()
        body.addLayout(controls)
        controls.addWidget(QLabel('Paired GFP + Raman'))
        if target_dir is not None:
            from .target_review import set_t0
            t0=QPushButton("Use this droplet as T0")
            t0.clicked.connect(lambda: set_t0(parent,self,folder,target_dir,meta,ref))
            controls.addWidget(t0)
        self.depth_label = QLabel()
        controls.addWidget(self.depth_label)
        self.spin=QSpinBox()
        self.spin.setRange(0,len(self.keys)-1)
        controls.addWidget(self.spin)
        if self.inspector is not None:
            mask_button = QPushButton('Show target masks')
            mask_button.clicked.connect(self.inspector.show)
            controls.addWidget(mask_button)
        for caption, step in [('Previous Z', -1), ('Next Z', 1)]:
            btn = QPushButton(caption)
            btn.clicked.connect(lambda checked=False, delta=step: self.spin.setValue(self.spin.value()+delta))
            controls.addWidget(btn)
        self.slider=QSlider(Qt.Vertical)
        self.slider.setRange(0,len(self.keys)-1)
        controls.addWidget(self.slider)
        self.spin.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.spin.setValue)
        self.spin.valueChanged.connect(self.draw_plane)
        self.artist=None
        self.draw_plane(0)
        from .depth_layout import attach_layout_button, restore_layout
        attach_layout_button(self, controls, folder)
        restore_layout(self, folder)

    def draw_plane(self,i):
        self.depth_label.setText(f'Plane {i+1} of {len(self.keys)} · {self.depths[i]:.2f} µm')
        if self.membrane_ax is not None:
            z = self.membrane_pages.get(round(self.depths[i], 3))
            if z is None:
                if self.membrane_artist is not None:
                    self.membrane_artist.set_visible(False)
                self.membrane_ax.set_title('No matching membrane Z', fontsize=9)
            else:
                with tifffile.TiffFile(self.membrane_source) as tf:
                    membrane = tf.series[0].pages[z*self.membrane_channels+self.membrane_channel].asarray()
                    if self.inspector is not None:
                        gfp = tf.series[0].pages[z*self.membrane_channels+self.gfp_channel].asarray()
                        membrane = self.inspector.update_image(gfp,membrane,z)
                if self.membrane_artist is None:
                    self.membrane_artist = self.membrane_ax.imshow(membrane, cmap='gray',
                        vmin=np.percentile(membrane, 2), vmax=np.percentile(membrane, 99.8))
                else:
                    self.membrane_artist.set_data(membrane)
                    self.membrane_artist.set_visible(True)
                self.membrane_ax.set_title(f'CellMask Orange · Z {z}\nOriginal FOV 2', fontsize=9)
        if self.inspector is not None and z is not None:
            self.membrane_ax.set_title(f'GFP + CellMask Orange\nOriginal FOV 2 · Z {z}', fontsize=9)
        img=self.index.load_image(self.images[i])
        if self.artist is None:
            self.artist=self.image_ax.imshow(img,cmap='gray',vmin=np.percentile(img,2),vmax=np.percentile(img,99.7))
        else:
            self.artist.set_data(img)
        self.image_ax.set_title(f'Paired GFP · Z index {self.keys[i].z}')
        self.line.set_ydata(self.spectra[i])
        self.spec.relim()
        self.spec.autoscale_view(scalex=False)
        self.spec.set_title(f'Raman · stage Z {self.depths[i]:.2f} µm')
        self.marker.set_xdata([self.depths[i]]*2)
        self.canvas.draw_idle()


def add_depth_button(owner, layout):
    button=QPushButton('Open saved Raman depth review…')
    layout.addRow(button)
    def open_review():
        writer=getattr(owner,'mda_writer',None)
        if writer is not None and not getattr(writer,'closed',True):
            owner.status.setText('Finish or stop the active MDA before offline viewing.')
            return
        initial=getattr(writer,'path',None) or owner.mda_dir_input.text()
        folder=QFileDialog.getExistingDirectory(owner,'Choose saved Raman run',str(initial))
        if folder:
            try:
                window=DepthReview(folder,owner)
                window.setAttribute(Qt.WA_DeleteOnClose)
                window.show()
            except Exception as exc:
                QMessageBox.warning(owner,'Raman depth review',str(exc))
    button.clicked.connect(open_review)

