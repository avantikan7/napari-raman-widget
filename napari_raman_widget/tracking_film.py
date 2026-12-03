"""Image-backed review for fixed recovery tests and live time series."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import tifffile
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtWidgets import (QDialog, QVBoxLayout, QPushButton, QSpinBox, QLabel,
                            QFileDialog, QInputDialog, QMessageBox)
from skimage.registration import phase_cross_correlation

from .dry_run import _projection
from .ld_time_metrics import match, measure


def observations(stack, linked, objects, base, mapping, shift):
    records = {}
    for key, baseline in base.items():
        status, ident = mapping[key]
        obj = objects.get(ident)
        y, x = np.rint(np.array([baseline['y'], baseline['x']]) - shift).astype(int)
        cy, cx = (obj['y'], obj['x']) if obj else (y, x)
        sy, sx = stack.shape[-2:]
        cy, cx = np.clip([cy, cx], [0, 0], [sy-1, sx-1])
        top, left = max(0, cy-35), max(0, cx-35)
        roi = np.s_[:, top:min(sy, cy+36), left:min(sx, cx+36)]
        labels = linked[roi].copy()
        local = {int(i): objects[int(i)] for i in np.unique(labels) if i in objects}
        records[key] = dict(gfp=stack[roi].copy(), labels=labels, objects=local,
                            status=status, ident=ident, initial=baseline['area_px'],
                            predicted=(x-left, y-top), origin=(left, top),
                            z= obj['area_z'] if obj else baseline['area_z'])
    return records


def replay(root, limit):
    folder = root/'five_droplet_review'
    with (folder/'five_baseline_masks.csv').open() as f:
        seeds = [r for r in csv.DictReader(f) if r['stack']=='A']
    frames = {}
    for p, name in enumerate('ABC'):
        path = root/'images'/f'images_p{p:03d}.ome.tiff'
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0]
            channels = [n.get('Name','').lower() for n in ET.fromstring(tf.ome_metadata).findall('.//{*}Image')[0].findall('./{*}Pixels/{*}Channel')]
            if series.axes != 'ZCYX' or channels.count('gfp') != 1:
                raise ValueError(f'Expected a GFP channel in a ZCYX acquisition at {path}')
            stack = series.asarray()[:,channels.index('gfp')]
        raw = tifffile.imread(folder/f'raw_labels_{name}.tif')
        if raw.shape != stack.shape:
            raise ValueError(f'GFP and masks differ in stack {name}')
        linked, objects = measure(stack,raw)
        proj = _projection(stack)
        if p == 0:
            base, mapping = {}, {}
            for row in seeds:
                key = int(row['pilot_id'])
                zz, yy, xx = (int(row[k]) for k in ('tested_z','y','x'))
                if raw[zz,yy,xx] != int(row['A_label']):
                    raise ValueError(f'Baseline seed {key} does not match its stored mask')
                ident = int(linked[zz,yy,xx])
                base[key] = objects[ident]
                mapping[key] = ('baseline',ident)
            shift = np.zeros(2)
            first = proj
        else:
            shift = phase_cross_correlation(first,proj,upsample_factor=10)[0]
            mapping = match(base,objects,shift,limit)
        frames[name] = observations(stack,linked,objects,base,mapping,shift)
    return frames


class Filmstrip(QDialog):
    def __init__(self, parent, frames, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.frames = frames
        self.axes = {}
        self.active = None
        layout = QVBoxLayout(self)
        self.figure = Figure(figsize=(9,7), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)
        layout.addWidget(QLabel('Click a crop to inspect Z. Cyan + marks the predicted location.'))
        self.z = QSpinBox()
        layout.addWidget(self.z)
        self.z.valueChanged.connect(self.draw)
        self.canvas.mpl_connect('button_press_event',self.pick)
        for text, callback in [('Correct selected match',self.correct),('Mark ambiguous',self.ambiguous),('Export reviewed filmstrip CSV',self.export)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            layout.addWidget(button)
        self.draw()

    def pick(self,event):
        self.active = self.axes.get(event.inaxes)
        if self.active:
            t,k = self.active
            r = self.frames[t][k]
            self.z.blockSignals(True)
            self.z.setRange(0,len(r['gfp'])-1)
            self.z.setValue(r['z'])
            self.z.blockSignals(False)
            self.draw()

    def correct(self):
        if not self.active: return
        t,k = self.active
        if t == next(iter(self.frames)): return
        r = self.frames[t][k]
        ids = sorted(r['objects'])
        if not ids: return
        choice,ok = QInputDialog.getItem(self,'Correct match','Local mask ID',list(map(str,ids)),0,False)
        if ok:
            ident=int(choice)
            if any(i!=k and q['ident']==ident for i,q in self.frames[t].items()):
                QMessageBox.information(self,'Match','This mask already belongs to another track.')
                return
            r.update(ident=ident,status='corrected',z=r['objects'][ident]['area_z'])
            self.z.setValue(r['z']); self.draw()

    def ambiguous(self):
        if self.active and self.active[0] != next(iter(self.frames)):
            t,k=self.active
            self.frames[t][k].update(ident=None,status='ambiguous')
            self.draw()

    def export(self):
        name,_=QFileDialog.getSaveFileName(self,'Save reviewed observations','','CSV (*.csv)')
        if not name:return
        with open(name,'w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['frame','track_id','status','mask_id','area_z','area_over_t0','predicted_x','predicted_y','matched_x','matched_y'])
            for t,records in self.frames.items():
                for k,r in records.items():
                    obj=r['objects'].get(r['ident'],{})
                    x,y=np.add(r['predicted'],r['origin'])
                    writer.writerow([t,k,r['status'],r['ident'],obj.get('area_z'),obj.get('area_px',0)/r['initial'] if obj else None,x,y,obj.get('x'),obj.get('y')])

    def draw(self,*_):
        frames=self.frames
        keys=list(next(iter(frames.values())))
        self.figure.clear()
        self.axes.clear()
        axes=self.figure.subplots(len(keys),len(frames)+1,squeeze=False)
        for i,k in enumerate(keys):
            ratios=[]
            for j,(t,records) in enumerate(frames.items()):
                r=records[k]; ax=axes[i,j]
                inspect=self.active==(t,k)
                z=self.z.value() if inspect else r['z']
                z=int(np.clip(z,0,len(r['gfp'])-1))
                im=r['gfp'][z]; labels=r['labels'][z]
                ax.imshow(im,cmap='gray',vmin=np.percentile(im,2),vmax=np.percentile(im,99.5))
                mask=labels==r['ident'] if r['ident'] else np.zeros_like(labels,bool)
                if mask.any() and not mask.all(): ax.contour(mask,[.5],colors='magenta',linewidths=.8)
                ax.plot(*r['predicted'],'c+',ms=5)
                if inspect:
                    for ident in np.unique(labels):
                        if ident:
                            y,x=np.mean(np.where(labels==ident),axis=1)
                            ax.text(x,y,str(ident),color='yellow',fontsize=6)
                obj=r['objects'].get(r['ident'])
                ratio=obj['area_px']/r['initial'] if obj else np.nan
                ratios.append(ratio)
                ax.set_title(f"{t} · ID {k} · Z{z}\n{r['status']} · {ratio:.2f}" if obj else f"{t} · ID {k} · {r['status']}",fontsize=8)
                ax.axis('off')
                self.axes[ax]=(t,k)
            axes[i,-1].plot(range(len(frames)),ratios,'o-')
            axes[i,-1].set_xticks(range(len(frames)),list(map(str,frames)),fontsize=7)
            axes[i,-1].set_ylabel('A/A0',fontsize=8)
        self.canvas.draw_idle()


def open_film(owner,frames,title):
    if not frames or not next(iter(frames.values())): raise ValueError('No baseline observations available.')
    dlg=Filmstrip(owner,frames,title)
    owner._tracking_film_dialog=dlg
    dlg.show()
