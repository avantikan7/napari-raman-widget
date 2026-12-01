from pathlib import Path
import numpy as np
import tifffile
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from qtpy.QtWidgets import QDialog, QVBoxLayout


class MaskInspector(QDialog):
    def __init__(self, folder, parent):
        super().__init__(parent)
        self.setWindowTitle('Mask 95 and cell 44 · original FOV 2')
        self.cell = tifffile.imread(folder / 'cell44_projected.tif').astype(bool)
        self.ld = tifffile.imread(folder / 'ld95_planes.tif').astype(bool)
        y, x = np.where(self.cell)
        cy, cx = (y.min()+y.max())//2, (x.min()+x.max())//2
        radius = max(85, int(max(np.ptp(y), np.ptp(x))/2)+25)
        self.crop = (slice(max(0,cy-radius),cy+radius+1),slice(max(0,cx-radius),cx+radius+1))
        fig = Figure(facecolor='#171a20',layout='constrained')
        self.canvas=FigureCanvasQTAgg(fig)
        QVBoxLayout(self).addWidget(self.canvas)
        self.ax=fig.subplots()
        self.resize(450,480)
        self.limits=None

    def update_image(self, gfp, membrane, z):
        g,m=gfp[self.crop],membrane[self.crop]
        if self.limits is None:
            self.limits=[np.percentile(a,[2,99.8]) for a in (g,m)]
        green,orange=[np.clip((a.astype(float)-lo)/max(hi-lo,1),0,1)
                      for a,(lo,hi) in zip((g,m),self.limits)]
        rgb=np.stack((orange,np.clip(green+.35*orange,0,1),np.zeros_like(green)),axis=-1)
        self.ax.clear()
        self.ax.imshow(g,cmap='gray',vmin=self.limits[0][0],vmax=self.limits[0][1])
        self.ax.contour(self.cell[self.crop],[.5],colors='cyan',linewidths=1.3)
        droplet=self.ld[z][self.crop]
        if droplet.any():
            self.ax.contour(droplet,[.5],colors='magenta',linewidths=1.8)
        suffix='LD 95 present' if droplet.any() else 'No LD 95 mask on this slice'
        self.ax.set_title(f'Z index {z} · {suffix}\nCyan: projected cell 44   Magenta: LD 95',color='white',fontsize=10)
        self.ax.set_axis_off()
        self.canvas.draw_idle()
        return rgb

