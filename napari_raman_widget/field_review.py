"""Read-only targeting review. Image coordinates refer to the original GFP field."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import distance_transform_edt
from qtpy.QtWidgets import (QDialog, QVBoxLayout, QFileDialog, QDoubleSpinBox,
                            QLabel, QInputDialog, QMessageBox)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


def snapshot(owner):
    from .fixed_cell import _selected_targets, STACK
    s=owner._fixed
    source=s.get('source_layer')
    result=dict(gfp=np.asarray(s['stack']).copy(),labels=np.asarray(s['raw_labels']).copy())
    if s.get('cell_labels') is not None:
        result['cells']=np.asarray(s['cell_labels']).copy()
    if s.get('cellmask_image') is not None:
        result['boundary']=np.asarray(s['cellmask_image']).copy()
    rows=[dict(target=int(t['id']),mask=int(t['source_label']),cell=int(t.get('cell_id') or 0),
               z=int(t['z']),yx=list(map(float,t['aim']))) for t in _selected_targets(owner)]
    view=owner.viewer
    meta=dict(targets=rows,context=s.get('source_context',{}),steps=list(view.dims.current_step),
              source=str(getattr(getattr(source,'source',None),'path','') or ''),
              z=int(view.dims.current_step[-3]) if view.dims.ndim>=3 else 0)
    if STACK in view.layers:
        layer=view.layers[STACK]
        meta['z']=int(np.clip(layer.world_to_data(view.dims.point[-layer.ndim:])[-3],0,len(result['gfp'])-1))
    if source is not None and hasattr(source,'data'):
        from .fixed_cell import _axis_labels
        axes = _axis_labels(owner,source,source.data.ndim)
        if not source.rgb and all(a in axes for a in "czyx"):
            index = tuple(slice(None) if a in "czyx" else int(meta["context"].get(a,0)) for a in axes)
            kept = [a for a in axes if a in "czyx"]
            source_data = np.asarray(source.data[index]).transpose([kept.index(a) for a in "czyx"])
            if source_data.shape[1:] == result["gfp"].shape:
                result["channels"] = source_data.copy()
                steps = view.dims.current_step[-len(axes):]
                meta["active_c"] = int(steps[axes.index("c")])
    result['meta']=json.dumps(meta,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))
    return result


def reopen(owner):
    root=QFileDialog.getExistingDirectory(owner,'Choose saved review or completed Raman acquisition')
    if not root:return
    root=Path(root)
    filename=next((p for p in (root/'field_snapshot.npz',root/'target_review'/'field_snapshot.npz') if p.is_file()),None)
    if filename is None:raise ValueError('This folder has no saved field snapshot. Older review folders may contain individual masks.')
    from napari.utils.colormaps import DirectLabelColormap
    view=owner.viewer
    with np.load(filename,allow_pickle=False) as data:
        meta=json.loads(str(data['meta']))
        if 'channels' in data:
            view.add_image(data['channels'],name=f'{root.name} · reviewed channels')
            view.dims.set_current_step(view.dims.ndim-4, int(meta.get('active_c',0)))
        else:
            view.add_image(data['gfp'],name=f'{root.name} · reviewed GFP')
        if 'boundary' in data:
            view.add_image(data['boundary'],name='Reviewed membrane channel',visible=False)
        for key,color in [('cells','cyan'),('labels','magenta')]:
            if key in data:
                layer=view.add_labels(data[key],name=f'Reviewed {key}')
                layer.colormap=DirectLabelColormap(color_dict={None:color,0:'transparent'})
                layer.contour=1
        rows=meta['targets']
        if rows:
            pts=view.add_points([[r['z'],*r['yx']] for r in rows],name='Reviewed Raman targets',size=6,face_color='red')
            pts.features={'mask':[r['mask'] for r in rows],'cell':[r['cell'] for r in rows]}
            pts.text={'string':'LD {mask} · cell {cell}','color':'yellow'}
        view.dims.set_current_step(view.dims.ndim-3,int(meta['z']))
    runs=root/'target_review' if (root/'target_review').is_dir() else root
    owner.review_run_combo.clear()
    owner.review_run_button.setEnabled(False)
    if list(runs.glob('*/target.json')):
        from .large_dataset_viewing import AcquisitionIndex,ImageKey
        index=AcquisitionIndex.build(runs.parent)
        seq=json.loads((runs.parent/'useq-sequence.json').read_text())
        owner.review_run_combo.clear()
        for p,position in enumerate(seq.get('stage_positions',[])):
            ld=((position.get('sequence') or {}).get('metadata') or {}).get('lipid_droplet',{})
            key=ld.get('review_id')
            if not key or not (runs/key/'target.json').exists():continue
            for t in sorted({k.t for k in index.raman_files if k.p==p}):
                owner.review_run_combo.addItem(f"Cell {ld.get('cell_id')} · mask {ld.get('mask_id')} · T {t}",(str(runs.parent),p,t,key))
        owner.review_run_button.setEnabled(owner.review_run_combo.count()>0)
    owner.review_run_status.setText(f'Restored reviewed GFP, outlines and {len(rows)} saved targets from {filename.parent.name}.')


def propose(owner):
    from .fixed_cell import _selected_targets
    from qtpy.QtCore import QItemSelectionModel
    state=owner._fixed
    labels=state.get('raw_labels')
    candidates=[t for t in _selected_targets(owner) if t.get('cell_id')]
    if labels is None or not candidates:raise ValueError('Assign droplets to reviewed cells first.')
    ranked=[]
    for t in candidates:
        z=t['z']; y,x=np.rint(t['aim']).astype(int)
        plane=labels[z]; rad=40
        tile=plane[max(0,y-rad):y+rad+1,max(0,x-rad):x+rad+1]
        yy,xx=np.where((tile!=0)&(tile!=t['source_label']))
        isolation=min(rad,float(np.hypot(yy-min(rad,y),xx-min(rad,x)).min())) if yy.size else rad
        # Prefer a clear gap of at least one local droplet radius from its outline.
        area = np.count_nonzero(tile == t['source_label'])
        if area and isolation >= 2 * np.sqrt(area / np.pi):
            ranked.append((isolation,t['focus_confidence'],t['id'],t['cell_id']))
    ids=set(); cells=set()
    for _,_,ident,cell in sorted(ranked,reverse=True):
        if cell not in cells: ids.add(ident); cells.add(cell)
        if len(ids)==5: break
    table=owner.fixed_target_table
    table.clearSelection()
    for i in range(table.rowCount()):
        if int(table.item(i,0).text()) in ids:
            table.selectionModel().select(table.model().index(i,0),QItemSelectionModel.Select|QItemSelectionModel.Rows)
    owner.fixed_target_summary.setText(f'{len(ids)} proposals highlighted. Review, then use Keep only selected targets.')


def spot(owner):
    s=owner._fixed; table=owner.fixed_target_table
    picks=table.selectionModel().selectedRows()
    if len(picks)!=1:raise ValueError('Highlight one droplet row to inspect its spot.')
    ident=int(table.item(picks[0].row(),0).text())
    t=next(t for t in s['targets'] if t['id']==ident)
    z=t['z']; gfp=s['stack'][z]; mask=s['raw_labels'][z]==t['source_label']
    names=[l.name for l in owner.viewer.layers if l._type_string=='image' and
           'rm_nd' in l.name.lower() and l.data.shape in (gfp.shape,s['stack'].shape)]
    dialog=QDialog(owner); dialog.setWindowTitle(f"Target {ident} · mask {t['source_label']} · Z {z}")
    layout=QVBoxLayout(dialog); fig=Figure(figsize=(6,5)); canvas=FigureCanvasQTAgg(fig)
    layout.addWidget(canvas); ax=fig.subplots()
    ax.imshow(gfp,cmap='gray'); ax.contour(mask,[.5],colors='magenta')
    y,x=t['aim']; ax.plot(x,y,'y+',label='intended point')
    dist=distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    margin=float(dist[int(round(y)),int(round(x))])
    label=QLabel(f'Intended center to nearest background pixel: {margin:.1f} px. Margin unverified.')
    label.setWordWrap(True); layout.addWidget(label)
    if names:
        name,ok=QInputDialog.getItem(owner,'Paired spot image','Choose RM_ND registered to this GFP field and Z (Cancel if unregistered)',names,0,False)
        if ok:
            data=owner.viewer.layers[name].data; im=data[z] if data.ndim==3 else data
            ax.imshow(im,cmap='inferno',alpha=.45)
            values=[]
            for title in ('Measured spot radius for this objective (px)','Measured placement uncertainty (px)'):
                layout.addWidget(QLabel(title))
                spin=QDoubleSpinBox();spin.setRange(0,1000);layout.addWidget(spin);values.append(spin)
            label.setText(label.text()+' Click the actual spot center in the registered overlay.')
            location=[]; marker,=ax.plot([],[],'co',mfc='none')
            def update(*_):
                if not location:return
                xx,yy=location
                delta=float(np.hypot(xx-x,yy-y)); actual=float(dist[yy,xx]); r,u=[v.value() for v in values]
                # Distances above are to pixel centers; subtract one pixel diagonal conservatively.
                remaining=actual-2**.5-r-u
                result=f'Conservative remaining margin {remaining:.1f} px' if min(r,u)>0 else 'Margin unverified'
                label.setText(f'Intended edge distance {margin:.1f} px · measured XY offset {delta:.1f} px · {result}')
            def click(e):
                if e.inaxes!=ax:return
                xx,yy=int(round(e.xdata)),int(round(e.ydata))
                if 0<=yy<dist.shape[0] and 0<=xx<dist.shape[1]:
                    location[:]=[xx,yy]; marker.set_data([xx],[yy]);update();canvas.draw_idle()
            canvas.mpl_connect('button_press_event',click)
            for spin in values:spin.valueChanged.connect(update)
    else:
        label.setText(label.text()+' Load a paired RM_ND image registered to this original field to measure placement.')
    owner._spot_review_dialog=dialog; dialog.show()


def action(owner,func):
    try:func(owner)
    except Exception as exc:QMessageBox.warning(owner,'Field review',str(exc))
