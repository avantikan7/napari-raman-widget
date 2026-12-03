"""Time series for reviewed T0 targets in the live LD pane."""
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects, laplace
from scipy.spatial.distance import cdist
from qtpy.QtWidgets import (QPushButton, QDoubleSpinBox, QLabel, QFileDialog,
                            QInputDialog, QVBoxLayout, QGroupBox)
from .dry_run import RAW_LABELS, _projection
from skimage.registration import phase_cross_correlation
from raman_mda_engine.aiming.droplets import link_labels_across_z


def measure(stack, masks):
    """Measure raw segmented objects before the Raman acceptance filter."""
    linked = link_labels_across_z(masks) if len(masks)>1 else masks
    objects = {}
    for z, plane in enumerate(linked):
        for ident, box in enumerate(find_objects(plane),1):
            if box is None:
                continue
            region = plane[box] == ident
            ry,rx = np.where(region)
            y,x = box[0].start,box[1].start
            radius = distance_transform_edt(np.pad(region,1))[1:-1,1:-1]
            ay, ax = np.unravel_index(radius.argmax(),radius.shape)
            padded = tuple(slice(max(0,s.start-1),min(n,s.stop+1)) for s,n in zip(box,plane.shape))
            sharp = laplace(np.asarray(stack[z][padded],dtype=float))
            inner = tuple(slice(s.start-p.start,s.stop-p.start) for s,p in zip(box,padded))
            score = float(np.mean(np.abs(sharp[inner][region])))
            objects.setdefault(ident,[]).append((int(region.sum()),z,score,float(radius.max()),y+ay,x+ax))
    results={}
    for ident, slices in objects.items():
        peak=max(row[2] for row in slices)
        focused=[row for row in slices if row[2]>=0.5*peak]
        area=max(focused,key=lambda row:(row[0],row[2]))
        aim=max(focused,key=lambda row:(row[3],row[2]))
        results[ident]=dict(area_px=area[0],area_z=area[1],raman_z=aim[1],margin_px=aim[3],y=int(aim[4]),x=int(aim[5]))
    return linked,results


def match(base, current, shift, limit):
    """Conservative unique matches. Competing candidates remain ambiguous."""
    if not current:
        return {k:('lost',None) for k in base}
    ids=list(current)
    distances=cdist([[v['y'],v['x']] for v in base.values()],
                    np.asarray([[v['y'],v['x']] for v in current.values()])+shift)
    possible=distances<=limit
    matches={}
    for i,k in enumerate(base):
        candidates=np.flatnonzero(possible[i])
        if not len(candidates):
            matches[k]=('lost',None)
        elif len(candidates)==1 and possible[:,candidates[0]].sum()==1:
            matches[k]=('matched',ids[candidates[0]])
        else:
            matches[k]=('ambiguous',None)
    return matches


def save_rows(path, rows):
    last_seen = {}
    for row in sorted(rows, key=lambda item: item['minutes']):
        if row['row_type'] != 'droplet':
            continue
        if row.setdefault('visual_review', 'unreviewed') == 'confirmed':
            last_seen[row['t0_id']] = row['minutes']
        row['last_visually_confirmed_min'] = last_seen.get(row['t0_id'])
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def add_metrics(w, layout):
    if hasattr(w,'ld_time_record_button'):
        return
    group=QGroupBox('Droplet and cell time series')
    panel=QVBoxLayout(group)
    layout.addWidget(group)
    time=QDoubleSpinBox()
    time.setRange(0,100000)
    time.setSuffix(' min')
    panel.addWidget(QLabel('Elapsed time since baseline'))
    panel.addWidget(time)
    status=QLabel('Choose a T0 cell labels layer and set the baseline after segmenting all planes.')
    status.setWordWrap(True)
    state={}
    from .tracking_film import observations, open_film, replay
    def show_film(saved):
        try:
            if saved:
                folder = QFileDialog.getExistingDirectory(w, "Choose fixed A/B/C acquisition folder")
                if not folder:
                    return
                frames = replay(Path(folder), w.dry_match_distance_input.value())
                open_film(w, frames, "Fixed-field shift recovery test")
            else:
                open_film(w, state.get("film", {}), "Tracked GFP droplets by elapsed minute")
        except Exception as exc:
            status.setText(str(exc))
    for caption, saved in (("Review tracking filmstrip", False), ("Replay fixed A/B/C stacks", True)):
        control = QPushButton(caption)
        control.clicked.connect(lambda checked=False, saved=saved: show_film(saved))
        panel.addWidget(control)
    def frame():
        stack=w._dry.get('stack')
        if stack is None or not w.dry_all_btn.isEnabled() or set(w._dry['raw_masks'])!=set(range(len(stack))):
            raise ValueError('Finish segmenting every Z plane of the current stack first.')
        return stack, *measure(stack,np.asarray(w.viewer.layers[RAW_LABELS].data))

    def record(start=False):
        import uuid
        if start:
            stack,linked,current=frame()
            picks=set()
            for z,targets in w._dry['targets'].items():
                for target in targets:
                    picks.add(int(linked[z][tuple(target['aim'])]))
            base={k:dict(current[k]) for k in sorted(picks) if k in current}
            if not base:
                raise ValueError('Select your baseline droplets first.')
            names=[l.name for l in w.viewer.layers if l._type_string=='labels' and l.data.shape==stack.shape[-2:]]
            if not names:
                raise ValueError('Load a reviewed 2D whole-cell labels layer aligned to T0.')
            name,ok=QInputDialog.getItem(w,'Cell IDs','Reviewed T0 whole-cell labels',names,0,False)
            if not ok:return
            sx,ok=QInputDialog.getDouble(w,'Acquisition scale','X micrometres per pixel (confirmed for this stack)',0,0,100,6)
            if not ok or sx<=0:return
            sy,ok=QInputDialog.getDouble(w,'Acquisition scale','Y micrometres per pixel',sx,0,100,6)
            if not ok or sy<=0:return
            folder=QFileDialog.getExistingDirectory(w,'Save tracking results inside acquisition folder')
            if not folder:return
            path=Path(folder)/('LD_tracking_'+uuid.uuid4().hex[:8]+'.csv')
            st=dict(path=path,base=base,cells=np.asarray(w.viewer.layers[name].data).copy(),scale=sx*sy,
                    image=_projection(stack).copy(),rows=[],times=set(),totals={})
            t=0.;shift=np.zeros(2);mapping={k:('baseline',k) for k in base}
        else:
            if not state:raise ValueError('Set and save the metrics baseline first.')
            st=state;t=time.value()
            if t<=0 or t in st['times']:raise ValueError('Choose a new positive elapsed time.')
            stack,linked,current=frame()
            projection=_projection(stack)
            if projection.shape!=st['image'].shape or min(projection.std(),st['image'].std())==0:
                raise ValueError('Field registration needs matching image sizes and visible contrast.')
            shift=phase_cross_correlation(st['image'],projection,upsample_factor=10)[0]
            if not np.isfinite(shift).all():raise ValueError('Registration failed.')
            mapping=match(st['base'],current,shift,w.dry_match_distance_input.value())
        def owner(obj,delta):
            y,x=np.rint(np.array([obj['y'],obj['x']])+delta).astype(int)
            cells=st['cells']
            return int(cells[y,x]) if 0<=y<cells.shape[0] and 0<=x<cells.shape[1] else 0
        totals={}
        for obj in current.values():
            cid=owner(obj,shift)
            if cid:
                n,a=totals.get(cid,(0,0.))
                totals[cid]=(n+1,a+obj['area_px']*st['scale'])
        rows=[]
        for k,b in st['base'].items():
            flag,j=mapping[k];obj=current.get(j);cid=owner(b,(0,0))
            if obj and cid and owner(obj,shift)!=cid:flag,obj='ambiguous',None
            a0=b['area_px']*st['scale']
            rows.append(dict(row_type='droplet',t0_id=k,cell_id=cid or None,minutes=t,status=flag,
                baseline_area_um2=a0,area_um2=obj['area_px']*st['scale'] if obj else None,
                area_over_t0=obj['area_px']/b['area_px'] if obj else None,area_z=obj['area_z'] if obj else None,
                raman_z=obj['raman_z'] if obj else None,interior_margin_px=obj['margin_px'] if obj else None,
                meets_margin=bool(obj['margin_px']>=w.dry_margin_input.value()) if obj else None,
                y_px=obj['y'] if obj else None,x_px=obj['x'] if obj else None))
        for cid in np.unique(st['cells']):
            if not cid:continue
            count,area=totals.get(int(cid),(0,0.))
            initial=(totals if start else st['totals']).get(int(cid),(0,0.))[1]
            rows.append(dict(row_type='cell',cell_id=int(cid),minutes=t,ld_count=count,total_area_um2=area,total_area_over_t0=area/initial if initial else None))
        preview_keys = list(st['base'])[:5]
        reviewed_map = {key: mapping[key] for key in preview_keys}
        for row in rows:
            if row.get("t0_id") in reviewed_map and row["status"] == "ambiguous":
                reviewed_map[row["t0_id"]] = ("ambiguous", None)
        crops = observations(stack, linked, current, {k: st['base'][k] for k in preview_keys}, reviewed_map, shift)
        combined=st['rows']+rows
        save_rows(st['path'],combined)
        st.setdefault('film', {})[t] = crops
        st['rows']=combined;st['times'].add(t)
        if start:
            st['totals']=totals;state.clear();state.update(st)
        status.setText(f"Saved {len(mapping)} T0 records at {t:g} min to {st['path']}")
    def review():
        if not state:
            raise ValueError('Save a baseline first.')
        minutes = time.value()
        rows = [row.copy() for row in state['rows']]
        candidates = {str(row['t0_id']): row for row in rows
                      if row['row_type'] == 'droplet' and row['minutes'] == minutes}
        if not candidates:
            raise ValueError('Choose a time point already saved in this series.')
        ident, ok = QInputDialog.getItem(w, 'Review saved match', 'T0 droplet ID', list(candidates), 0, False)
        if not ok:
            return
        row = candidates[ident]
        choices = ['ambiguous', 'lost', 'unreviewed']
        if row['status'] in ('baseline', 'matched'):
            choices.insert(0, 'confirmed')
        result, ok = QInputDialog.getItem(w, 'Visual review', 'Observation at this time point', choices, 0, False)
        if not ok:
            return
        row['visual_review'] = result
        for field in ('area_um2', 'area_over_t0', 'area_z', 'raman_z', 'interior_margin_px', 'meets_margin', 'y_px', 'x_px'):
            original = 'automatic_' + field
            row.setdefault(original, row[field])
            row[field] = None if result in ('ambiguous', 'lost') else row[original]
        save_rows(state['path'], rows)
        state['rows'] = rows
        status.setText(f'T0 {ident} at {minutes:g} min: {result}. Saved to {state["path"]}')

    def plot(kind):
        if not state:raise ValueError('Save a baseline first.')
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from qtpy.QtWidgets import QDialog
        dialog=QDialog(w);dialog.setWindowTitle('LD time series')
        fig=Figure(layout='constrained');QVBoxLayout(dialog).addWidget(FigureCanvasQTAgg(fig))
        ax=fig.subplots();key='t0_id' if kind=='droplet' else 'cell_id'
        value='area_over_t0' if kind=='droplet' else 'total_area_over_t0'
        if kind == 'count':
            value = 'ld_count'
        subset=[r for r in state['rows'] if r['row_type']==('cell' if kind=='count' else kind)]
        for id_ in sorted({r[key] for r in subset}):
            data=sorted((r for r in subset if r[key]==id_),key=lambda r:r['minutes'])
            ax.plot([r['minutes'] for r in data],[np.nan if r[value] is None else r[value] for r in data],'.-',label=str(id_))
        ax.set(xlabel='Elapsed time (min)',ylabel='Droplet count' if kind=='count' else 'Area / baseline area')
        if len(ax.lines)<=15:ax.legend(title=key)
        dialog.show()
    def button(title,fn):
        b=QPushButton(title)
        def run():
            try:fn()
            except Exception as exc:status.setText(str(exc))
        b.clicked.connect(run);panel.addWidget(b);return b
    button('Set baseline IDs and save baseline areas',lambda:record(True))
    w.ld_time_record_button=button('Save one row per baseline droplet at this time point',record)
    button('Plot droplet area / baseline',lambda:plot('droplet'))
    button('Plot total LD area per cell / baseline',lambda:plot('cell'))
    button('Review match and save last confirmed time',review)
    button('Plot LD count per cell',lambda:plot('count'))
    panel.addWidget(status)

