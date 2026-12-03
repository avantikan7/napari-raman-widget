"""Review a completed shared-MDA run against immutable targeting references."""
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QGroupBox, QLabel, QPushButton, QVBoxLayout, QMessageBox


def capture(owner, positions):
    from .dry_run import _projection
    state = owner._fixed
    rows = {t["id"]: t for t in state["targets"]}
    records = {}
    tagged = []
    for position in positions:
        sub = position.sequence
        meta = dict(sub.metadata["lipid_droplet"])
        target = rows[meta["ld_id"]]
        z = int(target["z"])
        mask_id = int(target["source_label"])
        mask = state["raw_labels"][z] == mask_id
        if not np.any(mask):
            raise ValueError(f"No source mask {mask_id} at Z {z}")
        key = uuid4().hex
        meta.update(review_id=key, mask_id=mask_id, aim_yx=list(map(float,target["aim"])),
                    field=str(getattr(state["source_layer"].source,"path",None) or state["source_layer"].name))
        cell = state.get("cell_labels")
        cell_mask = (cell == meta["cell_id"]) if cell is not None and meta["cell_id"] else np.zeros_like(mask)
        records[key] = (meta, state["stack"][z].copy(), mask, cell_mask)
        tagged.append(position.replace(sequence=sub.replace(metadata={**sub.metadata,"lipid_droplet":meta})))
    from .field_review import snapshot
    owner._ld_review_pending = (records, _projection(state["stack"]).copy(), snapshot(owner))
    if hasattr(owner,"review_run_button"):
        owner.review_run_combo.clear()
        owner.review_run_button.setEnabled(False)
        owner.review_run_status.setText("Waiting for the prepared targets to finish saving in shared MDA.")
    return tagged


def completed(owner, sequence, folder):
    if not hasattr(owner,"review_run_button") or not getattr(owner,"_ld_review_pending",None):
        return
    from .large_dataset_viewing import AcquisitionIndex, ImageKey
    records, projection, field_snapshot = owner._ld_review_pending
    folder = Path(folder)
    matches = []
    for p, pos in enumerate(sequence.stage_positions):
        sub = pos.sequence
        key = sub.metadata.get("lipid_droplet",{}).get("review_id") if sub else None
        if key in records:
            matches.append((p,key))
    if not matches:
        return
    index = AcquisitionIndex.build(folder)
    g = next((c for c,n in enumerate(index.image_channel_names) if "gfp" in n.lower() or "bodipy" in n.lower()),None)
    root = folder / "target_review"
    root.mkdir(exist_ok=True)
    owner.review_run_combo.clear()
    np.savez_compressed(root/"field_snapshot.npz", **field_snapshot)
    np.save(root/"field_projection.npy",projection,allow_pickle=False)
    for p,key in matches:
        meta,gfp,mask,cell = records[key]
        path = root / key
        path.mkdir(exist_ok=True)
        np.savez_compressed(path/"reference.npz",gfp=gfp,mask=mask,cell=cell)
        (path/"target.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
        for t in sorted({k.t for k in index.raman_files if k.p==p}):
            keys = [k for k in index.raman_files if k.p==p and k.t==t]
            if any(ImageKey(t,p,g,k.z) not in index.image_files for k in keys):
                continue
            owner.review_run_combo.addItem(f"Cell {meta['cell_id']} · mask {meta['mask_id']} · target {meta['ld_id']} · T {t}",(str(folder),p,t,key))
    ready = bool(owner.review_run_combo.count())
    owner.review_run_button.setEnabled(ready)
    owner.review_run_status.setText(folder.name if ready else "Run saved. No paired GFP and Raman planes found for these targets.")


def add_step(owner, layout):
    box=QGroupBox("5 — Review acquired Raman")
    form=QVBoxLayout(box)
    owner.review_run_status=QLabel("Available after shared MDA saves a targeted GFP and Raman run.")
    owner.review_run_status.setWordWrap(True)
    owner.review_run_combo=QComboBox()
    button=owner.review_run_button=QPushButton("Open this Raman run")
    button.setEnabled(False)
    def show():
        from .raman_depth_review import DepthReview
        folder,p,t,key=owner.review_run_combo.currentData()
        try:
            dialog=DepthReview(folder,owner,position=p,time=t,target_dir=Path(folder)/"target_review"/key)
            dialog.setAttribute(Qt.WA_DeleteOnClose)
            dialog.show()
        except Exception as exc:
            QMessageBox.warning(owner,"Raman depth review",str(exc))
    button.clicked.connect(show)
    for control in (owner.review_run_status,owner.review_run_combo,button):
        form.addWidget(control)
    from .field_review import action, reopen
    restore = QPushButton("Reopen reviewed field from folder")
    restore.clicked.connect(lambda: action(owner, reopen))
    form.addWidget(restore)
    layout.addWidget(box)


def set_t0(owner, dialog, folder, path, meta, ref):
    from .dry_run import _invalidate_handoff
    if owner._dry.get("baseline") and QMessageBox.question(dialog,"Replace T0?","Replace the current tracking baseline with this droplet?") != QMessageBox.Yes:
        return
    i=dialog.spin.value()
    key=dialog.keys[i]
    mask=ref["mask"]
    area=int(mask.sum())
    baseline=dict(z=meta["best_z_index"],aim=np.array(meta["aim_yx"]),area=area,
                  radius=np.sqrt(area/np.pi),mean_intensity=float(ref["gfp"][mask].mean()),
                  cell_id=meta["cell_id"],mask_id=meta["mask_id"],ld_id=meta["ld_id"],
                  field=meta["field"],raman_run=str(folder),raman_event=dialog.index.raman_files[key].event,
                  raman_z=key.z)
    projection=np.load(path.parent/"field_projection.npy",allow_pickle=False)
    owner._dry.update(baseline=[baseline],baseline_image=projection,adaptive_matches=[],adaptive_keep=None,
                      field_shift_yx=np.zeros(2),registration_error=0.)
    _invalidate_handoff(owner)
    owner.dry_adaptive_status.setText(f"T0: cell {meta['cell_id']}, mask {meta['mask_id']}, Raman Z {key.z}.")
    dialog.depth_label.setText(owner.dry_adaptive_status.text())

def add_coordinates(owner, layout):
    from qtpy.QtWidgets import QTableWidget
    table = owner.fixed_coordinate_table = QTableWidget(0, 10)
    table.setHorizontalHeaderLabels(["Target", "LD mask", "Cell", "Image X (px)", "Image Y (px)",
                                    "Z index", "Source stage XYZ (µm)", "Planned stage XYZ (µm)",
                                    "Galvo Y, X (normalized)", "MDA selection"])
    table.setEditTriggers(table.NoEditTriggers)
    table.setMaximumHeight(180)
    layout.addWidget(table)
    owner.fixed_target_table.itemSelectionChanged.connect(lambda: update_coordinates(owner))
    update_coordinates(owner)


def update_coordinates(owner):
    from .raman_selection import TARGET_KEY
    from .fixed_cell import _selected_targets
    from qtpy.QtWidgets import QTableWidgetItem
    if not hasattr(owner, "fixed_coordinate_table") or not hasattr(owner,"_fixed"):
        return
    picked=set()
    for index in owner.fixed_target_table.selectionModel().selectedRows():
        item=owner.fixed_target_table.item(index.row(),0)
        if item and item.text().isdigit():
            picked.add(int(item.text()))
    accepted={r["id"] for r in _selected_targets(owner)}
    positions={p.sequence.metadata["lipid_droplet"]["ld_id"]:p for p in owner._fixed.get("stage_positions",[])}
    rows=[]
    for r in owner._fixed.get("targets",[]):
        if r["id"] not in (picked or accepted):
            continue
        y,x=r["aim"]
        base=[r["id"],r["source_label"],r.get("cell_id",0),f"{x:g}",f"{y:g}",r["z"]]
        pos=positions.get(r["id"])
        if pos is None or r["id"] not in accepted:
            rows.append(base+["—","Awaiting validation","—","Kept" if r["id"] in accepted else "Highlighted only"])
            continue
        aim=pos.sequence.metadata[TARGET_KEY]
        fmt=lambda xyz:", ".join(f"{v:.3f}" for v in xyz)
        for point in aim["points"]:
            rows.append(base+[fmt(aim["source_image"]["stage_xyz_um"]),fmt((pos.x,pos.y,pos.z)),
                              ", ".join(f"{v:.5f}" for v in point),"Kept"])
    table=owner.fixed_coordinate_table
    table.setRowCount(len(rows))
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            table.setItem(i,j,QTableWidgetItem(str(value)))
    table.resizeColumnsToContents()
