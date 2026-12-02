"""Preview highlighted fixed-field targets inside the LD Tracking baseline section."""
import numpy as np
from qtpy.QtWidgets import QLabel, QPushButton, QTableWidget, QTableWidgetItem


def add_preview(owner, layout):
    button = QPushButton("Preview highlighted LD targets")
    layout.addWidget(button)
    status = QLabel()
    status.setWordWrap(True)
    layout.addWidget(status)
    table = QTableWidget(0, 8)
    table.setHorizontalHeaderLabels(["Target", "LD mask", "Cell", "X (px)", "Y (px)",
                                     "Best Z", "Max area (px²)", "Z at max"])
    table.setEditTriggers(table.NoEditTriggers)
    table.hide()
    layout.addWidget(table)
    canvas = None

    def refresh():
        nonlocal canvas
        table.setRowCount(0)
        table.hide()
        if canvas is not None:
            canvas.hide()
        state = getattr(owner, "_fixed", {})
        source = getattr(owner, "fixed_target_table", None)
        labels = state.get("raw_labels")
        if source is None or labels is None:
            status.setText("Load a segmented BODIPY stack in 3D LD Targeting.")
            return
        ids = {source.item(i.row(), 0).text() for i in source.selectedIndexes()
               if source.item(i.row(), 0) is not None}
        targets = [t for t in state.get("targets", []) if str(t["id"]) in ids]
        if not targets:
            status.setText("Highlight target rows in 3D LD Targeting, then preview them here.")
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        if canvas is None:
            canvas = FigureCanvasQTAgg(Figure(figsize=(6, 3), tight_layout=True))
            layout.addWidget(canvas)
        canvas.figure.clear()
        depth, baseline = canvas.figure.subplots(1, 2)
        table.setRowCount(len(targets))
        counts = [np.bincount(np.asarray(plane).ravel().astype(np.intp, copy=False))
                  for plane in labels]
        for row, target in enumerate(targets):
            mask = target["source_label"]
            area = np.array([c[mask] if mask < len(c) else 0 for c in counts])
            y, x = target["aim"]
            values = [target["id"], mask, target.get("cell_id") or "Unassigned",
                      x, y, target["z"], area.max(), area.argmax() if area.any() else "—"]
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(str(value)))
            line, = depth.plot(area, label=str(target["id"]))
            if area.any():
                baseline.plot(0, 1, "o", color=line.get_color())
        depth.set(xlabel="Z index", ylabel="Mask area (px²)")
        if len(targets) <= 10:
            depth.legend(title="Target", fontsize="small")
        baseline.set(xlabel="Elapsed time (min)", ylabel="Area / baseline", ylim=(0.8, 1.2))
        status.setText(f"{len(targets)} highlighted targets · single-stack preview. "
                       "Normalized values overlap at 1. Tracking identities are set separately.")
        table.resizeColumnsToContents()
        table.show()
        canvas.show()
        canvas.draw_idle()

    button.clicked.connect(refresh)
