"""Save the two review windows and restore their Qt layout per acquisition."""
import json
from pathlib import Path
from qtpy.QtCore import QByteArray
from qtpy.QtGui import QColor, QPainter, QPixmap
from qtpy.QtWidgets import QPushButton, QMessageBox


def save_layout(window, folder):
    folder = Path(folder)
    windows = {'review': window}
    if window.inspector is not None:
        windows['inspector'] = window.inspector
    state = dict(z_index=int(window.keys[window.spin.value()].z),
                 geometry={k: bytes(w.saveGeometry().toBase64()).decode() for k,w in windows.items()},
                 inspector_visible=bool(window.inspector and window.inspector.isVisible()))
    visible = [w for w in windows.values() if w.isVisible()]
    bounds = visible[0].geometry()
    for w in visible[1:]:
        bounds = bounds.united(w.geometry())
    snapshot = QPixmap(bounds.size())
    snapshot.fill(QColor('#171a20'))
    painter = QPainter(snapshot)
    try:
        for w in visible:
            painter.drawPixmap(w.geometry().topLeft()-bounds.topLeft(), w.grab())
    finally:
        painter.end()
    if not snapshot.save(str(folder/'raman_depth_layout.png')):
        raise OSError('Could not save layout preview')
    dest = folder/'raman_depth_layout.json'
    temp = dest.with_suffix('.json.tmp')
    temp.write_text(json.dumps(state,indent=2))
    temp.replace(dest)
    return state


def restore_layout(window, folder):
    path = Path(folder)/'raman_depth_layout.json'
    if not path.exists():
        return
    state = json.loads(path.read_text())
    for label, w in [('review',window),('inspector',window.inspector)]:
        if w is not None and label in state['geometry']:
            w.restoreGeometry(QByteArray.fromBase64(state['geometry'][label].encode()))
    window.spin.setValue(next((i for i,k in enumerate(window.keys) if k.z==state['z_index']),0))
    if window.inspector and state['inspector_visible']:
        window.inspector.show()


def attach_layout_button(window, layout, folder):
    button = QPushButton('Save review layout')
    def clicked():
        try:
            save_layout(window,folder)
            button.setToolTip('Saved layout and PNG in ' + str(folder))
        except Exception as exc:
            QMessageBox.warning(window,'Save review layout',str(exc))
    button.clicked.connect(clicked)
    layout.addWidget(button)

