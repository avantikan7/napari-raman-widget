import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


def test_discover_vandermonde_prefers_multiobjective_schema(tmp_path):
    from napari_raman_widget.loading_paths import discover_vandermonde_path

    legacy = tmp_path / "vandermonde_model.json"
    legacy.write_text(json.dumps({"degree": 1, "C": [[0, 0], [1, 0], [0, 1]]}))
    multi = tmp_path / "2026_multi_vandermonde_model.json"
    multi.write_text(json.dumps({
        "schema_version": 2,
        "objectives": {
            "3": {"degree": 1, "C": [[0, 0], [1, 0], [0, 1]]},
            "5": {"degree": 1, "C": [[0, 0], [1, 0], [0, 1]]},
        },
    }))

    assert Path(discover_vandermonde_path([tmp_path])) == multi.resolve()


def test_status_card_reads_live_objective_and_calibration_state(qt_app):
    from napari_raman_widget.widget import HardwareWidget
    from napari_raman_widget.workflow_docks import refresh_control_hub

    viewer = SimpleNamespace(window=SimpleNamespace())
    widget = HardwareWidget(viewer)
    try:
        widget.core = SimpleNamespace(
            getState=lambda device: 5,
            getStateLabel=lambda device: "6-UPLSAPO60XW",
        )
        widget.sel_vdm_path.blockSignals(True)
        widget.sel_vdm_path.setText("")
        widget.sel_vdm_path.blockSignals(False)

        refresh_control_hub(widget)
        rows = widget.lipiddrop_status_rows
        assert rows["microscope"]["value"].text() == "Connected"
        assert rows["config"]["value"].text() in {"No config selected", "File selected · not loaded"}
        assert rows["objective"]["value"].text() == "6-UPLSAPO60XW · index 5"
        assert rows["calibration"]["value"].text() == "No file selected"

        path = "calibration.json"
        widget.sel_vdm_path.blockSignals(True)
        widget.sel_vdm_path.setText(path)
        widget.sel_vdm_path.blockSignals(False)
        widget.vandermonde = (object(), 3)
        widget.vandermonde_objective = "5"
        widget.vandermonde_path = path
        refresh_control_hub(widget)
        assert rows["calibration"]["value"].text() == "Loaded · index 5"

        # A 40x objective change must update status and invalidate the 60x
        # calibration without calling any stage or objective setter.
        widget.core = SimpleNamespace(
            getState=lambda device: 4,
            getStateLabel=lambda device: "5-UPLSAPO40X",
            systemConfigurationFile=lambda: r"C:\\config\\bakkk_v2.cfg",
        )
        widget.cfg_path.blockSignals(True)
        widget.cfg_path.setText(r"C:\\config\\bakkk_v2.cfg")
        widget.cfg_path.blockSignals(False)
        widget.sel_vdm_path.blockSignals(True)
        widget.sel_vdm_path.setText("")
        widget.sel_vdm_path.blockSignals(False)
        widget._refresh_status_from_core()
        assert rows["config"]["value"].text() == "bakkk_v2.cfg · loaded"
        assert rows["objective"]["value"].text() == "5-UPLSAPO40X · index 4"
        assert rows["calibration"]["value"].text() == "No file selected"
    finally:
        widget.close()
        qt_app.processEvents()
