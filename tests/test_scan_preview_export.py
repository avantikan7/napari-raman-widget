from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from qtpy.QtWidgets import QApplication

from napari_raman_widget.raman_grid_image import RamanGridImage


@pytest.mark.parametrize("preview_visible", [True, False])
def test_scan_preview_excludes_other_layers(tmp_path, preview_visible):
    import napari

    app = QApplication.instance() or QApplication([])
    viewer = napari.Viewer(show=False)
    try:
        preview = viewer.add_image(np.arange(100).reshape(10, 10), name="preview")
        overlay = viewer.add_labels(np.ones((10, 10), dtype=int), visible=False)
        hidden = viewer.add_image(np.ones((10, 10)), visible=False)
        viewer.reset_view()
        app.processEvents()
        expected = viewer.screenshot(canvas_only=True, flash=False)
        overlay.visible = True
        preview.visible = preview_visible
        model = RamanGridImage.__new__(RamanGridImage)
        model.output_dir = tmp_path

        assert not model._save_starting_layers(viewer)

        np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / "scan_preview.png")), expected)
        assert preview.visible == preview_visible
        assert overlay.visible
        assert not hidden.visible
    finally:
        viewer.close()


def test_scan_preview_restores_visibility_after_capture_failure(tmp_path):
    preview = Mock(name="preview", visible=False)
    overlay = Mock(name="overlay", visible=True)
    for layer, name in [(preview, "preview"), (overlay, "overlay")]:
        layer.name = name
        layer._type_string = "image"

    class Layers(list):
        def __getitem__(self, key):
            return preview if key == "preview" else super().__getitem__(key)

    viewer = Mock(layers=Layers([preview, overlay]))
    viewer.screenshot.side_effect = RuntimeError("capture failed")
    model = RamanGridImage.__new__(RamanGridImage)
    model.output_dir = tmp_path

    assert "capture failed" in model._save_starting_layers(viewer)
    assert not preview.visible
    assert overlay.visible
