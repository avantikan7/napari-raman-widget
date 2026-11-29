from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication
from useq import MDAEvent, MDASequence

from napari_raman_widget.raman_grid_image import RamanGridImage
from raman_mda_engine.grid_plan import GRID_KEY


@pytest.mark.parametrize("backend", ["stage", "galvo"])
def test_user_contrast_state_survives_updates_and_frame_transitions(backend):
    import napari
    app = QApplication.instance() or QApplication([])
    sequence = MDASequence(channels=["RM"], metadata={GRID_KEY: dict(
        version=1, backend=backend, center_volts=[0, 0],
        regions=[dict(x=[-.1, .1, 2], y=[-.1, .1, 2], order="row_wise")])})
    viewer = napari.Viewer(show=False)
    try:
        model = RamanGridImage(sequence, 1000, SimpleNamespace(get_wavenumbers=lambda n: [1000]),
                               frame_shape=(4, 4))
        model.start(viewer, Mock(), sequence)
        first = model.layers[(0, 0, 0, 0)]
        def button(layer):
            return viewer.window._qt_viewer.controls.widgets[layer].autoScaleBar._auto_btn
        def add(t, z, p, value):
            model.add(MDAEvent(index=dict(t=t, z=z, p=p, c=0)), np.array([[value]]))
            app.processEvents()
            assert model.error is None
        assert first._keep_auto_contrast and button(first).isChecked()
        add(0, 0, 0, 10)
        add(0, 0, 1, 20)
        assert first.contrast_limits[1] >= 20
        # Use the actual UI to switch off continuous, then adjust limits.
        button(first).click()
        first.contrast_limits = (5, 25)
        add(0, 0, 2, 1000)
        assert first.contrast_limits == [5, 25]
        assert not first._keep_auto_contrast
        # A new time/Z layer inherits the manual settings before its next update.
        add(1, 1, 0, 2000)
        second = model.layers[(0, 1, 1, 0)]
        assert not button(second).isChecked()
        assert second.contrast_limits == [5, 25]
        add(1, 1, 1, 3000)
        assert second.contrast_limits == [5, 25]
        second.contrast_limits = (7, 30)
        # Interleaved axis order may return to an existing layer.
        add(0, 0, 3, 4000)
        assert first.contrast_limits == [7, 30]
        assert not button(first).isChecked()
        button(first).click()
        add(2, 0, 0, 100)
        third = model.layers[(0, 2, 0, 0)]
        assert third._keep_auto_contrast and button(third).isChecked()
        add(2, 0, 1, 200)
        assert third.contrast_limits[1] >= 200
    finally:
        viewer.close()
