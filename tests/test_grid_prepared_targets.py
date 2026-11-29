from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from useq import MDAEvent, MDASequence

from napari_raman_widget.experiment import (
    METADATA_KEY, ExperimentExtensions, SnapshotSource, prepare_acquisition,
)
from napari_raman_widget.grid_modes import GridModes
from raman_mda_engine.grid_plan import GRID_KEY


@pytest.mark.parametrize("stale_targets", [[], [{"role": "cell", "fixed": False}]])
def test_compiled_grid_targets_override_editor_targets(stale_targets):
    record = dict(id="grid-cell", name="Grid cell", role="cell", fixed=True,
                  image_shape=[100, 100], position_ids=[],
                  points={"0": [[.5, .5]]}, anchors={"0": [[.5, .5]]})
    grid = MDASequence(metadata={GRID_KEY: {"version": 1, "regions": [
        dict(x=[0, 10, 2], y=[10, 0, 2], order="row_wise", z=0, tilt=None)
    ]}})
    modes = SimpleNamespace(
        mode="raman", panel=SimpleNamespace(tab_wdg=Mock(), grid_plan=object()),
        attached=SimpleNamespace(settings=lambda: {}),
        galvo=SimpleNamespace(settings=lambda: {}),
        owner=SimpleNamespace(_grid_regions=[dict(
            sequence=grid, sources=[SnapshotSource(record)])]))
    ext = ExperimentExtensions()
    metadata = {METADATA_KEY: dict(grid_mode="raman", targets=stale_targets,
                                  extensions=ext.to_dict())}
    GridModes.compile_regions(modes, metadata)
    sequence = MDASequence(metadata=metadata, channels=[dict(config="RM", exposure=100)])
    prepared = prepare_acquisition(sequence, ext, stale_targets)
    source, = prepared.sources
    assert source.fixed
    assert source.get_mda_points(MDAEvent(index={"p": 3})).tolist() == [[.5, .5]]
    assert prepared.sequence.metadata[METADATA_KEY]["targets"] == metadata[METADATA_KEY]["targets"]


def test_empty_compiled_targets_do_not_reuse_stale_targets():
    sequence = MDASequence(channels=[dict(config="RM", exposure=100)], metadata={
        GRID_KEY: {"version": 1, "regions": []},
        METADATA_KEY: {"grid_mode": "raman", "targets": []},
    })
    with pytest.raises(ValueError, match="needs prepared Raman targets"):
        prepare_acquisition(sequence, ExperimentExtensions(), [{"fixed": False}])
