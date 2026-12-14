"""Geometry read through the accessor, and the index transform's own contracts."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import voxeldata as vd
from voxeldata.index import VoxelToWorldTransform


def test_spacing_and_direction_split_an_oblique_affine() -> None:
    """Spacing is each affine column's norm; direction is the normalized column."""
    voxel_to_world = np.array(
        [
            [2.0, 1.0, 0.0, 10.0],
            [0.0, 3.0, 0.0, 20.0],
            [0.0, 0.0, 4.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    data = vd.create_voxeldata(
        np.zeros((2, 3, 4)), dims=("k", "j", "i"), voxel_to_world=voxel_to_world
    )
    assert data.vd.spacing.keys() == {"k", "j", "i"}
    assert_allclose(data.vd.spacing["k"], 2.0)
    assert_allclose(data.vd.spacing["j"], np.sqrt(10.0))
    assert_allclose(data.vd.spacing["i"], 4.0)
    expected_orientation = np.array(
        [
            [1.0, 1.0 / np.sqrt(10.0), 0.0],
            [0.0, 3.0 / np.sqrt(10.0), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert_allclose(data.vd.direction, expected_orientation)


@pytest.mark.parametrize(
    "voxel_coords, expected",
    [
        (
            {"k": [0], "j": [0, 2, 4], "i": [0, 1, 2, 3]},
            {"k": 0.4, "j": 6.0, "i": 5.0},
        ),
        (
            {"k": [0, 1, 2], "j": [0, 2, 4], "i": [0, 1, 3, 4]},
            {"k": 0.4, "j": 6.0, "i": None},
        ),
    ],
    ids=["singleton", "irregular"],
)
def test_get_world_spacings_scale_voxel_label_steps_by_affine_column_norms(
    voxel_coords: dict[str, list[int]], expected: dict[str, float | None]
) -> None:
    """A singleton axis has unit label step; an irregular axis has no spacing."""
    data = vd.create_voxeldata(
        np.zeros(tuple(len(labels) for labels in voxel_coords.values())),
        dims=("k", "j", "i"),
        voxel_to_world=np.diag([0.4, 3.0, 5.0, 1.0]),
        k=voxel_coords["k"],
        j=voxel_coords["j"],
        i=voxel_coords["i"],
    )

    assert data.vd.spacing == expected


def test_array_geometry_helpers_account_for_cropped_and_strided_labels(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Array origin and spacing describe world sampling, not integer positions."""
    data = sample_voxeldata_3d.isel(k=slice(1, 2), i=slice(None, None, -2))
    assert data.vd.origin == {"z": 11.0, "y": 20.0, "x": 39.0}
    assert data.vd.spacing == {"k": 1.0, "j": 2.0, "i": 6.0}


def test_voxel_to_world_transform_rejects_invalid_construction() -> None:
    """`VoxelToWorldTransform` validates its constructor arguments."""
    valid_coords = {"k": np.arange(2), "j": np.arange(3), "i": np.arange(4)}

    with pytest.raises(ValueError, match="at least one active dim"):
        VoxelToWorldTransform({}, np.eye(4))

    with pytest.raises(ValueError, match="must exactly cover"):
        VoxelToWorldTransform({"j": np.arange(3), "i": np.arange(4)}, np.eye(3))

    with pytest.raises(ValueError, match="must exactly cover"):
        VoxelToWorldTransform(
            {**valid_coords, "t": np.arange(2.0)},
            np.eye(5),
        )

    with pytest.raises(ValueError, match="must be 1D"):
        VoxelToWorldTransform(
            {"k": np.arange(2), "j": np.arange(3), "i": np.zeros((2, 2))}, np.eye(4)
        )

    with pytest.raises(ValueError, match=r"must have shape \(4, 4\)"):
        VoxelToWorldTransform(valid_coords, np.eye(3))
