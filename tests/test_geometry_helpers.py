"""Public geometry helper contracts, independent of acquisition semantics.

These regressions are maintained here rather than in downstream re-export tests.
"""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import voxeldata as vd
from voxeldata.geometry import (
    VoxelToWorldTransform,
    get_affine_axis_scalings,
    get_affine_direction_matrix,
    get_voxel_to_world_affine,
    get_voxel_to_world_spacings_from_coords,
    get_voxel_to_world_spatial_dims,
    has_axis_aligned_voxel_to_world_index,
)


def test_affine_geometry_helpers_extract_scalings_and_orientation() -> None:
    """Affine geometry helpers expose the linear part in world-space form."""
    voxel_to_world = np.array(
        [
            [2.0, 1.0, 0.0, 10.0],
            [0.0, 3.0, 0.0, 20.0],
            [0.0, 0.0, 4.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    scalings = get_affine_axis_scalings(voxel_to_world, ("k", "j", "i"))
    assert scalings.keys() == {"k", "j", "i"}
    assert_allclose(scalings["k"], 2.0)
    assert_allclose(scalings["j"], np.sqrt(10.0))
    assert_allclose(scalings["i"], 4.0)
    expected_orientation = np.array(
        [
            [1.0, 1.0 / np.sqrt(10.0), 0.0],
            [0.0, 3.0 / np.sqrt(10.0), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert_allclose(get_affine_direction_matrix(voxel_to_world), expected_orientation)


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
    voxel_to_world = np.diag([0.4, 3.0, 5.0, 1.0])

    spacing = get_voxel_to_world_spacings_from_coords(voxel_coords, voxel_to_world)

    assert spacing == expected


def test_array_geometry_helpers_account_for_cropped_and_strided_labels(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Array origin and spacing describe world sampling, not integer positions."""
    data = sample_voxeldata_3d.isel(k=slice(1, 2), i=slice(None, None, -2))
    assert vd.get_array_origin(data) == {"z": 11.0, "y": 20.0, "x": 39.0}
    assert vd.get_array_spacing(data) == {"k": 1.0, "j": 2.0, "i": 6.0}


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


def test_get_voxel_to_world_affine_raises_without_index(
    plain_volume: xr.DataArray,
) -> None:
    """`get_voxel_to_world_affine` rejects a DataArray without a voxel-to-world index."""
    with pytest.raises(ValueError, match="must have a voxel-to-world index"):
        get_voxel_to_world_affine(plain_volume)


def test_has_axis_aligned_voxel_to_world_index_false_without_index(
    plain_volume: xr.DataArray,
) -> None:
    """A plain DataArray is not axis-aligned: it has no geometry at all."""
    assert has_axis_aligned_voxel_to_world_index(plain_volume) is False


def test_get_voxel_to_world_spatial_dims_falls_back_without_index(
    plain_volume: xr.DataArray,
) -> None:
    """Without an index, the native voxel dims present on the array are returned."""
    assert get_voxel_to_world_spatial_dims(plain_volume.isel(j=0)) == ("k", "i")
