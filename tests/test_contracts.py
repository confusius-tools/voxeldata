"""Cross-cutting contracts: ownership, units, scalar-selected axes, and metadata."""

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


def test_grids_with_different_units_are_not_equal(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Numerically equal affines in different units describe different grids."""
    other = sample_voxeldata_3d.vd.set_world_units("m")

    assert not sample_voxeldata_3d.vd.index.equals(other.vd.index)
    with pytest.raises(ValueError, match="units"):
        sample_voxeldata_3d + other
    with pytest.raises(ValueError, match="units"):
        xr.concat(
            [
                sample_voxeldata_3d.expand_dims(time=[0.0]),
                other.expand_dims(time=[1.0]),
            ],
            dim="time",
            join="outer",
        )


def test_index_equality_rejects_foreign_indexes(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Only another voxel-to-world index can equal one."""
    assert not sample_voxeldata_3d.vd.index.equals(sample_voxeldata_3d.xindexes["k"])


def test_created_geometry_does_not_alias_caller_matrices(
    plain_volume: xr.DataArray, voxel_affine: np.ndarray
) -> None:
    """Mutating input matrices after construction leaves the array untouched."""
    affine = voxel_affine.copy()
    frame = np.eye(4)
    data = vd.create_voxeldata(
        plain_volume.values,
        dims=("k", "j", "i"),
        voxel_to_world=affine,
        affines={"lab": frame},
    )

    affine[:3, 3] += 100.0
    frame[0, 3] = 7.0

    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}
    np.testing.assert_array_equal(data.vd.affines["lab"], np.eye(4))


def test_returned_frames_do_not_alias_the_index(
    sample_voxeldata_3d: xr.DataArray, named_affines: dict[str, np.ndarray]
) -> None:
    """Editing matrices read from an array or its slice changes neither."""
    data = sample_voxeldata_3d.vd.set_affine("lab", named_affines["lab"])
    expected = named_affines["lab"].copy()

    data.isel(i=slice(0, 2)).vd.affines["lab"][0, 3] = 99.0
    data.vd.affines["lab"][1, 3] = 99.0
    data.vd.voxel_to_world[2, 3] = 99.0

    np.testing.assert_array_equal(data.vd.affines["lab"], expected)
    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}
