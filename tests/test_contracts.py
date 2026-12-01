"""Cross-cutting contracts: ownership, units, scalar-selected axes, and metadata."""

import pytest
import xarray as xr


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
