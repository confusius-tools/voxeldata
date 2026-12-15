"""The `.vd` accessor on Datasets moves the shared grid of every variable at once."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

import voxeldata as vd


@pytest.fixture
def atlas(
    sample_voxeldata_views: xr.DataArray, transforms: dict[str, np.ndarray]
) -> xr.Dataset:
    """Return a cropped Dataset of two grids with nonspatial variables.

    Parameters
    ----------
    sample_voxeldata_views : xarray.DataArray
        Two labelled grids with separate geometry.
    transforms : dict[str, numpy.ndarray]
        Noncommuting space transforms.

    Returns
    -------
    xarray.Dataset
        Template and annotation sharing one grid cropped along `i`, a
        per-column label variable, and a scalar name.
    """
    template = sample_voxeldata_views.vd.assign_transforms(transforms)
    dataset = xr.Dataset(
        {"template": template, "annotation": (template > 20).astype(int)}
    ).isel(i=slice(1, None))
    dataset["column_label"] = ("i", np.array([0, 1, 1]))
    dataset["name"] = "atlas"
    return dataset


GRID_OPERATIONS: dict[str, Callable[[Any], xr.DataArray | xr.Dataset]] = {
    "translate": lambda a: a.translate([1.0, -2.0, 3.0]),
    "rotate": lambda a: a.rotate(30.0, "x"),
    "zoom": lambda a: a.zoom([2.0, 1.0, 0.5]),
    "flip": lambda a: a.flip("yx"),
    "permute": lambda a: a.permute("xzy"),
    "apply_affine": lambda a: a.apply_affine(
        np.stack([np.eye(4), np.diag([1.0, 2.0, 3.0, 1.0])])
    ),
    "translate_then_rotate": lambda a: a.translate([1.0, 0.0, 0.0]).vd.rotate(
        90.0, "z", center=[0.0, 0.0, 0.0]
    ),
    "set_world_space": lambda a: a.set_world_space("lab"),
    "convert_world_units": lambda a: a.convert_world_units("um"),
    "set_world_units": lambda a: a.set_world_units("cm"),
    "assign_transforms": lambda a: a.assign_transforms(
        scanner=np.diag([2.0, 2.0, 2.0, 1.0])
    ),
    "drop_transforms": lambda a: a.drop_transforms("atlas"),
    "set_voxel_to_world": lambda a: a.set_voxel_to_world(np.eye(4), transforms={}),
    "assign_geometry_coords": lambda a: a.assign_geometry_coords(view=[1, 2]),
    "reindex_voxels": lambda a: a.reindex_voxels(),
}
"""Geometry operations applied through either accessor."""


@pytest.mark.parametrize(
    "operation", GRID_OPERATIONS.values(), ids=list(GRID_OPERATIONS)
)
def test_dataset_operations_match_each_variable(
    atlas: xr.Dataset, operation: Callable[[Any], Any]
) -> None:
    """Moving a Dataset moves every spatial variable like moving it alone."""
    result = operation(atlas.vd)
    expected = operation(atlas["template"].vd)

    for name in ("template", "annotation"):
        variable = result[name]
        for dim in ("z", "y", "x"):
            assert_allclose(variable[dim].values, expected[dim].values)
        for dim in ("view", "k", "j", "i"):
            assert_array_equal(variable[dim].values, expected[dim].values)
        assert variable.vd.world_units == expected.vd.world_units
        assert variable.vd.transforms.keys() == expected.vd.transforms.keys()
        for space, transform in expected.vd.transforms.items():
            assert_allclose(variable.vd.transforms[space], transform)
        assert np.shares_memory(variable.values, atlas[name].values)
    assert result["template"].xindexes["z"] is result["annotation"].xindexes["z"]
    # Nonspatial variables keep their samples; shared voxel labels follow the grid.
    assert result["column_label"].dims == ("i",)
    assert_array_equal(result["column_label"].values, atlas["column_label"].values)
    assert_array_equal(result["i"].values, expected["i"].values)
    xr.testing.assert_identical(result["name"], atlas["name"])


def test_dataset_properties_match_its_variables(
    sample_voxeldata_3dt: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Geometry properties read the grid shared by every variable."""
    signal = sample_voxeldata_3dt.vd.assign_transforms(transforms)
    dataset = xr.Dataset({"signal": signal, "mean": signal.mean("time")})

    for name in (
        "voxel_to_world",
        "origin",
        "spacing",
        "world_units",
        "dt",
        "direction",
        "bounding_box",
        "geometry_center",
        "geometry_dims",
        "is_axis_aligned",
    ):
        np.testing.assert_equal(getattr(dataset.vd, name), getattr(signal.vd, name))
    np.testing.assert_equal(dict(dataset.vd.transforms), dict(signal.vd.transforms))
    assert dataset.vd.index.equals(signal.vd.index)


def test_dataset_without_geometry_is_rejected(plain_volume: xr.DataArray) -> None:
    """A Dataset without a voxel-to-world index has no geometry to read or move."""
    dataset = plain_volume.to_dataset()

    with pytest.raises(ValueError, match="Dataset must have a voxel-to-world index"):
        dataset.vd.translate([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Dataset must have a voxel-to-world index"):
        _ = dataset.vd.spacing


def test_dataset_inplace_moves_the_original(atlas: xr.Dataset) -> None:
    """In-place operations return the original Dataset, moved."""
    expected = atlas.vd.rotate(45.0, "y")

    result = atlas.vd.rotate(45.0, "y", inplace=True)

    assert result is atlas
    for dim in ("z", "y", "x"):
        assert_allclose(atlas["annotation"][dim].values, expected[dim].values)


def test_dataset_restores_scalar_selected_voxel_dims_on_spatial_variables(
    atlas: xr.Dataset,
) -> None:
    """Scalar-selected voxel dims return on spatial variables only."""
    selected = atlas.isel(k=1)

    result = selected.vd.translate([1.0, 0.0, 0.0])
    expected = selected["template"].vd.translate([1.0, 0.0, 0.0])

    assert result["template"].dims == expected.dims == ("view", "k", "j", "i")
    assert_array_equal(result["k"].values, [1])
    for dim in ("z", "y", "x"):
        assert_allclose(result["annotation"][dim].values, expected[dim].values)
    assert result["column_label"].dims == ("i",)
    assert result["name"].dims == ()
    with pytest.raises(ValueError, match="inplace=True needs all native voxel dims"):
        selected.vd.translate([1.0, 0.0, 0.0], inplace=True)
    with pytest.raises(ValueError, match="no scalar coordinate 'k'"):
        selected.drop_vars("k").vd.translate([1.0, 0.0, 0.0])


def test_dataset_canonicalize_restores_and_validates(atlas: xr.Dataset) -> None:
    """Canonicalization restores voxel dims and places them last."""
    selected = atlas.isel(j=0).transpose("i", ...)

    result = selected.vd.canonicalize()

    expected = selected["template"].vd.canonicalize()
    assert result["template"].dims == expected.dims
    assert result["annotation"].dims == expected.dims
    for dim in ("z", "y", "x"):
        assert_allclose(result["template"][dim].values, expected[dim].values)
    assert result["column_label"].dims == ("i",)


def test_dataset_validate_requires_spatial_variables_with_geometry(
    atlas: xr.Dataset,
) -> None:
    """Validation checks every spatial variable and its geometry dimensions."""
    atlas.vd.validate()
    # Positional assignment adds a variable without the `view` geometry dimension.
    partial = atlas.assign(flat=atlas["template"].isel(view=0).variable)

    with pytest.raises(
        ValueError, match=r"'flat' lacks geometry dimensions \['view'\]"
    ):
        partial.vd.validate()
    with pytest.raises(ValueError, match="no variable with every voxel dimension"):
        atlas.drop_vars(["template", "annotation"]).vd.validate()
    # Options apply to each variable: the float template fails an integer check.
    with pytest.raises(TypeError, match="float64"):
        atlas.vd.validate(require_dtype=np.integer)


def test_dataset_accessor_mirrors_array_geometry_methods() -> None:
    """Every array accessor member but extraction is available on Datasets."""
    array_members = {n for n in dir(vd.VoxelDataAccessor) if not n.startswith("_")}
    dataset_members = {
        n for n in dir(vd.VoxelDataDatasetAccessor) if not n.startswith("_")
    }

    assert dataset_members <= array_members
    assert array_members - dataset_members == {
        "extract_with_mask",
        "extract_with_labels",
        "unmask",
    }


def test_dataset_reference_arguments(atlas: xr.Dataset) -> None:
    """Datasets serve as references for relabeling and relative transforms."""
    relabeled = atlas.vd.reindex_voxels().vd.reindex_voxels_like(atlas)
    for dim in ("i", "z", "y", "x"):
        assert_allclose(
            relabeled["template"][dim].values, atlas["template"][dim].values
        )

    single = atlas.isel(view=0)
    moved = single.vd.translate([1.0, 2.0, 3.0])
    assert_allclose(
        single.vd.get_relative_transform(moved, via="lab"),
        single["template"].vd.get_relative_transform(moved["template"], via="lab"),
    )


def test_dataset_operations_do_not_compute_lazy_samples(
    atlas: xr.Dataset, make_uncomputable_signal: Callable[[tuple[int, ...]], Any]
) -> None:
    """Moving a Dataset never evaluates its samples."""
    template = atlas["template"]
    lazy = atlas.assign(
        template=template.copy(data=make_uncomputable_signal(template.shape))
    )

    result = lazy.isel(k=0).vd.rotate(10.0, "z").vd.reindex_voxels()

    assert result["template"].chunks is not None


def test_moved_dataset_round_trips_through_zarr(
    atlas: xr.Dataset, tmp_path: Path
) -> None:
    """A moved Dataset saves and loads with its new geometry and transforms."""
    pytest.importorskip("zarr")
    # Saving rejects variables with only some voxel dimensions.
    moved = (
        atlas.drop_vars("column_label")
        .vd.rotate(30.0, "x")
        .vd.convert_world_units("um")
    )
    path = tmp_path / "atlas.zarr"

    vd.save(moved, path)
    loaded = vd.load_dataset(path)

    assert_allclose(loaded.vd.voxel_to_world, moved.vd.voxel_to_world)
    assert loaded.vd.world_units == "um"
    for space, transform in moved.vd.transforms.items():
        assert_allclose(loaded.vd.transforms[space], transform)
    assert_array_equal(loaded["annotation"].values, moved["annotation"].values)
