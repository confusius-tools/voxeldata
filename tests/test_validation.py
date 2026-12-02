"""Modality-independent validation regressions.

Probe timing metadata, slice acquisition timing, and fUSI signal attributes are
intentionally excluded from the standalone data model.
"""

from typing import Any, cast

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


def test_validate_rejects_plain_arrays_and_non_dataarrays(
    plain_volume: xr.DataArray,
) -> None:
    """Validation needs a DataArray that carries a voxel-to-world index."""
    with pytest.raises(ValueError, match="VoxelToWorldIndex"):
        vd.validate_voxeldata(plain_volume)
    with pytest.raises(TypeError, match="xarray.DataArray"):
        vd.validate_voxeldata(cast(Any, plain_volume.values))


def test_validate_rejects_scalar_selected_voxel_dims(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A scalar-selected voxel dimension must be restored before validation."""
    with pytest.raises(ValueError, match="native voxel dimensions"):
        vd.validate_voxeldata(sample_voxeldata_3d.isel(k=0))


@pytest.mark.parametrize(
    "dims",
    [
        ("component", "j", "k", "i"),
        ("k", "component", "j", "i"),
        ("k", "j", "i", "component"),
    ],
)
def test_validate_rejects_dims_not_ending_with_voxel_block(
    sample_voxeldata_3d: xr.DataArray, dims: tuple[str, ...]
) -> None:
    """The native voxel dimensions must come last, in `(k, j, i)` order."""
    data = sample_voxeldata_3d.expand_dims(component=[0, 1])
    with pytest.raises(ValueError, match="dimensions must end with"):
        vd.validate_voxeldata(data.transpose(*dims))


@pytest.mark.parametrize("dim", ["k", "time", "component"])
def test_empty_dimensions_are_rejected(
    sample_voxeldata_3dt: xr.DataArray, dim: str
) -> None:
    """A zero-length dimension of any kind is named in the error."""
    data = sample_voxeldata_3dt.expand_dims(component=[0])
    with pytest.raises(ValueError, match=f"zero-length dimensions.*'{dim}'"):
        vd.validate_voxeldata(data.isel({dim: slice(0, 0)}))


def test_extra_dimensions_are_optional_and_can_be_forbidden(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Unlabelled extra dims are valid unless explicitly disallowed."""
    data = sample_voxeldata_3dt.expand_dims(region=["roi"]).drop_vars("region")
    vd.validate_voxeldata(data)
    with pytest.raises(ValueError, match="Unexpected dimensions"):
        vd.validate_voxeldata(data, allow_extra_dims=False)


@pytest.mark.parametrize(
    "values, message",
    [
        ([0, 0.5, np.nan, 1.5], "non-finite"),
        ([0, 0.5, np.inf, 1.5], "non-finite"),
        ([0, 0.5, 0.5, 1.5], "monotonic-increasing"),
        ([1.5, 1, 0.5, 0], "monotonic-increasing"),
        (np.array([3, 2, 1, 0], dtype=np.uint8), "monotonic-increasing"),
        (["a", "b", "c", "d"], "numeric"),
    ],
)
def test_invalid_time_coordinates(
    sample_voxeldata_3dt: xr.DataArray, values: list, message: str
) -> None:
    """Time must be numeric, finite, and strictly increasing."""
    data = sample_voxeldata_3dt.assign_coords(time=values)
    with pytest.raises(ValueError, match=message):
        vd.validate_voxeldata(data)


def test_time_requirement_rejects_absent_and_singleton_axes(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Requiring time needs a time dim with more than one point."""
    vd.validate_voxeldata(
        sample_voxeldata_3dt, require_time=True, require_uniform_time=True
    )
    with pytest.raises(ValueError, match="must have a 'time' dimension"):
        vd.validate_voxeldata(sample_voxeldata_3dt.isel(time=0), require_time=True)
    with pytest.raises(ValueError, match="more than one time point"):
        vd.validate_voxeldata(sample_voxeldata_3dt.isel(time=[0]), require_time=True)


@pytest.mark.parametrize("selector", ["space", "core", "all", "time", ("time",)])
def test_regular_spacing_selectors(
    sample_voxeldata_3dt: xr.DataArray, selector: str | tuple[str, ...]
) -> None:
    """The spacing check covers exactly the dims its selector names."""
    data = sample_voxeldata_3dt.assign_coords(time=[0.0, 0.5, 1.0, 1.8])
    if selector == "space":
        vd.validate_voxeldata(
            data, require_regular_spacing=True, regular_spacing_dims=selector
        )
    else:
        with pytest.raises(ValueError, match="must have regular spacing"):
            vd.validate_voxeldata(
                data, require_regular_spacing=True, regular_spacing_dims=selector
            )
    with pytest.raises(ValueError, match="uniformly spaced"):
        vd.validate_voxeldata(data, require_uniform_time=True)


def test_regular_spacing_rejects_unknown_dimensions(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A spacing selector must name dims present on the data."""
    with pytest.raises(ValueError, match="not present in data"):
        vd.validate_voxeldata(
            sample_voxeldata_3d,
            require_regular_spacing=True,
            regular_spacing_dims="unknown",
        )


def test_regular_spacing_skips_string_extra_coordinates(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Non-numeric labels of extra dims have no spacing to check."""
    data = sample_voxeldata_3dt.expand_dims(region=["left", "right"])
    vd.validate_voxeldata(
        data, require_regular_spacing=True, regular_spacing_dims="all"
    )


def test_irregular_voxel_labels_are_valid_but_spacing_is_undefined(
    sample_voxeldata_irregular: xr.DataArray,
) -> None:
    """Irregular voxel labels are valid until regular spacing is required."""
    vd.validate_voxeldata(sample_voxeldata_irregular)
    with pytest.raises(ValueError, match="must have regular spacing"):
        vd.validate_voxeldata(sample_voxeldata_irregular, require_regular_spacing=True)


def test_descending_spatial_coordinates_are_valid(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A flipped axis is valid, with positive spacing and a negative direction."""
    data = sample_voxeldata_3d.isel(i=slice(None, None, -1))
    vd.validate_voxeldata(data)
    assert data.vd.spacing["i"] == 3
    np.testing.assert_allclose(data.vd.direction, np.diag([1, 1, -1]))


@pytest.mark.parametrize(
    "values, message",
    [([0, 2, 1, 3], "strictly monotonic"), (["a", "b", "c", "d"], "numeric")],
)
def test_invalid_voxel_labels(
    sample_voxeldata_3d: xr.DataArray, values: list, message: str
) -> None:
    """Voxel labels must be numeric and strictly monotonic."""
    with pytest.raises(ValueError, match=message):
        vd.validate_voxeldata(sample_voxeldata_3d.assign_coords(i=values))


def test_missing_or_misshaped_dimension_coordinate(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Each voxel dim needs its own one-dimensional coordinate."""
    with pytest.raises(ValueError, match="Missing required coordinate"):
        vd.validate_voxeldata(sample_voxeldata_3d.drop_vars("i"))
    with pytest.raises(ValueError, match="1D dimension coordinate"):
        vd.validate_voxeldata(sample_voxeldata_3d.assign_coords(i=("j", [0, 1, 2])))


def test_dimension_names_must_be_strings(plain_volume: xr.DataArray) -> None:
    """Non-string dimension names are rejected."""
    with pytest.raises(ValueError, match="All dimensions must be strings"):
        vd.validate_voxeldata(xr.DataArray(plain_volume.values, dims=(1, "j", "i")))


@pytest.mark.parametrize("coord_dims", [("time", "view"), ("view", "time")])
@pytest.mark.parametrize(
    "failure, message",
    [
        ("string", "numeric"),
        ("nonfinite", "non-finite"),
        ("descending", "monotonic-increasing"),
    ],
)
def test_per_view_time_validation_uses_named_time_axis(
    sample_voxeldata_view_time: xr.DataArray,
    coord_dims: tuple[str, str],
    failure: str,
    message: str,
) -> None:
    """Per-view timestamps are checked along `time`, wherever that axis sits."""
    data = sample_voxeldata_view_time
    values = np.array([[0.0, 10.0], [0.5, 10.5], [1.0, 11.0]])
    if failure == "string":
        values = values.astype(str)
    elif failure == "nonfinite":
        values[1, 1] = np.nan
    else:
        values[:, 1] = values[::-1, 1]
    coord = xr.DataArray(values, dims=("time", "view")).transpose(*coord_dims)
    with pytest.raises(ValueError, match=message):
        vd.validate_voxeldata(data.assign_coords(time=coord))


@pytest.mark.parametrize("coord_dims", [("time", "view"), ("view", "time")])
def test_singleton_per_view_time_is_valid(
    sample_voxeldata_view_time: xr.DataArray, coord_dims: tuple[str, str]
) -> None:
    """A single time point per view has no ordering to violate."""
    data = sample_voxeldata_view_time.isel(time=[0])
    vd.validate_voxeldata(
        data.assign_coords(time=data.coords["time"].transpose(*coord_dims))
    )


@pytest.mark.parametrize(
    "failure, message",
    [("absent", "has no scalar coordinate"), ("nonscalar", "is not scalar")],
)
def test_canonicalize_rejects_unrecoverable_spatial_axis(
    plain_volume: xr.DataArray, failure: str, message: str
) -> None:
    """A dropped voxel dim cannot be restored without its scalar coordinate."""
    data = plain_volume.isel(j=0, drop=True)
    if failure == "nonscalar":
        data = data.assign_coords(j=("k", [0, 1]))
    with pytest.raises(ValueError, match=message):
        vd.canonicalize_voxeldata(data)


def test_canonicalize_restores_scalar_selected_dim_with_labels_and_attrs(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A scalar-selected voxel dimension returns as a labelled singleton axis."""
    data = sample_voxeldata_3d
    data.coords["j"].attrs["long_name"] = "native index"
    restored = vd.canonicalize_voxeldata(data.isel(j=2))
    assert restored.dims == ("k", "j", "i")
    np.testing.assert_array_equal(restored.coords["j"], [2])
    assert restored.coords["j"].attrs == {"long_name": "native index"}
    np.testing.assert_array_equal(
        restored.values[:, 0], [[8, 9, 10, 11], [20, 21, 22, 23]]
    )
    np.testing.assert_allclose(restored.coords["y"], 24)


@pytest.mark.parametrize("use_accessor", [False, True])
def test_canonicalize_validates_geometry_and_forwards_requirements(
    sample_voxeldata_3dt: xr.DataArray,
    plain_volume: xr.DataArray,
    use_accessor: bool,
) -> None:
    """Normalization always validates, including caller-specific requirements."""
    data = sample_voxeldata_3dt.isel(j=2)
    canonicalize = (
        data.vd.canonicalize
        if use_accessor
        else lambda **kwargs: vd.canonicalize_voxeldata(data, **kwargs)
    )
    result = canonicalize(
        require_time=True, require_uniform_time=True, require_dtype=np.floating
    )
    assert result.dims == ("time", "k", "j", "i")
    np.testing.assert_array_equal(
        result.values, sample_voxeldata_3dt.isel(j=[2]).values
    )
    with pytest.raises(TypeError, match="dtype"):
        canonicalize(require_dtype=np.integer)
    with pytest.raises(ValueError, match="time"):
        if use_accessor:
            data.isel(time=0).vd.canonicalize(require_time=True)
        else:
            vd.canonicalize_voxeldata(data.isel(time=0), require_time=True)
    with pytest.raises(ValueError, match="VoxelToWorldIndex"):
        if use_accessor:
            plain_volume.vd.canonicalize()
        else:
            vd.canonicalize_voxeldata(plain_volume)


def test_regular_spacing_uses_requested_spatial_tolerance():
    """The spacing tolerance is relative and applies to voxel dims."""
    data = vd.create_voxeldata([1, 2, 3], dims=("i",), i=[0, 10, 21], spacing=(1, 1, 1))
    data.vd.validate(require_regular_spacing=True, regular_spacing_tolerance=0.1)
    fine = vd.create_voxeldata(
        [1, 2, 3], dims=("i",), i=[0, 100, 201], spacing=(1, 1, 1)
    )
    with pytest.raises(ValueError, match="regular spacing"):
        fine.vd.validate(require_regular_spacing=True, regular_spacing_tolerance=0)
