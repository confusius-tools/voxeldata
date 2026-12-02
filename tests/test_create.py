"""Constructor cases for modality-independent voxel data."""

from typing import Any

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


@pytest.mark.parametrize(
    "dims, shape, expected_shape",
    [(("i",), (4,), (1, 1, 4)), (("j", "i"), (3, 4), (1, 3, 4))],
)
def test_missing_spatial_axes_are_padded(
    dims: tuple[str, ...], shape: tuple[int, ...], expected_shape: tuple[int, ...]
) -> None:
    """Missing voxel dims are added as leading singleton axes at world zero."""
    values = np.arange(np.prod(shape)).reshape(shape)
    result = vd.create_voxeldata(values, dims=dims, spacing=(1, 2, 3))
    assert result.dims == ("k", "j", "i")
    assert result.shape == expected_shape
    np.testing.assert_array_equal(result.values.reshape(-1), values.reshape(-1))
    np.testing.assert_allclose(result.coords["z"], 0)
    np.testing.assert_allclose(result.coords["x"].isel(k=0, j=0), [0, 3, 6, 9])


def test_numpy_input_is_not_copied(plain_volume: xr.DataArray) -> None:
    """The constructor wraps the caller's array rather than copying it."""
    values = plain_volume.values
    result = vd.create_voxeldata(values, dims=("k", "j", "i"), spacing=(1, 2, 3))
    assert np.shares_memory(result.values, values)


def test_constructor_reorders_data_not_just_dimension_names(
    view_affines: np.ndarray,
) -> None:
    """Voxel dims move last together with their samples; leading order is kept."""
    values = np.arange(4 * 2 * 3 * 2 * 2 * 3).reshape(4, 2, 3, 2, 2, 3)
    result = vd.create_voxeldata(
        values,
        dims=("i", "component", "j", "view", "k", "time"),
        extra_coords={"component": ["a", "b"], "view": [10, 20]},
        dt=0.5,
        voxel_to_world=view_affines,
        geometry_dims=("view",),
    )
    assert result.dims == ("component", "view", "time", "k", "j", "i")
    np.testing.assert_array_equal(
        result.values, np.transpose(values, (1, 3, 5, 4, 2, 0))
    )
    assert (
        result.isel(component=1, view=1, time=2, k=1, j=2, i=3).item()
        == values[3, 1, 2, 1, 1, 2]
    )


@pytest.mark.parametrize(
    "direction, expected_affine, expected_point",
    [
        (None, [[1, 0, 0, 4], [0, 2, 0, 5], [0, 0, 3, 6], [0, 0, 0, 1]], [5, 9, 15]),
        (
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 2, 0, 4], [1, 0, 0, 5], [0, 0, 3, 6], [0, 0, 0, 1]],
            [8, 6, 15],
        ),
    ],
    ids=["axis-aligned", "permuted"],
)
def test_spacing_origin_and_direction_compose_into_affine(
    plain_volume: xr.DataArray,
    direction: list[list[int]] | None,
    expected_affine: list[list[int]],
    expected_point: list[int],
) -> None:
    """The affine is `direction @ diag(spacing)` plus the origin, in millimetres."""
    data = vd.create_voxeldata(
        plain_volume.values,
        dims=("k", "j", "i"),
        spacing=(1, 2, 3),
        origin=(4, 5, 6),
        direction=direction,
    )
    assert vd.has_voxel_to_world_index(data)
    assert vd.get_voxel_to_world_units(data) == "mm"
    np.testing.assert_allclose(vd.get_voxel_to_world_affine(data), expected_affine)
    point = data.isel(k=1, j=2, i=3)
    np.testing.assert_allclose(
        [point.coords[d].item() for d in ("z", "y", "x")], expected_point
    )


def test_time_coordinate_is_generated_from_dt_and_t0() -> None:
    """Without explicit timestamps, `dt` and `t0` define a time axis in seconds."""
    data = vd.create_voxeldata(
        np.zeros((3, 2, 2, 2)),
        dims=("time", "k", "j", "i"),
        dt=0.5,
        t0=1.0,
        spacing=(1.0, 1.0, 1.0),
    )
    np.testing.assert_allclose(data.coords["time"].values, [1.0, 1.5, 2.0])
    assert data.coords["time"].attrs["units"] == "s"


def test_constructor_preserves_coordinate_attrs_and_metadata(
    plain_volume: xr.DataArray, voxel_affine: np.ndarray
) -> None:
    """Coordinate attributes, name, and a copy of the attributes are attached."""
    attrs = {"description": "test volume", "units": "a.u."}
    data = vd.create_voxeldata(
        plain_volume.values,
        dims=("k", "j", "i"),
        k=xr.DataArray([2, 4], dims="k", attrs={"long_name": "native index"}),
        voxel_to_world=voxel_affine,
        name="intensity",
        attrs=attrs,
    )
    assert data.name == "intensity"
    assert data.attrs == attrs
    assert data.coords["k"].attrs == {"long_name": "native index"}
    np.testing.assert_allclose(data.coords["z"].isel(j=0, i=0), [12, 14])
    data.attrs["description"] = "changed"
    assert attrs["description"] == "test volume"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "spacing or voxel_to_world"),
        ({"spacing": (1, 2)}, "length 3"),
        ({"spacing": (0, 2, 3)}, "positive and finite"),
        ({"spacing": (1, np.inf, 3)}, "positive and finite"),
        ({"spacing": (1, 2, 3), "origin": (0, np.nan, 0)}, "finite"),
        ({"spacing": (1, 2, 3), "origin": (0, 0)}, "origin must have length 3"),
        ({"spacing": (1, 2, 3), "direction": np.eye(2)}, "shape"),
        (
            {"spacing": (1, 2, 3), "direction": np.diag([1, np.inf, 1])},
            "direction must contain finite",
        ),
        ({"voxel_to_world": np.eye(4), "spacing": (1, 2, 3)}, "mutually exclusive"),
        (
            {"voxel_to_world": np.stack([np.eye(4)] * 2), "origin": (0, 0, 0)},
            "mutually exclusive",
        ),
        ({"voxel_to_world": np.eye(3)}, "shape"),
        ({"voxel_to_world": np.diag([1, 1, 1, 2])}, "homogeneous"),
    ],
)
def test_invalid_constructor_geometry(
    plain_volume: xr.DataArray, kwargs: dict[str, Any], message: str
) -> None:
    """Inconsistent, non-finite, or misshaped geometry arguments are rejected."""
    with pytest.raises(ValueError, match=message):
        vd.create_voxeldata(plain_volume.values, dims=("k", "j", "i"), **kwargs)


@pytest.mark.parametrize(
    "dims, kwargs, message",
    [
        (("k", "k", "i"), {}, "must not contain duplicate"),
        (("j", "i"), {}, "Length of dims"),
        (("z", "y", "x"), {}, "must use native voxel names"),
        (("k", "j", "i"), {"time": [0.0]}, "requires a 'time' dimension"),
        (("time", "j", "i"), {}, "Spacing for dimension 'time' is required"),
    ],
)
def test_invalid_constructor_dims(
    plain_volume: xr.DataArray,
    dims: tuple[str, ...],
    kwargs: dict[str, Any],
    message: str,
) -> None:
    """Dims must be unique voxel or nonspatial names, and time needs a sampling."""
    with pytest.raises(ValueError, match=message):
        vd.create_voxeldata(plain_volume.values, dims=dims, spacing=(1, 2, 3), **kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"k": [0]}, "1D with length"),
        ({"extra_coords": {"time": [0]}}, "must not include core"),
        ({"extra_coords": {"x": [0, 1, 2, 3]}}, "must not include core"),
        ({"i": [0, 1, 1, 3]}, "strictly monotonic"),
    ],
)
def test_invalid_constructor_coordinates(
    plain_volume: xr.DataArray, kwargs: dict[str, Any], message: str
) -> None:
    """Voxel labels fit their axis and are monotonic; core and world names are not extra."""
    with pytest.raises(ValueError, match=message):
        vd.create_voxeldata(
            plain_volume.values, dims=("k", "j", "i"), spacing=(1, 2, 3), **kwargs
        )
