"""Internal lookups of voxel-to-world geometry on DataArrays, shared across modules."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import xarray as xr

from voxeldata._affine import (
    fold_fixed_dims_into_affine,
    get_affine_axis_scalings,
    get_affine_direction_matrix,
)
from voxeldata._dims import TIME_DIM, VOXEL_DIMS, WORLD_DIMS
from voxeldata.coordinates import get_representative_step
from voxeldata.index import VoxelToWorldIndex, VoxelToWorldTransform, assign_index


def get_voxel_to_world_index(
    data: xr.DataArray | xr.Dataset,
) -> VoxelToWorldIndex | None:
    """Return the `VoxelToWorldIndex` attached to `data`, if any.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        DataArray, or Dataset of VoxelData arrays sharing one grid, to inspect.

    Returns
    -------
    VoxelToWorldIndex or None
        The index, or `None` if `data` carries no voxel-to-world geometry. `data`
        carries at most one: xarray only ever registers one index object per
        coordinate name, and [VoxelToWorldIndex][voxeldata.index.VoxelToWorldIndex]
        always wraps `z`/`y`/`x` jointly, so the same single object is simply
        registered three times.

    Raises
    ------
    ValueError
        If geometry dimensions or indexed labels no longer match the stored
        metadata, as can happen after unsupported geometry-axis reindexing.
    """
    for index in data.xindexes.values():
        if isinstance(index, VoxelToWorldIndex):
            transform = index._index.transform
            assert isinstance(transform, VoxelToWorldTransform)
            for dim, labels in transform.geometry_coords.items():
                if dim not in data.dims or data.sizes[dim] != len(labels):
                    raise ValueError(
                        f"Geometry dimension {dim!r} no longer matches the affine index."
                    )
                if dim in data.xindexes and not np.array_equal(
                    data.coords[dim].values, labels
                ):
                    raise ValueError(
                        f"Geometry coordinate {dim!r} no longer matches the "
                        "affine index. Relabel geometry dimensions with "
                        ".vd.assign_geometry_coords() rather than .assign_coords(), "
                        "and select or reorder them with .isel()/.sel() rather "
                        "than .reindex() or alignment."
                    )
            return index
    return None


def require_voxel_to_world_index(
    data: xr.DataArray | xr.Dataset,
) -> VoxelToWorldIndex:
    """Return the voxel-to-world index of `data`, which must have one.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        VoxelData array, or Dataset of VoxelData arrays sharing one grid.

    Returns
    -------
    VoxelToWorldIndex
        The attached index.

    Raises
    ------
    ValueError
        If `data` has no voxel-to-world index.
    """
    index = get_voxel_to_world_index(data)
    if index is None:
        raise ValueError(f"{type(data).__name__} must have a voxel-to-world index.")
    return index


def get_voxel_to_world_affine(data: xr.DataArray) -> npt.NDArray[np.float64]:
    """Return the voxel-to-world affine owned by the DataArray's index(es).

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    (W+1, M+1) numpy.ndarray or (*geometry_shape, W+1, M+1) numpy.ndarray
        Homogeneous affine mapping the DataArray's `M` active voxel dimensions to its
        `W` world coordinates, or a stack in the order recorded by
        [VoxelToWorldIndex.geometry_dims][voxeldata.index.VoxelToWorldIndex.geometry_dims].
        Square (`W == M`, the common case) unless a dimension was previously fixed by
        a scalar `isel` selection on oblique geometry (see
        [VoxelToWorldIndex.fixed_voxel_coords][voxeldata.index.VoxelToWorldIndex.fixed_voxel_coords]):
        its contribution is folded into the translation rather than dropped, which
        can leave a world coordinate depending on both active and fixed dimensions,
        making the affine genuinely rectangular.

    Raises
    ------
    ValueError
        If `data` does not carry voxel-to-world geometry.
    """
    index = require_voxel_to_world_index(data)
    return fold_fixed_dims_into_affine(
        index.voxel_to_world,
        VOXEL_DIMS,
        index.voxel_dims,
        index.fixed_voxel_coords,
    )


def get_voxel_to_world_units(data: xr.DataArray) -> str:
    """Return the physical unit shared by the DataArray's world coordinates.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    str
        Physical unit (e.g. `"mm"`) shared by every world coordinate (`z`/`y`/`x` are
        always expressed in the same unit, since they're derived jointly from one
        affine).

    Raises
    ------
    ValueError
        If `data` does not carry voxel-to-world geometry.
    """
    index = require_voxel_to_world_index(data)
    return index.units


def restore_voxel_to_world_index(data: xr.DataArray) -> xr.DataArray:
    """Rebuild voxel-to-world geometry for a dimension restored after being fixed.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray that may carry voxel-to-world geometry with a dimension fixed by a
        prior scalar `isel` selection, since restored as an array dimension (e.g. via
        `DataArray.expand_dims`).

    Returns
    -------
    xarray.DataArray
        `data` unchanged when there is nothing to restore. Otherwise a DataArray with
        geometry rebuilt for the restored dimension(s), exactly, from the untouched
        original affine (see
        [VoxelToWorldIndex.fixed_voxel_coords][voxeldata.index.VoxelToWorldIndex.fixed_voxel_coords]).
    """
    index = get_voxel_to_world_index(data)
    if index is None or not index.fixed_voxel_coords:
        return data
    return assign_index(
        data,
        index.voxel_to_world,
        units=index.units,
        geometry_dims=index.geometry_dims,
        transforms=index.named_transforms,
    )


def has_voxel_to_world_index(data: xr.DataArray) -> bool:
    """Return whether a DataArray is a VoxelData array.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray to inspect.

    Returns
    -------
    bool
        Whether `data` has a `VoxelToWorldIndex` attached. Every `VoxelToWorldIndex`
        always covers all of `voxeldata._dims.WORLD_DIMS`
        (`z`/`y`/`x`) jointly, and a fully-fixed one (every voxel dim scalar-`isel`'d
        away) is never attached in the first place -- xarray drops it, since
        `VoxelToWorldTransform.isel` returns `None` once no active dim remains -- so
        presence alone is the only real question.
    """
    return get_voxel_to_world_index(data) is not None


def require_single_geometry(data: xr.DataArray, context: str) -> None:
    """Require `data` to have one voxel-to-world affine, not a stack.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.
    context : str
        Short description of the calling operation, used in the error message
        (e.g. `"Computing the voxel-to-world origin"`).

    Raises
    ------
    ValueError
        If `data` does not carry voxel-to-world geometry, or if it has geometry
        dimensions.
    """
    index = require_voxel_to_world_index(data)
    if index.geometry_dims:
        raise ValueError(
            f"{context} requires a single geometry; select scalar values "
            f"for geometry dimensions {index.geometry_dims!r} first."
        )


def get_array_origin(data: xr.DataArray) -> dict[str, float]:
    """Return the world location of the first sampled voxel.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    dict[str, float]
        World origin keyed by world coordinate name.

    Raises
    ------
    ValueError
        If `data` carries geometry with named dependencies (a stacked affine); select a
        scalar values on all geometry dimensions first.

    Notes
    -----
    This returns the world location of array index `(0, ..., 0)`, i.e. the first
    sampled voxel, not necessarily the affine translation at voxel-space `(0, ..., 0)`.
    The two coincide only when the voxel coordinates themselves start at zero.
    """
    voxel_dims = tuple(dim for dim in VOXEL_DIMS if dim in data.dims)
    first_voxel = np.array(
        [
            np.float64(np.asarray(data.coords[dim].values)[0]).item()
            for dim in voxel_dims
        ]
        + [1.0],
        dtype=np.float64,
    )
    require_single_geometry(data, "Computing the voxel-to-world origin")
    affine = get_voxel_to_world_affine(data)
    origin = affine @ first_voxel
    return {name: np.float64(origin[i]).item() for i, name in enumerate(WORLD_DIMS)}


def get_array_spacing(data: xr.DataArray) -> dict[str, float | None]:
    """Return physical spacing between adjacent array positions along voxel axes.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    dict[str, float | None]
        World-space step lengths keyed by native voxel dimension. Retained voxel
        labels account for striding; irregular labels have undefined spacing.
    """
    voxel_dims = tuple(dim for dim in VOXEL_DIMS if dim in data.dims)
    active_voxel_coords = {dim: data.coords[dim].values for dim in voxel_dims}
    return get_voxel_to_world_spacings_from_coords(
        active_voxel_coords, get_voxel_to_world_affine(data)
    )


def get_voxel_to_world_direction_matrix(
    data: xr.DataArray,
) -> npt.NDArray[np.float64]:
    """Return the world-space direction matrix of a VoxelData array.

    The voxel-to-world affine maps voxel-space *coordinate values* to world space, so
    its own orientation says nothing about whether `data`'s voxel coordinate for a
    given dimension happens to run ascending or descending (e.g. after
    `da.isel(dim=slice(None, None, -1))`) -- dense array position always counts up
    from 0 regardless of the coordinate's own direction. This folds that sign in, so
    the returned direction matrix is expressed in dense-position terms: paired with
    [get_array_spacing][voxeldata.geometry.get_array_spacing]
    (a magnitude) and origin, it reconstructs a position-space affine that correctly
    represents a flipped voxel dimension, as SimpleITK's own `(origin, spacing,
    direction)` grid convention expects.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    (N, N) numpy.ndarray
        Unit direction vectors in world-space row order and voxel-space column
        order.

    Raises
    ------
    ValueError
        If `data` carries geometry with named dependencies (a stacked affine); select a
        scalar values on all geometry dimensions first.
    """
    require_single_geometry(data, "Computing the voxel-to-world direction matrix")
    affine = get_voxel_to_world_affine(data)
    direction = get_affine_direction_matrix(affine)
    voxel_dims = tuple(dim for dim in VOXEL_DIMS if dim in data.dims)
    label_signs = [
        -1.0
        if data.sizes[dim] > 1
        and data.coords[dim].values[1] < data.coords[dim].values[0]
        else 1.0
        for dim in voxel_dims
    ]
    return direction * np.asarray(label_signs)


def get_voxel_to_world_spacings_from_coords(
    active_voxel_coords: Mapping[str, npt.ArrayLike],
    voxel_to_world: npt.ArrayLike,
) -> dict[str, float | None]:
    """Return world spacing for regularly sampled voxel axes.

    Parameters
    ----------
    active_voxel_coords : mapping[str, array-like]
        Ordered mapping from voxel-space dimension name to its 1D coordinates.
    voxel_to_world : (N+1, N+1) numpy.ndarray
        Homogeneous affine mapping voxel space to world space.

    Returns
    -------
    dict[str, float | None]
        World spacing keyed by voxel-space dimension. Returns `None` only when the
        voxel-space coordinate is irregular. For singleton voxel axes, the spacing is
        inferred from one voxel-space unit along that affine column.
    """
    scalings = get_affine_axis_scalings(voxel_to_world, tuple(active_voxel_coords))
    spacings: dict[str, float | None] = {}
    for dim, values in active_voxel_coords.items():
        values_array = np.asarray(values, dtype=np.float64)
        step, approximate = get_representative_step(values_array)
        if approximate:
            spacings[dim] = None
        elif step is None:
            spacings[dim] = scalings[dim]
        else:
            spacings[dim] = abs(step) * scalings[dim]
    return spacings


def restore_scalar_voxel_dims(
    da: xr.DataArray, *, inplace: bool = False
) -> xr.DataArray:
    """Restore scalar-selected voxel dimensions before a geometry operation.

    Parameters
    ----------
    da : xarray.DataArray
        Array with voxel-to-world geometry.
    inplace : bool, default: False
        Whether the caller modifies `da` in place, which cannot add dimensions.

    Returns
    -------
    xarray.DataArray
        `da` unchanged when it has all native voxel dims, otherwise `da` with
        scalar-selected voxel dims restored as trailing singletons. Leading
        dimensions keep their order.

    Raises
    ------
    ValueError
        If voxel dims are missing and `inplace` is set, or the array cannot be
        canonicalized.
    """
    from voxeldata.validation import canonicalize_voxeldata

    if set(VOXEL_DIMS) <= set(da.dims):
        return da
    if inplace:
        raise ValueError("inplace=True needs all native voxel dims; use inplace=False.")
    return canonicalize_voxeldata(da)


def get_sampling_interval(data: xr.DataArray | xr.Dataset) -> float | None:
    """Return the sampling interval of a shared time coordinate.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        Data carrying a `time` coordinate.

    Returns
    -------
    float or None
        Median time interval, when every interval differs from it by at most 1%.
        Irregular sampling or fewer than two timestamps returns `None`.

    Raises
    ------
    ValueError
        If the time coordinate is missing, additional timestamp dependencies
        remain unselected, or timestamps are not finite, real, and strictly
        increasing.
    """
    if TIME_DIM not in data.coords:
        raise ValueError(f"{type(data).__name__} must have a 'time' coordinate.")
    time = data.coords[TIME_DIM]
    if time.dims not in ((), (TIME_DIM,)):
        raise ValueError("Timestamp dependencies must be selected before computing dt.")
    values = np.asarray(time.values)
    if (
        values.dtype.kind not in "iuf"
        or not np.all(np.isfinite(values))
        or np.any(values.reshape(-1)[1:] <= values.reshape(-1)[:-1])
    ):
        raise ValueError(
            "'time' coordinate must be finite, real, and strictly increasing."
        )
    if values.size < 2:
        return None
    intervals = np.diff(values.astype(np.float64))
    interval = float(np.median(intervals))
    return interval if np.allclose(intervals, interval, rtol=1e-2, atol=0.0) else None
