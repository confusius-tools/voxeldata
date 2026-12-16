"""Masked voxel reconstruction."""

from typing import Any

import numpy as np
import xarray as xr

from voxeldata._lookup import get_voxel_to_world_affine, get_voxel_to_world_units
from voxeldata.index import assign_index
from voxeldata.masks import check_mask_dtype
from voxeldata.validation import canonicalize_voxeldata


def _scatter_block(
    block: Any, gather: np.ndarray, spatial_shape: tuple[int, ...], fill_value: float
) -> Any:
    """Place one block of samples on the full grid.

    Parameters
    ----------
    block : Any
        `(..., space)` NumPy or CuPy array of samples.
    gather : numpy.ndarray
        Flat grid-sized index of each voxel's sample, pointing past the last
        sample for voxels outside the mask.
    spatial_shape : tuple[int, ...]
        Shape of the mask grid.
    fill_value : float
        Value assigned outside the mask, representable in the block dtype.

    Returns
    -------
    Any
        `(..., *spatial_shape)` array on the block's backend and device.
    """
    # np.pad dispatches to the block's backend, creating the fill sample on its device.
    pad_width = [(0, 0)] * (block.ndim - 1) + [(0, 1)]
    padded = np.pad(block, pad_width, constant_values=fill_value)
    return padded[..., gather].reshape(*block.shape[:-1], *spatial_shape)


def unmask(
    signals: Any,
    mask: xr.DataArray,
    new_dims: list[str] | None = None,
    new_dims_coords: dict[str, np.ndarray] | None = None,
    attrs: dict | None = None,
    fill_value: float = 0.0,
) -> xr.DataArray:
    """Reconstruct a voxel grid from samples and their original spatial mask.

    Parameters
    ----------
    signals : array or xarray.DataArray
        Samples shaped `(..., space)`, one value per selected mask voxel, as a
        NumPy, CuPy, or Dask array or a DataArray wrapping one. A
        DataArray must have `space` last; its name, attributes, and every
        coordinate that does not depend on `space` are preserved.
    mask : xarray.DataArray
        Boolean or binary numeric VoxelData mask. Supplies native voxel labels,
        any extra feature axes, units, geometry dependencies, and space transforms.
    new_dims : list[str], optional
        Leading dimension names for array input. If not provided, use `dim_0`,
        `dim_1`, and so on. Ignored for DataArray input.
    new_dims_coords : dict[str, numpy.ndarray], optional
        Leading dimension coordinates for array input. Missing coordinates use
        zero-based positions. Ignored for DataArray input.
    attrs : dict, optional
        Attributes to attach to the reconstructed array. If not provided, a
        DataArray's own attributes are kept and array input gets none.
    fill_value : float, default: 0.0
        Value assigned outside the mask. It must be representable in the signal
        dtype; convert integer signals to float before filling with NaN.

    Returns
    -------
    xarray.DataArray
        Samples restored into the mask's complete grid, including extra feature
        axes, on the signals' array backend and device. Geometry dependencies and
        space transforms are supplied by the mask.

    Raises
    ------
    TypeError
        If signals have an unsupported type or the mask is not boolean/binary.
    ValueError
        If mask geometry or dimensions are invalid, signal count does not match,
        leading dimension names/coordinates are inconsistent, or `fill_value`
        cannot be represented in the signal dtype.

    Notes
    -----
    Only the mask is read into NumPy. Dask-backed signals stay lazy: `space` is
    merged into one chunk, and each output chunk holds the full grid for one chunk
    of the leading dimensions, so it is larger than its input chunk by the ratio
    of grid voxels to mask voxels. Rechunk the leading dimensions first if that is
    too large. Mask and signal sample ordering must correspond; a `space` MultiIndex is not
    used to realign samples automatically.
    """
    mask = canonicalize_voxeldata(mask, allow_extra_dims=True)
    check_mask_dtype(mask, "mask")
    mask_flat = mask.to_numpy().ravel() != 0
    n_voxels_mask = int(np.count_nonzero(mask_flat))

    if hasattr(signals, "ndim") and not isinstance(signals, xr.DataArray):
        if signals.ndim == 0:
            raise ValueError("signals must have a sample dimension, not a scalar.")
        if signals.shape[-1] != n_voxels_mask:
            raise ValueError(
                f"Last dimension of signals ({signals.shape[-1]}) doesn't match "
                f"number of masked voxels ({n_voxels_mask})"
            )

        n_leading_dims = signals.ndim - 1

        if new_dims is not None:
            if len(new_dims) != n_leading_dims:
                raise ValueError(
                    f"Length of new_dims ({len(new_dims)}) doesn't match "
                    f"number of leading dimensions ({n_leading_dims})"
                )
            dim_names = new_dims
        else:
            dim_names = [f"dim_{i}" for i in range(n_leading_dims)]

        coords = {"space": np.arange(n_voxels_mask)}
        if new_dims_coords is not None:
            for dim in dim_names:
                if dim in new_dims_coords:
                    coord_array = new_dims_coords[dim]
                    dim_idx = dim_names.index(dim)
                    if len(coord_array) != signals.shape[dim_idx]:
                        raise ValueError(
                            f"Coordinate array for '{dim}' has length {len(coord_array)} "
                            f"but dimension has size {signals.shape[dim_idx]}"
                        )
                    coords[dim] = coord_array
                else:
                    dim_idx = dim_names.index(dim)
                    coords[dim] = np.arange(signals.shape[dim_idx])
        else:
            for i, dim in enumerate(dim_names):
                coords[dim] = np.arange(signals.shape[i])

        all_dims = dim_names + ["space"]
        signals = xr.DataArray(signals, dims=all_dims, coords=coords)
    elif isinstance(signals, xr.DataArray):
        if "space" not in signals.dims:
            raise ValueError(
                f"DataArray signals must have 'space' dimension, got {signals.dims}"
            )
        if signals.dims[-1] != "space":
            raise ValueError(
                f"'space' must be the last dimension, got dims={signals.dims}"
            )
        if signals.sizes["space"] != n_voxels_mask:
            raise ValueError(
                f"Size of 'space' dimension ({signals.sizes['space']}) doesn't match "
                f"number of masked voxels ({n_voxels_mask})"
            )
    else:
        raise TypeError(f"'signals' must be an array or DataArray, got {type(signals)}")

    # A silent cast would turn NaN into an arbitrary integer outside the mask.
    with np.errstate(invalid="ignore"):
        cast_fill = np.asarray(fill_value).astype(signals.dtype)
    if not np.array_equal(cast_fill, fill_value, equal_nan=True):
        raise ValueError(
            f"fill_value {fill_value!r} cannot be represented in the signal dtype "
            f"{signals.dtype}; convert the signals first, e.g. with astype(float)."
        )

    spatial_dims = list(mask.dims)
    spatial_shape = tuple(mask.sizes[d] for d in spatial_dims)
    output_dims = [d for d in signals.dims if d != "space"] + spatial_dims
    # Each voxel reads its own sample; voxels outside the mask read an appended
    # fill sample.
    gather = np.where(mask_flat, np.cumsum(mask_flat) - 1, n_voxels_mask)
    data = signals.data
    if signals.chunks is None:
        output_data = _scatter_block(data, gather, spatial_shape, fill_value)
    else:
        # Filling a volume needs every sample, so each output chunk holds the full
        # grid for one chunk of the leading dimensions.
        data = data.rechunk({-1: -1})
        n_leading = data.ndim - 1
        output_data = data.map_blocks(
            _scatter_block,
            gather,
            spatial_shape,
            fill_value,
            chunks=(*data.chunks[:-1], *((size,) for size in spatial_shape)),
            drop_axis=n_leading,
            new_axis=list(range(n_leading, n_leading + len(spatial_shape))),
            meta=data._meta,
        )
    coords = {d: mask.coords[d] for d in spatial_dims}

    # Keep every signal coordinate that survives without `space`, including
    # auxiliary and scalar ones; mask coordinates define the spatial axes.
    coords.update(
        {
            name: coord
            for name, coord in signals.coords.items()
            if "space" not in coord.dims and name not in coords
        }
    )
    result = xr.DataArray(
        output_data,
        dims=output_dims,
        coords=coords,
        name=signals.name,
        attrs=dict(signals.attrs) if attrs is None else attrs,
    )
    return assign_index(
        result,
        get_voxel_to_world_affine(mask),
        units=get_voxel_to_world_units(mask),
        geometry_dims=mask.vd.geometry_dims,
        transforms=mask.vd.transforms,
    )
