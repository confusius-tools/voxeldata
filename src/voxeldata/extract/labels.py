"""Region aggregation."""

from collections.abc import Hashable
from contextlib import nullcontext
from typing import Literal

import numpy as np
import xarray as xr

from voxeldata._backends import is_cuda_array
from voxeldata.masks import canonicalize_labels
from voxeldata.validation import canonicalize_voxeldata

_VALID_REDUCTIONS = frozenset({"mean", "sum", "median", "min", "max", "var", "std"})
"""Valid reduction names accepted by `extract_with_labels`."""


def _validate_stacked_mask_layers(labels: xr.DataArray) -> None:
    """Validate that each stacked mask layer has exactly one non-zero value.

    The layer's own non-zero value is never used to key the reduction (a fresh,
    per-layer id is assigned instead, see `extract_with_labels`), so layers may
    reuse the same id across the `mask` dimension—a stacked mask layer is already
    uniquely identified by its position along `mask`.

    Parameters
    ----------
    labels : xarray.DataArray
        Stacked mask array with a leading `mask` dimension.

    Raises
    ------
    ValueError
        If any layer has more or fewer than one unique non-zero value.
    """
    for i in range(labels.sizes["mask"]):
        layer_vals = np.unique(labels.isel(mask=i).values)
        layer_vals = layer_vals[layer_vals != 0]
        if len(layer_vals) != 1:
            raise ValueError(
                f"Stacked mask layer {i} must have exactly one unique non-zero "
                f"value, got {len(layer_vals)}: {layer_vals.tolist()}."
            )


def _grouped_reduce(
    data: xr.DataArray,
    labels: xr.DataArray,
    spatial_dims: list[Hashable],
    reduction: Literal["mean", "sum", "median", "min", "max", "var", "std"],
) -> xr.DataArray:
    """Reduce spatial samples with Xarray's optional flox acceleration.

    Parameters
    ----------
    data : xarray.DataArray
        Input data.
    labels : xarray.DataArray
        Integer label map. May have a leading `mask` dimension for the
        overlapping groups case.
    spatial_dims : list[str]
        Spatial dimensions to reduce over.
    reduction : str
        Aggregation function name.

    Returns
    -------
    xarray.DataArray
        Array with spatial dimensions replaced by a `region` dimension,
        with integer region coordinates. Background (0) is excluded.
    """
    labels_aligned = labels

    if not (labels_aligned != 0).any():
        raise ValueError("labels contains no non-zero values: no regions to extract.")

    data_stacked = data.stack(space=spatial_dims, create_index=False)
    labels_stacked = labels_aligned.stack(
        space=spatial_dims, create_index=False
    ).rename("region")
    # Overlapping layers add a grouping axis absent from the signal data.
    data_stacked = xr.broadcast(data_stacked, labels_stacked)[0]
    # TODO: flox fails computing Dask arrays of CuPy chunks, passing NumPy group
    # codes to CuPy; drop this once it supports them. See
    # https://github.com/xarray-contrib/flox/issues/128.
    options = (
        xr.set_options(use_flox=False)
        if data.chunks is not None and is_cuda_array(data.data)
        else nullcontext()
    )
    with options:
        result = getattr(data_stacked.groupby(labels_stacked), reduction)()
    return result.isel(region=result.region.values != 0)  # Drop background.


def extract_with_labels(
    data: xr.DataArray,
    labels: xr.DataArray,
    reduction: Literal["mean", "sum", "median", "min", "max", "var", "std"] = "mean",
) -> xr.DataArray:
    """Aggregate voxel samples by integer regions or overlapping mask layers.

    Background label zero is excluded. A flat map identifies regions by its
    nonzero integer values; stacked mask layers are identified by their `mask`
    coordinate, even when layers reuse the same integer id or overlap.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array with arbitrary nonspatial dimensions.
    labels : xarray.DataArray
        VoxelData label map with dimensions `(k, j, i)`, optionally preceded by
        nonspatial data dimensions such as `(view, k, j, i)` when grids differ
        along them, and optionally stacked along `mask`. Every label dimension
        other than `mask` is reduced: a region pools the samples carrying its id
        across all of them. Each stacked layer must contain exactly one distinct
        nonzero value. Geometry, units, and labels on shared dimensions must
        match the data. A map without a geometry dimension of the data is shared
        along it, which requires equal grids; otherwise include that dimension
        in the map or select a geometry first.
    reduction : {"mean", "sum", "median", "min", "max", "var", "std"}, default: "mean"
        Reduction applied across voxel samples belonging to each region.

    Returns
    -------
    xarray.DataArray
        Region-aggregated samples, retaining data dimensions absent from the
        labels and replacing the others with `region`.

    Raises
    ------
    TypeError
        If labels are not an integer VoxelData array.
    ValueError
        If grids do not match, labels have a dimension other than `mask` that
        data lacks, the reduction is unsupported, labels are all background, or
        a stacked layer has zero or multiple distinct ids.

    Notes
    -----
    Uses Xarray's grouped reductions, automatically accelerated by flox when
    installed and enabled. Dask-backed signal data remain lazy. With flox, median
    requires each group to fit within a single Dask chunk; explicitly rechunk the
    spatial dimensions when needed, otherwise the backend raises its own error
    (currently `pandas.errors.InvalidIndexError`). Label values are read into NumPy
    to determine groups; signal data keep their array backend, such as CuPy.
    Dask arrays of CuPy chunks are reduced without flox, which does not support
    them yet. No modality-specific acquisition metadata are required.
    """
    data = canonicalize_voxeldata(data, allow_extra_dims=True)
    labels = canonicalize_labels(labels, data, "labels")
    # Groupers must be NumPy: evaluate lazy labels once and copy device labels to
    # host, without computing or moving the signal samples.
    labels = labels.copy(deep=False, data=labels.to_numpy())
    missing = [dim for dim in labels.dims if dim != "mask" and dim not in data.dims]
    if missing:
        raise ValueError(
            f"Label dimensions {missing!r} are missing from data. Labels may only "
            "add a `mask` dimension to the data dimensions they span."
        )

    if reduction not in _VALID_REDUCTIONS:
        raise ValueError(
            f"Invalid reduction '{reduction}'. Must be one of: {sorted(_VALID_REDUCTIONS)}."
        )

    if "mask" in labels.dims:
        spatial_dims = [d for d in labels.dims if d != "mask"]
        _validate_stacked_mask_layers(labels)

        # A stacked mask layer is already uniquely identified by its position along
        # `mask`, so group by a fresh per-layer id instead of the layer's own
        # (possibly repeated) non-zero value.
        mask_names = labels.coords["mask"].values
        layer_ids = xr.DataArray(np.arange(1, labels.sizes["mask"] + 1), dims="mask")
        synthetic_labels = xr.where(labels != 0, layer_ids, 0)

        has_overlap = bool(((labels != 0).sum(dim="mask") > 1).any().values)

        if not has_overlap:
            # Sum across mask dim: no-overlap guarantees each voxel keeps its
            # synthetic id.
            result = _grouped_reduce(
                data, synthetic_labels.sum(dim="mask"), spatial_dims, reduction
            )
        else:
            result = _grouped_reduce(data, synthetic_labels, spatial_dims, reduction)

        region_names = [mask_names[int(r) - 1] for r in result.coords["region"].values]
        return result.assign_coords(region=region_names)
    else:
        return _grouped_reduce(data, labels, list(labels.dims), reduction)
