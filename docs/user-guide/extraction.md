---
icon: lucide/filter
---

# Signal Extraction

Many analysis tools, such as [scikit-learn](https://scikit-learn.org/stable/) and
[statsmodels](https://www.statsmodels.org/stable/index.html), expect a `(samples,
features)` matrix rather than a volume. VoxelData extracts such matrices from a
VoxelData array with a mask or a label map, and rebuilds the volume afterwards. Each
operation is a [`.vd`][voxeldata.accessors.VoxelDataAccessor] method and a function in
[`voxeldata.extract`](../api/extract.md).

The examples use this small VoxelData array with five time points:

```pycon
>>> import numpy as np
>>> import voxeldata as vd
>>> data = vd.create_voxeldata(
...     np.arange(5 * 2 * 3 * 4, dtype=float).reshape(5, 2, 3, 4),
...     dims=("time", "k", "j", "i"),
...     dt=0.6,
...     spacing=(0.4, 0.05, 0.1),
... )
```

## Binary Masks

[`.vd.extract_with_mask`][voxeldata.accessors.VoxelDataAccessor.extract_with_mask]
keeps the voxels selected by a binary mask and flattens them into a `space` dimension. The
mask is a VoxelData array on the same grid, either boolean or numeric with zero as
background and a single nonzero value:

```pycon
>>> mask = data.isel(time=0) >= 12  # The second k slice.
>>> signals = data.vd.extract_with_mask(mask)
>>> signals.dims
('time', 'space')
>>> signals.sizes["space"]
12
```

[`.vd.unmask`][voxeldata.accessors.VoxelDataAccessor.unmask] puts the samples back into
the mask's full grid, filling the rest with `fill_value` (`0.0` by default). The result
is a VoxelData array with the mask's geometry and space transforms:

```pycon
>>> restored = signals.vd.unmask(mask)
>>> restored.dims
('time', 'k', 'j', 'i')
>>> bool((restored == data.where(mask, 0.0)).all())
True
```

`unmask` also accepts a NumPy array of shape `(..., space)`, such as the output of a
scikit-learn model. Name its leading dimensions with
[`new_dims`][voxeldata.extract.reconstruction.unmask(new_dims)].

A mask only needs the same voxel grid as the data. If the mask covers a different crop
of the same grid, pass `join="inner"` to extract only the voxels they share.

## Label Maps

[`.vd.extract_with_labels`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels]
reduces the voxels of each region to one value, the mean by default, and gives a
`region` dimension. It accepts two kinds of integer label maps:

- A **flat map** `(k, j, i)`, where each nonzero value is one region and regions don't
  overlap, such as an atlas annotation.
- A **stack** `(mask, k, j, i)`, with one layer per region, named by its `mask`
  coordinate. Each layer holds zero and a single nonzero value. Layers may overlap.

```pycon
>>> labels = (mask * 1 + (data.isel(time=0) < 4) * 2).astype(int)
>>> regions = data.vd.extract_with_labels(labels)
>>> regions.dims
('time', 'region')
>>> regions.coords["region"].values
array([1, 2])
```

Pass [`reduction`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels(reduction)]
for another statistic: `"sum"`, `"median"`, `"min"`, `"max"`, `"var"`, or `"std"`.
Install `voxeldata[accel]` to speed up these reductions with
[flox](https://flox.readthedocs.io/). With flox, `"median"` needs each region to fit in
one Dask chunk.

## Several Grids

A mask or label map must lie on the same grid as the data. When the data has
[geometry dimensions](voxeldata.md#geometry-dimensions), a shared `(k, j, i)` mask
therefore works only if every grid is the same. Otherwise, select one grid first, or
give the mask the geometry dimension too, such as `(view, k, j, i)`. The voxels of every
view are then extracted together, and a label map pools each region's voxels across
views.

## Laziness and GPU Arrays

Extraction and `unmask` keep the signals' array type: NumPy, CuPy, or Dask arrays of
either. Dask-backed signals stay lazy and CuPy signals stay on their GPU; only the mask
or label values are read into NumPy to find the voxels.

`unmask` builds the full grid, so each output chunk holds whole volumes for one chunk
of the leading dimensions, such as `time`. It is larger than its input chunk by the
ratio of grid voxels to mask voxels; rechunk `time` first if that is too large.
flox does not support Dask arrays of CuPy chunks yet, so label reductions on them run
without it.
