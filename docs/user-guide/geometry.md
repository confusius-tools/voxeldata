---
icon: lucide/move-3d
---

# Geometry

This page shows how to read a VoxelData array's spacing, extent, and time step, and how
to move the array in world space, for example to line it up with another recording.
Moving an array only changes its voxel-to-world affine: the samples are never
resampled. Each operation is a [`.vd`][voxeldata.accessors.VoxelDataAccessor] method and
a function in [`voxeldata.geometry`](../api/geometry.md). [The VoxelData
Model](voxeldata.md) explains the spaces involved.

The examples use this small time series:

```pycon
>>> import numpy as np
>>> import voxeldata as vd
>>> data = vd.create_voxeldata(
...     np.zeros((5, 3, 4, 6)),
...     dims=("time", "k", "j", "i"),
...     dt=0.6,
...     spacing=(0.4, 0.05, 0.1),
... )
```

## Measuring a Grid

[`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing],
[`.vd.origin`][voxeldata.accessors.VoxelDataAccessor.origin], and
[`.vd.direction`][voxeldata.accessors.VoxelDataAccessor.direction] decompose the affine
as ITK does; see [Origin, Spacing,
Direction](voxeldata.md#origin-spacing-direction).
[`.vd.bounding_box`][voxeldata.accessors.VoxelDataAccessor.bounding_box] gives the
`(min, max)` extent along each world axis. It encloses whole voxels, so it reaches half
a voxel beyond the outermost voxel centers.
[`.vd.geometry_center`][voxeldata.accessors.VoxelDataAccessor.geometry_center] is the
middle of that box:

```pycon
>>> data.vd.bounding_box
{'z': (-0.2, 1.0), 'y': (-0.025, 0.175...), 'x': (-0.05, 0.55)}
>>> data.vd.geometry_center
{'z': 0.4, 'y': 0.075..., 'x': 0.25}
```

With [geometry dimensions](voxeldata.md#geometry-dimensions), the box encloses every
grid. Select one grid first for its own box.

[`.vd.is_axis_aligned`][voxeldata.accessors.VoxelDataAccessor.is_axis_aligned] tells
whether `k`, `j`, and `i` map to `z`, `y`, and `x` respectively, with no rotation or
permutation.

[`.vd.dt`][voxeldata.accessors.VoxelDataAccessor.dt] gives the time step, in the units
of the `time` coordinate:

```pycon
>>> data.vd.dt
0.6
```

It returns `None` when there are fewer than two timestamps or when a step differs from
the median step by more than 1%. When `time` also depends on another dimension, select
along that dimension first. An array without a `time` coordinate raises `ValueError`.

## Moving a Grid

[`.vd.translate`][voxeldata.accessors.VoxelDataAccessor.translate],
[`.vd.rotate`][voxeldata.accessors.VoxelDataAccessor.rotate],
[`.vd.zoom`][voxeldata.accessors.VoxelDataAccessor.zoom], and
[`.vd.flip`][voxeldata.accessors.VoxelDataAccessor.flip] move the grid in world space:

```pycon
>>> data.vd.translate((0, 0, 1.5)).vd.origin  # (z, y, x), in world units.
{'z': 0.0, 'y': 0.0, 'x': 1.5}
>>> data.vd.zoom((1, 2, 2)).vd.spacing
{'k': 0.4, 'j': 0.1, 'i': 0.2}
>>> rotated = data.vd.rotate(90, "x")
>>> np.round(rotated.vd.direction[:, 0], 6)  # The k axis now points along y.
array([0., 1., 0.])
```

They follow these conventions:

- **Rotations** follow the right-hand rule in `(z, y, x)` order: +90° about `x` turns
  `+z` onto `+y`. With several axis names, such as `rotate((30, 20, 10), "zyx")`, the
  rotations apply left to right about the fixed world axes. An axis can also be a
  `(z, y, x)` vector. Pass `degrees=False` for radians.
- **Zooms** scale along world axes. A negative factor reflects, and unequal factors
  shear an oblique grid.
- **Flips** reverse world axes, not the order of the samples.
- **Pivots** for rotations, zooms, and flips default to `center="geometry"`, the middle
  of the box enclosing every grid. `center="origin"` uses the first sampled voxel and
  needs a single grid. You can also pass a world point, as a `(z, y, x)` sequence or a
  mapping like `.vd.origin`.

These operations re-express [space transforms](voxeldata.md#reference-spaces) in the new
world space, so they still reach the same spaces. They return a new array, unless you
pass `inplace=True`, which needs all three voxel dimensions.

To move the grid by any `(4, 4)` world-space affine, use
[`.vd.apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine]; to make a
reference space the world space, use
[`.vd.set_world_space`][voxeldata.accessors.VoxelDataAccessor.set_world_space]. See
[Switching World Spaces](voxeldata.md#switching-world-spaces).

## Replacing the Affine

[`.vd.set_voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world]
replaces the affine outright, for example with one computed elsewhere. Unlike the
operations above, it doesn't re-express space transforms: it drops them with a warning,
unless you pass new ones through its
[`transforms`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world(transforms)]
argument.
