# Accessors

The flat `.vd` accessor exposes the VoxelData model directly on any
`xarray.DataArray`. Importing `voxeldata` registers it.

```python
import numpy as np
import voxeldata as vd

data = vd.create_voxeldata(
    np.zeros((3, 64, 128)),
    dims=("k", "j", "i"),
    spacing=(0.5, 0.1, 0.1),
)

data.vd.origin          # {'z': 0.0, 'y': 0.0, 'x': 0.0}
data.vd.spacing         # {'k': 0.5, 'j': 0.1, 'i': 0.1}
data = data.vd.set_transform("lab", np.eye(4))
data.vd.apply("lab")    # make lab space the world space
```

`.vd.origin` returns only the spatial world position of the first sampled voxel
(`z/y/x`), and `.vd.spacing` returns only physical sample spacing along active
native voxel axes (`k/j/i`). Both account for cropping and striding. The spatial
unit is `.vd.world_units`; these properties never include nonspatial coordinates.
`.vd.set_world_units()` relabels the unit, while `.vd.convert_world_units()`
rescales the affine and transforms so that physical positions are kept.

Use `.vd.dt` for the interval of a shared time coordinate, in its own units
(normally seconds). It returns `None` for irregular sampling or fewer than two
timestamps, including a scalar-selected time point. Uniformity uses a 1% relative
tolerance around the median interval. Missing time coordinates and invalid
(non-finite, non-real, or non-increasing) timestamps raise `ValueError`. Select
all additional timestamp dependencies first, even when their sampling intervals
agree. Geometry dependencies are independent and need not be selected for `dt`.
For other dimensions, access coordinates directly.

`.vd.canonicalize(**validation_options)` restores scalar-selected voxel axes,
normalizes dimension order, and validates the result. There is no separate ensure
entry point or unchecked canonicalization API. Use `.vd.validate(...)` to check
an array without changing its dimension order.

`.vd.transforms[name]` reads the transform to the space named `name`: every entry
maps world space to the space named by its key, so keys name target spaces and carry
no `world_to_` prefix (a convention, not validated). For now, only affine transforms
are supported: each value is a shared `(4, 4)` matrix or a full geometry-shaped
stack, and other values raise a `TypeError`. Update transforms through `set_transform` and `remove_transform`; the
returned dictionary is a copy, not a mutation interface.
`.vd.get_relative_transform(other, via=...)` returns the relative affine matrix
through a shared space transform; it does not transform the array. The actual
index and advanced selection state remain accessible through `.vd.index`.

Geometry operations require a voxel-to-world index; `set_voxel_to_world`
bootstraps one on a plain DataArray whose `k/j/i` dimensions have integer
coordinates. Extraction and label aggregation use
`.vd.extract_with_mask(...)` and `.vd.extract_with_labels(...)`. Reconstruction
is available on geometry-free signals through `.vd.unmask(mask)`, using the
VoxelData mask's output geometry.

::: voxeldata.accessors
