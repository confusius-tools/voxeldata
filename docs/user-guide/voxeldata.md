---
icon: lucide/box
---

# The VoxelData Model

## VoxelData Arrays

A **VoxelData array** is an
[xarray.DataArray](https://docs.xarray.dev/en/stable/getting-started-guide/why-xarray.html#core-data-structures)
with a voxel-to-world index that places each voxel in physical space. It has:

1. Dimensions `(*nonspatial_dims, k, j, i)`: the voxel dimensions `k`, `j`, and `i`
   are mandatory and last. Any other dimensions, such as `time`, may precede them in
   any order.
2. A **[`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex]** that derives the world
   coordinates `(z, y, x)` from the voxel labels, through one `(4, 4)` voxel-to-world
   affine or through a stack of affines indexed by [geometry
   dimensions](#geometry-dimensions).

!!! question "Why `(k, j, i)` and `(z, y, x)` rather than `(i, j, k)` and `(x, y, z)`?"
    Formats such as NIfTI order axes `(i, j, k)`, with the first axis varying fastest in
    memory. NumPy's default layout is the opposite: the last axis varies fastest. Naming
    the axes `(k, j, i)` maps such data onto NumPy without copying it, and the world
    coordinates follow in the same order, with `(z, y, x)` paired with `(k, j, i)`.
    **Xarray refers to dimensions by name, so the order rarely matters in practice.**

Here is a small array built with
[`create_voxeldata`][voxeldata.create.create_voxeldata]:

```pycon
>>> import numpy as np
>>> import voxeldata as vd
>>> data = vd.create_voxeldata(
...     np.zeros((5, 2, 4, 6)),
...     dims=("time", "k", "j", "i"),
...     dt=0.6,
...     spacing=(0.4, 0.05, 0.1),
... )
>>> data.coords
Coordinates:
  * time     (time) float64 40B 0.0 0.6 1.2 1.8 2.4
  * k        (k) int64 16B 0 1
  * j        (j) int64 32B 0 1 2 3
  * i        (i) int64 48B 0 1 2 3 4 5
  * z        (k, j, i) float64 384B 0.0 0.0 0.0 0.0 0.0 ... 0.4 0.4 0.4 0.4 0.4
  * y        (k, j, i) float64 384B 0.0 0.0 0.0 0.0 0.0 ... 0.15 0.15 0.15 0.15
  * x        (k, j, i) float64 384B 0.0 0.1 0.2 0.3 0.4 ... 0.1 0.2 0.3 0.4 0.5
```

`k`, `j`, and `i` hold integer voxel labels. `z`, `y`, and `x` aren't stored: the
index computes them from the labels and the affine when you read them. They stay
correct when you slice or crop the array, and take no memory until you read them.

### Geometry Dimensions

Most arrays have one grid: a single `(4, 4)` affine places every volume, whatever
the other dimensions are. Some arrays hold several grids, such as a recording acquired
from several views. Their affines form a stack, and the **geometry dimensions** are the
nonspatial dimensions that index it.

```pycon
>>> data.vd.geometry_dims  # One grid.
()
>>> view_affines = np.stack([np.diag([0.4, 0.05, 0.1, 1.0])] * 3)
>>> view_affines[:, 0, 3] = [0.0, 0.4, 0.8]  # Each view is shifted along z.
>>> views = vd.create_voxeldata(
...     np.zeros((5, 3, 1, 4, 6)),
...     dims=("time", "view", "k", "j", "i"),
...     dt=0.6,
...     voxel_to_world=view_affines,
...     geometry_dims=("view",),
... )
>>> views.vd.voxel_to_world.shape
(3, 4, 4)
>>> views.coords["z"].dims
('view', 'k', 'j', 'i')
```

The world coordinates of `views` depend on `view`. Selecting one view leaves a single
grid, so
[`views.sel(view=1).vd.geometry_dims`][voxeldata.accessors.VoxelDataAccessor.geometry_dims]
is `()`.

!!! warning "Selecting and relabeling geometry dimensions"
    For the dimensions listed in [`.vd.geometry_dims`][voxeldata.accessors.VoxelDataAccessor.geometry_dims]:

    - Select or reorder with [`.isel()`][xarray.DataArray.isel] or [`.sel()`][xarray.DataArray.sel].
    - Relabel with [`.vd.assign_geometry_coords(view=[...])`][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords].
    - Do not use [`.reindex()`][xarray.DataArray.reindex], alignment that changes their labels, or
      [`.assign_coords()`][xarray.DataArray.assign_coords]. Xarray cannot update the world index in these cases, and
      the next [`.vd`][voxeldata.accessors.VoxelDataAccessor] access raises.

    Renaming a geometry dimension with [`.rename()`][xarray.DataArray.rename] and concatenating along one with
    [`xarray.concat`][xarray.concat] keep the index valid. [`.vd.reindex_voxels()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels] and
    [`.vd.reindex_voxels_like()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like] act on voxel labels and are unaffected.

### Time

A `time` dimension is optional.
[`create_voxeldata`][voxeldata.create.create_voxeldata] builds its coordinate from
[`dt`][voxeldata.create.create_voxeldata(dt)] and
[`t0`][voxeldata.create.create_voxeldata(t0)], or takes the timestamps directly
through [`time`][voxeldata.create.create_voxeldata(time)].
[`.vd.dt`][voxeldata.accessors.VoxelDataAccessor.dt] gives the time step, in the units
of the `time` coordinate:

```pycon
>>> data.vd.dt
0.6
```

It returns `None` when there are fewer than two timestamps or when a step differs from
the median step by more than 1%, and raises `ValueError` when the array has no `time`
coordinate.

Timestamps don't follow geometry dimensions. To make `time` vary along another
dimension, pass a named DataArray as the [`time`][voxeldata.create.create_voxeldata(time)] argument of
[`create_voxeldata`][voxeldata.create.create_voxeldata]. Here, each view is acquired 0.2 s after the previous one:

```pycon
>>> import xarray as xr
>>> time = xr.DataArray(
...     np.arange(5)[:, None] * 0.6 + np.array([0.0, 0.2, 0.4]),
...     dims=("time", "view"),
... )
>>> staggered = vd.create_voxeldata(
...     np.zeros((5, 3, 1, 4, 6)),
...     dims=("time", "view", "k", "j", "i"),
...     time=time,
...     voxel_to_world=view_affines,
...     geometry_dims=("view",),
... )
>>> staggered.coords["time"].dims
('time', 'view')
>>> staggered.sel(view=1).coords["time"].values
array([0.2, 0.8, 1.4, 2. , 2.6])
```

Select a view before selecting by `time` label or reading `.vd.dt`, as with
`staggered.sel(view=1).sel(time=0.8)`.

### Dimension Ordering

Only the trailing `(k, j, i)` order is required. Other dimensions keep the order you
give them: both `(time, view, k, j, i)` and `(view, time, k, j, i)` are valid, and
neither [`create_voxeldata`][voxeldata.create.create_voxeldata] nor
[`canonicalize_voxeldata`][voxeldata.validation.canonicalize_voxeldata] reorders them.
Refer to dimensions by name rather than by axis position.

Keeping the voxel dimensions last means that flattening them gives a `(samples,
features)` matrix without copy, the convention of
[scikit-learn](https://scikit-learn.org/stable/) and
[statsmodels](https://www.statsmodels.org/stable/index.html).
[`.vd.extract_with_mask`][voxeldata.accessors.VoxelDataAccessor.extract_with_mask]
does this for the voxels of a mask, and
[`.vd.unmask`][voxeldata.accessors.VoxelDataAccessor.unmask] restores the volume.

### Creating and Validating

[`create_voxeldata`][voxeldata.create.create_voxeldata] builds a VoxelData array from
any array-like data. Describe the grid with
[`spacing`][voxeldata.create.create_voxeldata(spacing)],
[`origin`][voxeldata.create.create_voxeldata(origin)], and
[`direction`][voxeldata.create.create_voxeldata(direction)], or pass a full
[`voxel_to_world`][voxeldata.create.create_voxeldata(voxel_to_world)] affine. To
turn an existing DataArray into a VoxelData array, keeping its coordinates and
attributes, use [`assign_index`][voxeldata.index.assign_index] instead.

[`validate_voxeldata`][voxeldata.validation.validate_voxeldata] checks that an array
satisfies the model.
[`canonicalize_voxeldata`][voxeldata.validation.canonicalize_voxeldata] also restores
voxel dimensions removed by scalar indexing such as `data.isel(k=0)`, then validates.
To only test whether an array is a VoxelData array, check its index with
`isinstance(data.xindexes.get("z"), vd.VoxelToWorldIndex)`: unlike validation, this
never raises.

## VoxelData Datasets and Trees

Arrays that belong together can be grouped with Xarray's containers:

- A **VoxelData dataset** is an [xarray.Dataset][] whose spatial variables are VoxelData
  arrays on one shared grid, such as an atlas with a template and an annotation volume.
  It may also hold nonspatial variables. Selecting a spatial variable, as in
  `atlas["template"]`, gives a VoxelData array. Xarray refuses to put arrays on
  different grids in one dataset.
- A **VoxelData tree** is an [xarray.DataTree][] whose leaves are VoxelData datasets.
  Leaves may use different grids, which suits results spread over several grids, such
  as a registration with images on the fixed grid and diagnostics alongside. Grouping
  nodes above the leaves carry no spatial coordinates.

```python
import xarray as xr

atlas = xr.Dataset({"template": template, "annotation": annotation})
result = xr.DataTree.from_dict({
    "/images": xr.Dataset({"registered": registered}),
    "/field": xr.Dataset({"displacement": field}),
})
```

A dataset has its own [`.vd`][voxeldata.accessors.VoxelDataDatasetAccessor] accessor.
Its spatial variables share one grid, so it reads geometry once and moves every
variable in one call, without touching samples. Variables without every voxel
dimension, such as a per-column hemisphere label, pass through unchanged:

```python
atlas = atlas.vd.convert_world_units("um").vd.translate([0.0, 0.0, 250.0])
atlas.vd.spacing
```

Extraction works on variables, as in `atlas["template"].vd.extract_with_mask(mask)`.
Trees matter mostly when [saving and loading](io.md) related arrays together.

## Spaces

VoxelData locates an array in physical space through four kinds of coordinate systems:

- **Array space**: the dense, zero-based array position along each voxel dimension.
- **Voxel space**: the `(k, j, i)` coordinate labels, which coincide with array space
  only when the labels start at `0` and increase by `1`.
- **World space**: derived from voxel space through the voxel-to-world affine and
  exposed as the coordinates `(z, y, x)`.
- **Reference spaces**: any other coordinate system, such as a lab or atlas space,
  linked to the world space through a space transform stored in [`.vd.transforms`][voxeldata.accessors.VoxelDataAccessor.transforms].

An array position has a voxel label, a voxel label has a world coordinate, and a
world coordinate maps to any number of reference spaces:

```mermaid
---
config:
  layout: elk
---
flowchart LR
    A["<b>Array space</b>"]
    V["<b>Voxel space</b>"]
    P["<b>World space</b>"]
    W1["<b>Lab space</b>"]
    ellipsis{{"..."}}
    W2["<b>Atlas space</b>"]

    A -->|"integer labels"| V
    V -->|"VoxelToWorldIndex"| P
    P -->|".vd.transforms"| W1
    P -->|".vd.transforms"| W2
    P --> ellipsis

    ellipsis@{ shape: text }
```

### Array Space

Array space is the dense, zero-based position along each voxel dimension: position `0`
is always the first stored element, position `size - 1` the last.
[`.isel`][xarray.DataArray.isel] indexes by array position, like a NumPy axis index.

### Voxel Space

Voxel space is defined by the `(k, j, i)` coordinate labels, indexed with
[`.sel`][xarray.DataArray.sel]. Labels coincide with array positions for a freshly
built array, but the two diverge once it is cropped or strided:

```pycon
>>> cropped = data.isel(i=slice(3, 6))
>>> cropped.coords["i"].values
array([3, 4, 5])
>>> cropped.isel(i=0).coords["i"].item()  # Array position 0's label.
3
>>> cropped.sel(i=3).coords["i"].item()   # The voxel labeled 3.
3
```

Because cropping keeps the labels, world coordinates stay correct. Tools that assume
dense, zero-based voxel indices, such as ITK or NIfTI writers, need
[`.vd.reindex_voxels`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels] first: it
relabels `k`, `j`, and `i` to `0, 1, ...` and adjusts the affine so the world
coordinates stay the same.
[`.vd.reindex_voxels_like`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like]
relabels an array to match another that occupies the same world grid.

### World Space

World space is defined by the voxel-to-world affine held by the
[`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex] and exposed as the
coordinates `(z, y, x)`. For one grid, these coordinates have shape `(k, j, i)`; with
geometry dimensions, they depend on them too, for example `(view, k, j, i)`.

World space is whatever space the affine currently encodes, so it can change during
a pipeline. A freshly loaded recording is usually in its scanner's space. After
resampling or registration, it is in the space that operation targeted, such as an
atlas template or another recording's grid.

#### Voxel-to-World Affine

The voxel-to-world affine is a `(4, 4)` homogeneous matrix, or a stack with one
leading axis per geometry dimension, mapping voxel labels to world coordinates:

```
[z, y, x, 1] = voxel_to_world @ [k_label, j_label, i_label, 1]
```

Read it with
[`.vd.voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.voxel_to_world] and
replace it with
[`.vd.set_voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world].
Because it maps labels, not array positions, call [`.vd.reindex_voxels()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels] first when you
need the affine of array positions, as NiBabel and ITK expect.

#### Origin, Spacing, Direction

[`.vd.origin`][voxeldata.accessors.VoxelDataAccessor.origin],
[`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing], and
[`.vd.direction`][voxeldata.accessors.VoxelDataAccessor.direction] describe the same
affine anchored to array positions, as tools like ITK expect:

- **origin**: world position of array position `(0, 0, 0)`, keyed by world axis
  (`z`, `y`, `x`).
- **spacing**: world distance covered by one array step, keyed by voxel axis
  (`k`, `j`, `i`).
- **direction**: `(3, 3)` matrix of unit direction vectors, with voxel axes as columns
  and world axes as rows. An axis whose labels run descending flips its sign.

If `k` holds `[0, 2, 4]` after `.isel(k=slice(None, None, 2))` and the affine's scale
along `k` is `0.1`, then `data.vd.spacing["k"]` is `0.2`: consecutive array positions
are two voxels apart. Together, the three reconstruct world coordinates from array
positions:

```
world = origin + direction @ (spacing * array_position)
```

With geometry dimensions, select one grid before reading the origin or the direction.

### World Units

World coordinates, spacing, origins, and space transforms of one array share a single
length unit, stored on the index and read with
[`.vd.world_units`][voxeldata.accessors.VoxelDataAccessor.world_units]. It defaults to
millimeters. Units of the signal values and of `time` are separate metadata.

Operations that combine arrays, such as arithmetic, alignment, extraction, and
[`.vd.get_relative_transform`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform], raise when their world units differ.
[`.vd.convert_world_units`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
converts an array, rescaling its affine and space transforms so every voxel stays in
place. [`.vd.set_world_units`][voxeldata.accessors.VoxelDataAccessor.set_world_units]
only relabels the unit: use it to correct a wrong label, not to convert.

```pycon
>>> volume = vd.create_voxeldata(
...     np.zeros((6, 6, 10)),
...     dims=("k", "j", "i"),
...     spacing=(0.1, 0.2, 0.3),
...     origin=(1.0, 2.0, 3.0),
... )
>>> volume.vd.world_units
'mm'
>>> micro = volume.vd.convert_world_units("um")
>>> micro.vd.spacing
{'k': 100.0, 'j': 200.0, 'i': 300.0}
>>> volume.vd.set_world_units("um").vd.spacing  # Relabeled only.
{'k': 0.1, 'j': 0.2, 'i': 0.3}
>>> volume + micro
Traceback (most recent call last):
    ...
ValueError: Cannot automatically align VoxelData arrays using join='inner': their world units differ ('mm' and 'um'). Convert one with .vd.convert_world_units() first.
```

!!! warning "Don't set attributes on world coordinates directly"
    World coordinates `(z, y, x)` are regenerated from the index whenever it is
    touched, so edits to their [`.attrs`][xarray.DataArray.attrs] are discarded. Read the unit from
    [`.vd.world_units`][voxeldata.accessors.VoxelDataAccessor.world_units], not from `.coords["z"].attrs["units"]`, which some Xarray
    operations drop.

### Selecting by World Coordinate

[`.sel`][xarray.DataArray.sel] accepts the world coordinates `z`, `y`, and `x`, in
world units. The `volume` from [World Units](#world-units) has voxel centers at depths
(`y`) 2.0, 2.2, ..., 3.0:

```pycon
>>> volume.sel(y=slice(2.1, 2.7)).sizes["j"]  # A range keeps the voxels inside it.
3
>>> volume.sel(y=2.2).dims  # An exact value must be a voxel center.
('k', 'i')
>>> volume.sel(y=2.25, method="nearest").coords["j"].item()
1
>>> volume.sel(y=2.25)
Traceback (most recent call last):
    ...
KeyError: "World coordinate y=2.25 not found along dimension 'j'."
```

A few rules apply:

- A value that is not a voxel center raises `KeyError` unless `method="nearest"` is
  given. `tolerance` then bounds the accepted distance along each world axis.
- Points outside the grid never match, even with `method="nearest"`.
- Ranges, lists, and single-axis selections need the world axis to follow a single
  voxel dimension. That holds on any grid that isn't rotated obliquely, even with
  permuted or flipped axes. Otherwise, a selection must give all three coordinates of
  a point, with `method="nearest"`.
- Geometry dimensions come first, in a separate call:
  `views.sel(view=1).sel(y=slice(0.0, 0.1))`. Selecting `view` and a world coordinate
  in the same [`.sel`][xarray.DataArray.sel] call raises.

### Reference Spaces

An array can carry any number of space transforms, affines mapping its world space to
other named spaces: a lab or scanner space, an atlas space, another recording's world
space, or a space the data has moved away from. Read them with
[`.vd.transforms`][voxeldata.accessors.VoxelDataAccessor.transforms], and add or remove them with
[`.vd.assign_transforms`][voxeldata.accessors.VoxelDataAccessor.assign_transforms] and
[`.vd.drop_transforms`][voxeldata.accessors.VoxelDataAccessor.drop_transforms].

Each transform maps a world-space point to the space named by its key, so keys name
target spaces like `"lab"` or `"scanner"`. A transform is a `(4, 4)` homogeneous matrix
in `(z, y, x)` order, or a stack with the array's geometry dimensions. It has no unit of
its own: its translations are in the array's world units.

Arrays on the same grid share a world space, so combining them, through arithmetic,
alignment, [`xarray.merge`][xarray.merge], or a dataset, keeps every transform either
array has. A transform to the same space with different values on each side raises:
make them agree with `.vd.assign_transforms`, or remove one side's with
`.vd.drop_transforms`, first. Operations that require identical indexes, such as
`data.where(mask, 0)` and [`xarray.where`][xarray.where], don't merge transforms and
raise unless both sides carry the same ones. Give a VoxelData mask the data's
transforms with `mask.vd.assign_transforms(data.vd.transforms)`, or pass a NumPy mask
with `data.where(mask.values, 0)`.

!!! question "Why store world → reference rather than voxel → reference?"
    A voxel → reference affine breaks as soon as the voxel labels change, for example
    with [`.vd.reindex_voxels()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels]. A world → reference affine acts on world coordinates,
    which stay physically correct through relabeling. Writers that need a voxel →
    reference affine, such as NIfTI's, compose it with the current voxel-to-world
    affine when saving.

## Switching World Spaces

World and reference spaces differ only in which one the voxel-to-world affine targets.
[`.vd.set_world_space`][voxeldata.accessors.VoxelDataAccessor.set_world_space] makes a reference space the
world space: it re-expresses the world coordinates in the space a stored transform
leads to, without resampling. To move the grid by any other world-space affine, use
[`.vd.apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine]. A single affine applies to every grid of an
array with geometry dimensions; a stack applies grid by grid.

Take a small array whose lab space is rotated by 90° in the `(z, y)` plane:

```pycon
>>> rotation = np.array(
...     [[0.0, -1.0, 0.0, 0.0],
...      [1.0, 0.0, 0.0, 0.0],
...      [0.0, 0.0, 1.0, 0.0],
...      [0.0, 0.0, 0.0, 1.0]]
... )
>>> small = vd.create_voxeldata(
...     np.zeros((3, 4, 1)),
...     dims=("k", "j", "i"),
...     spacing=(1.0, 1.0, 1.0),
...     origin=(-1.0, 0.5, 0.0),
... ).vd.assign_transforms(lab=rotation)
>>> small.coords["z"].values.ravel()
array([-1., -1., -1., -1.,  0.,  0.,  0.,  0.,  1.,  1.,  1.,  1.])
>>> small.coords["y"].values.ravel()
array([0.5, 1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5, 0.5, 1.5, 2.5, 3.5])
```

Applying `"lab"` absorbs the rotation into the voxel-to-world affine, so the derived
`z` and `y` coordinates change and the lab transform becomes the identity. Other
transforms are re-expressed from the new world space, so they still reach the same
spaces:

```pycon
>>> lab = small.vd.set_world_space("lab")
>>> lab.coords["z"].values.ravel()
array([-0.5, -1.5, -2.5, -3.5, -0.5, -1.5, -2.5, -3.5, -0.5, -1.5, -2.5,
       -3.5])
>>> lab.coords["y"].values.ravel()
array([-1., -1., -1., -1.,  0.,  0.,  0.,  0.,  1.,  1.,  1.,  1.])
>>> lab.vd.transforms["lab"]
array([[1., 0., 0., 0.],
       [0., 1., 0., 0.],
       [0., 0., 1., 0.],
       [0., 0., 0., 1.]])
```

To relate two arrays through a space they both carry, use
[`.vd.get_relative_transform`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform]:
`moving.vd.get_relative_transform(fixed, via="lab")` returns the affine from `moving`'s
world space to `fixed`'s, without changing either array.
