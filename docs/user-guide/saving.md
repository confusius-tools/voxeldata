---
icon: lucide/save
---

# Saving and Loading

VoxelData saves arrays to [Zarr](https://zarr.dev/) and NetCDF, and datasets and trees
to Zarr. It stores the geometry as metadata, never the world coordinates, and the
loaders rebuild the [voxel-to-world index][voxeldata.index.VoxelToWorldIndex] with its
geometry dimensions, world units, voxel labels, and space transforms. Install the `io`
extra first:

```bash
uv add 'voxeldata[io]'
```

## Arrays

[`vd.save`][voxeldata.io.save] picks the format from the file extension: `.zarr`, or
`.nc` and `.netcdf` for NetCDF. [`vd.load_array`][voxeldata.io.load_array] opens the
array again:

```python
import voxeldata as vd

vd.save(data, "recording.zarr")
with vd.load_array("recording.zarr") as restored:
    volume = restored.compute()
```

Use NetCDF when another tool needs it, and Zarr otherwise: it handles large chunked
arrays better and is the only format for datasets and trees. As in Xarray, saving to
an existing Zarr store raises unless you pass a
[`mode`](https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_zarr.html), while
NetCDF overwrites existing files.

## Datasets and Trees

To save [VoxelData datasets and trees](voxeldata.md#datasets-and-trees), pass them to
[`vd.save`][voxeldata.io.save] too, and open them with
[`vd.load_dataset`][voxeldata.io.load_dataset] or
[`vd.load_tree`][voxeldata.io.load_tree]. Each spatial variable you select from the
result is a VoxelData array:

```python
import xarray as xr

vd.save(xr.Dataset({"image": data, "valid": data > 0}), "results.zarr")
with vd.load_dataset("results.zarr") as restored:
    image = restored["image"]

vd.save(tree, "registration.zarr")
with vd.load_tree("registration.zarr") as restored:
    registered = restored["images/registered"]
```

To read a single array from a dataset, or from one group of a tree, pass
[`variable`][voxeldata.io.load_array(variable)] and Xarray's `group` to
[`vd.load_array`][voxeldata.io.load_array]:

```python
registered = vd.load_array("registration.zarr", group="images", variable="registered")
```

Save related arrays in one call rather than several. A single save computes the Dask
tasks they share once.

## Lazy Loading

When Dask is installed, for example with the `lazy` extra, the loaders return Dask
arrays chunked like the store, so nothing is read until you compute. Pass a `chunks`
mapping to rechunk, or `chunks=None` to skip Dask and rely on the backend's own lazy
indexing. Saving with `compute=False` returns a delayed write that you compute later.

## Attributes

Zarr stores attributes as JSON: VoxelData converts NumPy values and drops, with a
warning, those it can't convert. NetCDF accepts only the attribute types its backend
supports. The attributes `voxel_to_world`, `voxel_to_world_units`,
`voxel_to_world_named_transforms`, and `voxel_to_world_geometry_dims` are reserved for
the geometry.
