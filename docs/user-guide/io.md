---
icon: lucide/file-input
---

# Input/Output

VoxelData saves arrays, datasets, and trees to [Zarr](https://zarr.dev/) or NetCDF. It
stores the geometry as metadata, never the world coordinates, and the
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

As in Xarray, saving to an existing Zarr store raises unless you pass a
[`mode`](https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_zarr.html), while
NetCDF overwrites existing files.

## Datasets and Trees

To save [VoxelData datasets and
trees](voxeldata.md#voxeldata-datasets-and-trees), pass them to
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

When several lazy arrays come from the same computation, save them together. Each
save computes its arrays from scratch, so saving them one by one repeats the work they
share:

```python
processed = expensive_step(data)  # Lazy: nothing is computed yet.
valid = processed > 0

# Runs expensive_step twice, once per save.
vd.save(processed, "processed.zarr")
vd.save(valid, "valid.zarr")

# Runs expensive_step once.
vd.save(xr.Dataset({"processed": processed, "valid": valid}), "results.zarr")
```

## Lazy Loading

When Dask is installed, for example with the `lazy` extra, the loaders return Dask
arrays chunked like the store, so nothing is read until you compute. Pass a `chunks`
mapping to rechunk, or `chunks=None` to skip Dask and rely on the backend's own lazy
indexing. Saving with `compute=False` returns a delayed write that you compute later.

## GPU Arrays

Saving copies CuPy data to host memory, as the storage backends require; Dask arrays of
CuPy chunks are copied one chunk at a time as the write runs. Loading returns NumPy
chunks; move them to the GPU explicitly:

```python
import cupy

data = vd.load_array("data.zarr")
gpu_data = data.copy(data=data.data.map_blocks(cupy.asarray))
```

## Attributes

Zarr stores attributes as JSON: VoxelData converts NumPy values and drops, with a
warning, those it can't convert. NetCDF accepts only the attribute types its backend
supports. The attributes `voxel_to_world`, `voxel_to_world_units`,
`voxel_to_world_named_transforms`, and `voxel_to_world_geometry_dims` are reserved for
the geometry.
