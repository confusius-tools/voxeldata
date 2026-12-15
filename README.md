[![PyPI version](https://img.shields.io/pypi/v/voxeldata?style=flat-square&color=d93a54&label=PyPI)](https://pypi.org/project/voxeldata/)
[![Python versions](https://img.shields.io/pypi/pyversions/voxeldata?style=flat-square&color=0099e5&logo=python&logoColor=white)](https://pypi.org/project/voxeldata/)
[![License](https://img.shields.io/github/license/confusius-tools/voxeldata?style=flat-square&color=3ad9a4)](https://github.com/confusius-tools/voxeldata/blob/main/LICENSE)
[![ConfUSIus preprint DOI](https://img.shields.io/badge/DOI-10.64898%2F2026.10.27.762250-8b7ff7?style=flat-square)](https://doi.org/10.64898/2026.10.27.762250)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white)](https://discord.gg/mZd87tgmy2)

# VoxelData <img src="docs/images/voxeldata-logo.svg" width="200" title="VoxelData" alt="VoxelData" align="right">

VoxelData is a small data model for spatially referenced voxel arrays, built on
[Xarray](https://docs.xarray.dev). It works for any imaging modality.

A **VoxelData array** is an `xarray.DataArray` with:

- Dimensions `(*nonspatial_dims, k, j, i)`: the voxel dimensions `k`, `j`, and `i` come
  last, after any others, such as `time`.
- A voxel-to-world index that computes the world coordinates `z`, `y`, and `x` from the
  voxel labels and an affine, or from one affine per label of a geometry dimension
  such as a probe pose.

World coordinates are never stored. They stay exact when you crop, slice, or save the
array, and take no memory until you read them. Datasets of VoxelData arrays on one grid,
and DataTrees of such datasets, are supported too: `ds.vd` moves every array of a
Dataset at once.

## Installation

```bash
uv add voxeldata
```

Optional features are installed as extras: `lazy` for Dask arrays, `io` for Zarr and
NetCDF files, `accel` for faster region reductions, or `all` for all three, e.g.
`uv add 'voxeldata[all]'`.

## Quick Start

```python
import numpy as np
import voxeldata as vd

data = vd.create_voxeldata(
    np.random.default_rng(0).random((10, 3, 64, 128)),
    dims=("time", "k", "j", "i"),
    dt=0.5,
    spacing=(0.5, 0.1, 0.1),  # k, j, i, in millimeters.
)

data.sel(y=slice(2.0, 4.0))  # Select by world coordinate.
data.vd.spacing  # {'k': 0.5, 'j': 0.1, 'i': 0.1}
rotated = data.vd.rotate(90, "x")  # Move the grid without resampling.

mask = data.isel(time=0) > 0.5
signals = data.vd.extract_with_mask(mask)  # (time, space) matrix.
restored = signals.vd.unmask(mask)

vd.save(data, "volume.zarr")  # Requires the io extra.
```

See the [documentation](https://confusius.tools/voxeldata/latest) for the user guide
and API reference.

## Relationship to ConfUSIus

VoxelData started as the data model of
[ConfUSIus](https://github.com/confusius-tools/confusius), a functional ultrasound
imaging toolkit, and is now a standalone package. If you use VoxelData in your
research, please cite the [ConfUSIus preprint](https://doi.org/10.64898/2026.10.27.762250).

## Development

```bash
uv sync            # Install dependencies.
just test          # Run tests.
just pre-commit    # Run linting, formatting, type and docstring checks.
just docs          # Build the documentation.
```

## License

BSD-3-Clause. See `LICENSE` and `NOTICE`.
