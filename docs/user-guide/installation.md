---
icon: lucide/download
---

# Installation

VoxelData supports Python 3.11 to 3.14. We recommend [uv](https://docs.astral.sh/uv/),
but any Python package manager works.

## Install with uv (recommended)

```bash
# Create a new project.
uv init my-project
cd my-project

# Add voxeldata.
uv add voxeldata
```

## Optional Features

The core package depends only on NumPy, pandas, and Xarray. Extras add:

| Extra | Adds |
|---|---|
| `io` | Saving and loading in Zarr and NetCDF. |
| `lazy` | Dask, for lazy and chunked data. |
| `accel` | flox, to accelerate label-based extraction. |
| `all` | All of the above. |

```bash
uv add "voxeldata[io]"
```

## Verify Installation

To check the installation, print the installed version:

```pycon
>>> import voxeldata as vd
>>> print(vd.__version__)
0.0.14
```

If this raises an error, please open an issue on
[GitHub](https://github.com/confusius-tools/voxeldata/issues/).
