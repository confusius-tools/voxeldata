---
icon: lucide/download
---

# Installation

VoxelData supports Python 3.11 to 3.14. We recommend using
[uv](https://docs.astral.sh/uv/) for fast and efficient package management, but you can
also install VoxelData using the Python package manager of your choice.

## Install with uv (recommended)

```bash
# Create a new project.
uv init my-project
cd my-project

# Add voxeldata.
uv add voxeldata
```

## Optional Features

The core package depends only on NumPy, pandas, and Xarray. Extras add optional
features:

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

To verify that VoxelData has been installed correctly, you may run the following code
snippet in a Python environment:

```pycon
>>> import voxeldata as vd
>>> print(vd.__version__)
0.0.14
```

If the installation was successful, this code will print the installed version of
VoxelData without any errors. If you encounter an error, please open an issue on the
[GitHub repository](https://github.com/confusius-tools/voxeldata/issues/).
