---
hide:
    - navigation
    - toc
---

<!-- Suppress the auto-injected page-title h1 from Zensical's content template.
     Visually hidden (not display:none) so screen readers still see the h1. -->
<h1 class="sr-only">VoxelData</h1>

<div class="hero-banner" markdown>

<img src="images/voxeldata-logo.svg" alt="VoxelData" class="hero-logo">

<p class="hero-title">Voxel<span class="hero-accent">Data</span></p>

<p class="hero-tagline">A small, modality-independent data model for spatially referenced voxel arrays, built on xarray.</p>

<div class="hero-badges">
  <a href="https://pypi.org/project/voxeldata/" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/pypi/v/voxeldata?style=flat-square&color=d93a54&label=PyPI" alt="PyPI version">
  </a>
  <a href="https://pypi.org/project/voxeldata/" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/pypi/pyversions/voxeldata?style=flat-square&color=0099e5&logo=python&logoColor=white" alt="Python versions">
  </a>
  <a href="https://github.com/confusius-tools/voxeldata/blob/main/LICENSE" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/github/license/confusius-tools/voxeldata?style=flat-square&color=3ad9a4" alt="License">
  </a>
  <a href="https://doi.org/10.64898/2026.10.27.762250" target="_blank" rel="noopener noreferrer">
    <img class="skip-lightbox" src="https://img.shields.io/badge/DOI-10.64898%2F2026.10.27.762250-8b7ff7?style=flat-square" alt="ConfUSIus preprint DOI">
  </a>
  <a href="https://discord.gg/mZd87tgmy2" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Discord-join-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord">
  </a>
</div>

</div>

!!! info "Alpha Status"
    VoxelData is in **alpha** and under active development. APIs may still evolve.
    Join us on [Discord](https://discord.gg/mZd87tgmy2) or open an [issue on
    GitHub](https://github.com/confusius-tools/voxeldata/issues) for questions and
    feature requests.

## :lucide-box: The VoxelData Model

A VoxelData array is an `xarray.DataArray` with:

1. dimensions `(*nonspatial_dims, k, j, i)`, where the voxel dimensions `k`, `j`, and
   `i` are always present and last, and other dimensions keep any order;
2. a [`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex] that derives the world
   coordinates `z`, `y`, and `x` lazily from a voxel-to-world affine, or from one affine
   per grid along named geometry dimensions.

See [The VoxelData Model](user-guide/voxeldata.md) for the details.

## :lucide-zap: Quick Start

```python
import numpy as np
import voxeldata as vd

data = vd.create_voxeldata(
    np.zeros((3, 64, 128)),
    dims=("k", "j", "i"),
    spacing=(0.5, 0.1, 0.1),
    origin=(0.0, 0.0, 0.0),
    units="mm",
)

data.coords["x"]  # World coordinates, derived lazily.
data.vd.origin  # {'z': 0.0, 'y': 0.0, 'x': 0.0}
data.vd.spacing  # {'k': 0.5, 'j': 0.1, 'i': 0.1}
data.vd.direction  # (3, 3) world direction matrix.
```

Pass `voxel_to_world` instead of `spacing`/`origin`/`direction` for an arbitrary affine.
Supply nonspatial labels through `extra_coords` and timestamps through `time`, or
generate a shared time vector with `dt` and scalar `t0`.

## :lucide-rocket: Features

<div class="grid cards" markdown>

-   [:lucide-square-plus:{ .lg .middle } **Creation**](api/create.md)

    ---

    Build arrays from raw data with spacing, origin, direction, or a full
    voxel-to-world affine.

-   [:lucide-file-input:{ .lg .middle } **Input/Output**](user-guide/io.md)

    ---

    Save and load arrays, datasets, and trees as Zarr or NetCDF without storing
    dense world coordinates.

-   [:lucide-grid-3x3:{ .lg .middle } **Voxel-to-World Index**](api/voxel-to-world-index.md)

    ---

    Lazy world coordinates from one affine or a stack, exact through slicing,
    cropping, and stacking.

-   [:lucide-move-3d:{ .lg .middle } **Geometry**](user-guide/geometry.md)

    ---

    Move grids in world space, switch between reference spaces, and relabel voxels,
    without resampling.

-   [:lucide-filter:{ .lg .middle } **Signal Extraction**](user-guide/extraction.md)

    ---

    Extract signals with masks, aggregate them by labeled regions, and reconstruct
    the voxel grid.

-   [:lucide-brackets:{ .lg .middle } **Xarray Accessor**](api/accessors.md)

    ---

    A flat `.vd` accessor exposing the whole API directly on DataArrays.

</div>
