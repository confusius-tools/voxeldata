# API Reference

Complete reference documentation for the VoxelData API.

<div class="grid cards" markdown>

- **[:lucide-square-plus: Creation](create.md)**

    ---

    Building VoxelData arrays from NumPy, Dask, or other array-like data.

- **[:lucide-file-input: Input/Output](io.md)**

    ---

    Saving and loading VoxelData arrays, datasets, and trees in Zarr and NetCDF.

- **[:lucide-check: Validation](validation.md)**

    ---

    Checking and canonicalizing VoxelData arrays.

- **[:lucide-grid-3x3: Voxel-to-World Index](voxel-to-world-index.md)**

    ---

    The Xarray index that derives world coordinates from voxel labels.

- **[:lucide-move-3d: Geometry](geometry.md)**

    ---

    Querying, moving, and relabeling grids without resampling, and switching world
    space.

- **[:lucide-ruler: Coordinate Spacing](coordinates.md)**

    ---

    Step sizes of uniformly and non-uniformly sampled coordinates.

- **[:lucide-filter: Extraction](extract.md)**

    ---

    Extracting signals with masks and label maps, and reconstructing volumes.

- **[:lucide-check-check: Masks and Labels](masks.md)**

    ---

    Validating masks and label maps, and their alignment with data.

- **[:lucide-brackets: Xarray Accessor](accessors.md)**

    ---

    The `.vd` accessor, exposing the API directly on DataArrays.

- **[:lucide-tags: Dimension Names](dims.md)**

    ---

    Names of the voxel, world, and time dimensions.

</div>
