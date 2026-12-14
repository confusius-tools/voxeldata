"""VoxelData: spatially referenced voxel arrays built on xarray.

VoxelData defines a small, modality-independent data model for arrays gridded in
space. A VoxelData array is an `xarray.DataArray` with native voxel dimensions
`(k, j, i)` (plus any extra leading dimensions) and a single
[VoxelToWorldIndex][voxeldata.index.VoxelToWorldIndex] that lazily derives world
coordinates `(z, y, x)` from a voxel-to-world affine.
"""

from importlib import metadata

from voxeldata._dims import CORE_DIMS, TIME_DIM, VOXEL_DIMS, WORLD_DIMS
from voxeldata.accessors import VoxelDataAccessor
from voxeldata.coordinates import (
    CoordinateSpacingInfo,
    get_coordinate_spacing_info,
    get_representative_step,
)
from voxeldata.create import create_voxeldata
from voxeldata.extract import extract_with_labels, extract_with_mask, unmask
from voxeldata.geometry import (
    TransformCenter,
    apply_affine,
    apply_flip,
    apply_rotation,
    apply_translation,
    apply_zoom,
    get_bounding_box,
    get_geometry_center,
    get_relative_transform,
    reindex_voxels,
    reindex_voxels_like,
    set_world_space,
)
from voxeldata.index import (
    VoxelToWorldIndex,
    VoxelToWorldTransform,
    assign_index,
    convert_length_units,
)
from voxeldata.io import load_array, load_dataset, load_tree, save
from voxeldata.masks import (
    check_mask_dtype,
    check_spatial_alignment,
    ensure_labels,
    ensure_mask,
    validate_labels,
    validate_mask,
)
from voxeldata.validation import (
    canonicalize_voxeldata,
    require_dataarray,
    require_positive_finite,
    validate_voxeldata,
)

__version__ = metadata.version("voxeldata")

__all__ = [
    "CORE_DIMS",
    "TIME_DIM",
    "VOXEL_DIMS",
    "WORLD_DIMS",
    "CoordinateSpacingInfo",
    "TransformCenter",
    "VoxelDataAccessor",
    "VoxelToWorldIndex",
    "VoxelToWorldTransform",
    "__version__",
    "apply_affine",
    "apply_flip",
    "apply_rotation",
    "apply_translation",
    "apply_zoom",
    "assign_index",
    "canonicalize_voxeldata",
    "check_mask_dtype",
    "check_spatial_alignment",
    "convert_length_units",
    "create_voxeldata",
    "ensure_labels",
    "ensure_mask",
    "extract_with_labels",
    "extract_with_mask",
    "get_bounding_box",
    "get_coordinate_spacing_info",
    "get_geometry_center",
    "get_relative_transform",
    "get_representative_step",
    "load_array",
    "load_dataset",
    "load_tree",
    "reindex_voxels",
    "reindex_voxels_like",
    "require_dataarray",
    "require_positive_finite",
    "save",
    "set_world_space",
    "unmask",
    "validate_labels",
    "validate_mask",
    "validate_voxeldata",
]
