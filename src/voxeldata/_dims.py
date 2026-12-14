"""Names of the voxel, world, and time dimensions of VoxelData arrays."""

WORLD_DIMS: tuple[str, ...] = ("z", "y", "x")
"""World spatial dimension names in VoxelData order."""

VOXEL_DIMS: tuple[str, ...] = ("k", "j", "i")
"""Native voxel-space dimension names in VoxelData order."""

TIME_DIM: str = "time"
"""Temporal sample dimension name."""

CORE_DIMS: tuple[str, ...] = (TIME_DIM, *VOXEL_DIMS)
"""Core dimension names in canonical order, not a required nonspatial order."""
