"""Internal math on voxel-to-world affine matrices, independent of DataArrays."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt


def voxel_affines_match(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
) -> bool:
    """Compare voxel-to-world matrices in units of their voxel axes.

    Parameters
    ----------
    first, second : (..., 4, 4) numpy.ndarray
        Affines with broadcast-compatible leading geometry dimensions.

    Returns
    -------
    bool
        Whether the linear terms and homogeneous row agree and the origins
        differ by at most 1e-5 times the length of the shortest voxel axis.
    """
    first_basis = first[..., :3, :3]
    second_basis = second[..., :3, :3]
    if not np.allclose(first_basis, second_basis) or not np.allclose(
        first[..., 3, :], second[..., 3, :]
    ):
        return False
    shortest_axis = np.minimum(
        np.linalg.vector_norm(first_basis, axis=-2).min(axis=-1),
        np.linalg.vector_norm(second_basis, axis=-2).min(axis=-1),
    )
    # A common world translation must not change which physical grids align.
    origin_error = np.linalg.vector_norm(
        first[..., :3, 3] - second[..., :3, 3], axis=-1
    )
    return bool(np.all(origin_error <= 1e-5 * shortest_axis))


AXIS_ALIGNMENT_RTOL = 1e-6
"""Size below which a term of an affine's linear part counts as zero, relative to its
largest term. It sits just above single precision, so that an affine rebuilt from
single-precision storage, such as a NIfTI qform quaternion, stays axis-aligned."""


def get_negligible_linear_terms(linear: npt.NDArray[np.float64]) -> npt.NDArray[Any]:
    """Return which terms of an affine's linear part are zero up to storage noise.

    Parameters
    ----------
    linear : (*geometry_shape, N, N) numpy.ndarray
        Linear part of one voxel-to-world affine, or of a stack of them.

    Returns
    -------
    (*geometry_shape, N, N) numpy.ndarray
        Boolean array, `True` where a term is at most `AXIS_ALIGNMENT_RTOL` times
        the largest term of its own linear part.
    """
    largest = np.max(np.abs(linear), axis=(-2, -1), keepdims=True)
    return np.abs(linear) <= AXIS_ALIGNMENT_RTOL * largest


def is_axis_aligned_affine(voxel_to_world: npt.ArrayLike) -> bool:
    """Return whether the affine has no cross-axis mixing.

    Parameters
    ----------
    voxel_to_world : (N+1, N+1) numpy.ndarray or (*geometry_shape, N+1, N+1) numpy.ndarray
        Homogeneous affine mapping voxel space to world space, or a stack of one
        such affine per geometry.

    Returns
    -------
    bool
        Whether the affine linear part is diagonal up to single-precision noise
        (see `AXIS_ALIGNMENT_RTOL`), for every geometry when a stack is given.
    """
    affine = np.asarray(voxel_to_world, dtype=np.float64)
    linear = affine[..., :-1, :-1]
    off_diagonal = ~np.eye(*linear.shape[-2:], dtype=bool)
    return bool(np.all(get_negligible_linear_terms(linear)[..., off_diagonal]))


def get_affine_axis_scalings(
    voxel_to_world: npt.ArrayLike,
    voxel_dims: tuple[str, ...],
) -> dict[str, float]:
    """Return world distance per one voxel-space unit along each axis.

    Parameters
    ----------
    voxel_to_world : (N+1, N+1) numpy.ndarray or (*geometry_shape, N+1, N+1) numpy.ndarray
        Homogeneous affine mapping voxel space to world space, or a stack of one
        such affine per geometry. For a stack, scalings must agree across
        geometries; otherwise select a geometry before using this scalar helper.
    voxel_dims : tuple[str, ...]
        Voxel-space dimension names in affine column order.

    Returns
    -------
    dict[str, float]
        Euclidean norms of the affine column vectors, keyed by voxel-space dimension.
    """
    affine = np.asarray(voxel_to_world, dtype=np.float64)
    if affine.ndim > 2:
        scales = np.linalg.norm(affine[..., :-1, :-1], axis=-2)
        if not np.allclose(scales, scales.reshape(-1, scales.shape[-1])[0]):
            raise ValueError(
                "Spatial scalings vary across geometry dimensions; select a single geometry first."
            )
        affine = affine.reshape(-1, *affine.shape[-2:])[0]
    linear = affine[:-1, :-1]
    return {
        dim: np.float64(np.linalg.norm(linear[:, i])).item()
        for i, dim in enumerate(voxel_dims)
    }


def get_affine_direction_matrix(
    voxel_to_world: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """Return unit world-space axis directions from a voxel-to-world affine.

    Parameters
    ----------
    voxel_to_world : (N+1, N+1) numpy.ndarray
        Homogeneous affine mapping voxel space to world space.

    Returns
    -------
    (N, N) numpy.ndarray
        Matrix whose columns are unit world-space vectors for each voxel-space axis.
        Zero-length columns are preserved as zeros.
    """
    affine = np.asarray(voxel_to_world, dtype=np.float64)
    linear = affine[:-1, :-1].copy()
    norms = np.linalg.norm(linear, axis=0)
    nonzero = norms > 0
    linear[:, nonzero] /= norms[nonzero]
    linear[:, ~nonzero] = 0.0
    return linear


def fold_fixed_dims_into_affine(
    full_affine: npt.NDArray[np.float64],
    all_dims: tuple[str, ...],
    active_dims: tuple[str, ...],
    fixed_voxel_coords: Mapping[str, float],
) -> npt.NDArray[np.float64]:
    """Reduce a voxel-to-world affine to its active dimensions.

    Parameters
    ----------
    full_affine : (N+1, N+1) numpy.ndarray or (*geometry_shape, N+1, N+1) numpy.ndarray
        Homogeneous affine covering all of `all_dims`, or a stack of one such affine
        per geometry.
    all_dims : tuple[str, ...]
        Voxel dimensions matching `full_affine`'s column order.
    active_dims : tuple[str, ...]
        Subset of `all_dims` to keep as columns in the reduced affine, in the desired
        output column order.
    fixed_voxel_coords : mapping[str, float]
        Voxel-space coordinate value pinned for each dimension in `all_dims` that is
        not in `active_dims`.

    Returns
    -------
    (W+1, M+1) numpy.ndarray or (*geometry_shape, W+1, M+1) numpy.ndarray
        Homogeneous affine (or geometry-stacked affines) covering only `active_dims` as
        its input (columns), with each fixed dimension's contribution folded into
        the translation. `W` is the number of world coordinates, `M` the number of
        `active_dims`. This is square (`W == M`) only when there are no fixed
        dimensions; with fixed dimensions present the affine is genuinely
        rectangular, since a world coordinate can depend on both active and fixed
        voxel dimensions.
    """
    if not fixed_voxel_coords:
        return full_affine.copy()
    linear = full_affine[..., :-1, :-1]
    translation = full_affine[..., :-1, -1].copy()
    for dim, value in fixed_voxel_coords.items():
        translation = translation + linear[..., :, all_dims.index(dim)] * value
    active_columns = [all_dims.index(dim) for dim in active_dims]
    num_world = full_affine.shape[-2] - 1
    output_shape = (*full_affine.shape[:-2], num_world + 1, len(active_dims) + 1)
    reduced = np.zeros(output_shape, dtype=np.float64)
    reduced[..., :num_world, :-1] = linear[..., :, active_columns]
    reduced[..., :num_world, -1] = translation
    reduced[..., -1, -1] = 1.0
    return reduced
