"""The voxel-to-world index that derives world coordinates from voxel labels."""

# A DataArray keeps 1D voxel coordinates (`k`, `j`, `i`) and a shared affine, or a
# stack indexed by geometry dimensions, mapping them to world coordinates (`z`, `y`,
# `x`). The world coordinates are exposed lazily through one joint
# `VoxelToWorldIndex` backed by Xarray's `CoordinateTransformIndex`, for both
# axis-aligned and oblique affines; see `VoxelToWorldIndex` for why one shared index,
# rather than one per axis, is required by `.stack()`. When a world coordinate's
# affine row depends on a single voxel dimension, `VoxelToWorldIndex.sel` implements
# ordinary per-axis selection (slices, single labels) against the joint transform.

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from xarray import Index, Variable
from xarray.core.indexing import IndexSelResult
from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

from voxeldata._affine import get_negligible_linear_terms, voxel_affines_match
from voxeldata._dims import VOXEL_DIMS, WORLD_DIMS
from voxeldata.coordinates import normalize_length_unit


def _is_scalar_indexer(indexer: Any) -> bool:
    """Return whether `indexer` reduces its dimension to a scalar (drops it).

    Parameters
    ----------
    indexer : Any
        A single dimension's indexer, as passed to `Index.isel`.

    Returns
    -------
    bool
        Whether `indexer` is a bare integer or a 0D array/Variable. `slice`, `list`,
        `tuple`, and >=1D array/Variable indexers all return `False`, even when they
        select only one element (those keep the dimension, just with size 1).
    """
    if isinstance(indexer, slice | list | tuple):
        return False
    if isinstance(indexer, int | np.integer):
        return True
    if isinstance(indexer, Variable | np.ndarray):
        return np.ndim(indexer) == 0
    return False


def _scalar_indexer_value(indexer: Any) -> int:
    """Return the integer position selected by a scalar indexer.

    Parameters
    ----------
    indexer : Any
        A scalar indexer, as identified by
        [_is_scalar_indexer][voxeldata.geometry._is_scalar_indexer].

    Returns
    -------
    int
        The selected dense position.
    """
    if isinstance(indexer, Variable):
        return int(indexer.values)
    return int(indexer)


def _reverse_lookup_positions(
    values: npt.NDArray[np.float64], voxel_axis: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return floating dense positions of `values` within `voxel_axis`.

    Parameters
    ----------
    values : numpy.ndarray
        Values to locate within `voxel_axis`.
    voxel_axis : numpy.ndarray
        1D array of voxel-space coordinates, in dense-position order.

    Returns
    -------
    numpy.ndarray
        Dense positions, same shape as `values`. When `voxel_axis` is monotonic
        (increasing or decreasing), positions are linearly interpolated, so
        `values` falling between two samples resolve to a fractional position.
        Otherwise, only exact matches resolve; a value with no exact match in
        `voxel_axis` resolves to `nan`.
    """
    shape = values.shape
    flat = values.reshape(-1)
    if voxel_axis.size <= 1 or np.all(np.diff(voxel_axis) > 0):
        xp, fp = voxel_axis, np.arange(voxel_axis.size, dtype=np.float64)
    elif np.all(np.diff(voxel_axis) < 0):
        xp = voxel_axis[::-1]
        fp = np.arange(voxel_axis.size - 1, -1, -1, dtype=np.float64)
    else:
        lookup = {
            float(value): float(position) for position, value in enumerate(voxel_axis)
        }
        return np.array(
            [lookup.get(float(value), np.nan) for value in flat], dtype=np.float64
        ).reshape(shape)
    return np.interp(flat, xp, fp).reshape(shape)


class VoxelToWorldIndex(Index):
    """Xarray index deriving world coordinates from geometry-dependent affines.

    Owns `z`/`y`/`x` jointly; voxel and nonspatial dimensions retain their ordinary
    Xarray indexes. `geometry_dims` records affine batch-axis names and ordering,
    independently of the parent array order or acquisition timestamp dependencies.
    World coordinates have only geometry and active voxel dimensions. Coordinates
    remain lazy through index reconstruction and ordinary slicing.

    World lookup requires a single geometry: first select a scalar on every
    geometry dimension, then select world coordinates in a separate `.sel` call.
    Xarray resolves their ordinary indexes separately from this world index.

    Parameters
    ----------
    index : xarray.indexes.CoordinateTransformIndex
        Index wrapping a `VoxelToWorldTransform`.
    voxel_to_world : numpy.typing.ArrayLike
        Homogeneous matrices in the transform's geometry dimension order.
    units : str, default: "mm"
        Shared physical unit of the world coordinates: `"mm"`, `"cm"`, `"m"`,
        `"um"`, or `"nm"`. Aliases such as `"millimeter"` or `"µm"` are stored in
        this canonical form.
    transforms : mapping[str, numpy.typing.ArrayLike], optional
        Space transforms keyed by target space name: each entry maps world space
        to the space named by its key. Values are affine for now: shared `(4, 4)`
        matrices or full geometry-shaped stacks, expressed in `units` like the
        world coordinates. Stored as `named_transforms`.

    Raises
    ------
    ValueError
        If `units` is not a recognized length unit.
    """

    def __init__(
        self,
        index: CoordinateTransformIndex,
        voxel_to_world: npt.ArrayLike,
        units: str = "mm",
        transforms: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        self._index = index
        # Copied so later mutation of the caller's matrix cannot move this array.
        self.voxel_to_world = np.array(voxel_to_world, dtype=np.float64)
        self.units = normalize_length_unit(units)
        self.named_transforms = _normalize_named_transforms(
            transforms, self.voxel_to_world.shape[:-2]
        )

    def with_named_transforms(self, transforms: Mapping[str, npt.ArrayLike]) -> Self:
        """Return a copy of this index with replaced space transforms.

        Parameters
        ----------
        transforms : mapping[str, numpy.typing.ArrayLike]
            New space transforms. Each entry maps world space to the space named by
            its key.

        Returns
        -------
        VoxelToWorldIndex
            Index sharing this index's voxel-to-world transform and units, with the
            new space transforms.
        """
        return type(self)(
            self._index,
            self.voxel_to_world,
            units=self.units,
            transforms=transforms,
        )

    @property
    def voxel_dims(self) -> tuple[str, ...]:
        """Active voxel dimensions.

        Returns
        -------
        tuple[str, ...]
            Active voxel dimension names.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        return tuple(transform.active_voxel_coords)

    @property
    def geometry_dims(self) -> tuple[str, ...]:
        """Return geometry-dependent dimension names in affine-axis order.

        Returns
        -------
        tuple[str, ...]
            Nonspatial dimensions selecting affine matrices; empty for shared geometry.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        return tuple(transform.geometry_coords)

    @property
    def fixed_voxel_coords(self) -> dict[str, float]:
        """Voxel-space coordinate value pinned by a prior scalar `isel` selection.

        The dimension was removed as an array dimension (e.g. by `.isel(k=0)`) but
        its contribution to the world coordinates is still tracked exactly, so it
        can later be reinstated by
        [canonicalize_voxeldata][voxeldata.validation.canonicalize_voxeldata].

        Returns
        -------
        dict[str, float]
            Pinned voxel-space coordinate value keyed by dimension name.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        return dict(transform.fixed_voxel_coords)

    @classmethod
    def from_affine(
        cls,
        active_voxel_coords: Mapping[str, npt.ArrayLike],
        voxel_to_world: npt.ArrayLike,
        *,
        units: str = "mm",
        geometry_coords: Mapping[str, npt.ArrayLike] | None = None,
        transforms: Mapping[str, npt.ArrayLike] | None = None,
    ) -> Self:
        """Create a voxel-to-world index from an affine.

        Parameters
        ----------
        active_voxel_coords : mapping[str, array-like]
            Ordered mapping from voxel dimension name (`k`/`j`/`i`) to its 1D
            voxel-space coordinates.
        voxel_to_world : numpy.typing.ArrayLike
            Homogeneous affine, shared or stacked in `geometry_coords` order.
            Full affines map `(k, j, i)` columns to `(z, y, x)` rows.
        units : str, default: "mm"
            Physical unit shared by every derived world coordinate.
        geometry_coords : mapping[str, numpy.typing.ArrayLike], optional
            Ordered 1D coordinate labels for arbitrary affine batch dimensions.
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            Space transforms, each mapping world space to the space named by its
            key.

        Returns
        -------
        VoxelToWorldIndex
            Index wrapping the resolved joint transform, always exposing world
            coordinates `z`/`y`/`x`.
        """
        affine = np.asarray(voxel_to_world, dtype=np.float64)
        transform = VoxelToWorldTransform(
            active_voxel_coords,
            affine,
            geometry_coords=geometry_coords,
        )
        return cls(
            CoordinateTransformIndex(transform),
            affine,
            units=units,
            transforms=transforms,
        )

    def create_variables(
        self, variables: Mapping[Any, Variable] | None = None
    ) -> dict[Hashable, Variable]:
        """Create coordinate variables from the wrapped transform index.

        Parameters
        ----------
        variables : mapping[Any, xarray.Variable], optional
            Unused compatibility argument required by Xarray's index API.

        Returns
        -------
        dict[Hashable, xarray.Variable]
            World coordinate variables, keyed by coordinate name. Native voxel and
            nonspatial coordinates retain their own indexes.
        """
        new_variables = dict(self._index.create_variables())
        # Always regenerated from self.units, never merged with whatever the
        # variable's own attrs happened to hold before -- this is what keeps units
        # correct even after an xarray operation (e.g. a broadcasting xr.where) that
        # rebuilds the variable without properly re-deriving it from this index.
        for variable in new_variables.values():
            variable.attrs["units"] = self.units
        return new_variables

    def rename(
        self,
        name_dict: Mapping[Any, Hashable],
        dims_dict: Mapping[Any, Hashable],
    ) -> Self:
        """Rename dimensions and coordinates, keeping the wrapped transform consistent.

        The default `xarray.Index.rename` only renames the base
        `CoordinateTransform` fields (`dims`, `coord_names`, `dim_size`); it does not
        touch this module's own transform-specific fields (`active_voxel_coords`,
        `fixed_voxel_coords`, and the affine's original dimension order), which would
        otherwise desync from the renamed dimensions.

        Parameters
        ----------
        name_dict : mapping[Any, Hashable]
            Mapping of current coordinate names to desired names.
        dims_dict : mapping[Any, Hashable]
            Mapping of current dimension names to desired names.

        Returns
        -------
        VoxelToWorldIndex
            Renamed index.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        if any(dims_dict.get(d, d) != d for d in VOXEL_DIMS) or any(
            name_dict.get(d, d) != d for d in WORLD_DIMS
        ):
            raise ValueError(
                "Native voxel and world coordinate names are fixed; rename nonspatial dimensions instead."
            )

        def _rename_dim(dim: str) -> str:
            return str(dims_dict.get(dim, dim))

        new_transform = VoxelToWorldTransform(
            {
                _rename_dim(dim): values
                for dim, values in transform.active_voxel_coords.items()
            },
            transform.voxel_to_world,
            fixed_voxel_coords={
                _rename_dim(dim): value
                for dim, value in transform.fixed_voxel_coords.items()
            },
            geometry_coords={
                _rename_dim(dim): values
                for dim, values in transform.geometry_coords.items()
            },
        )
        return type(self)(
            CoordinateTransformIndex(new_transform),
            self.voxel_to_world,
            units=self.units,
            transforms=self.named_transforms,
        )

    def isel(
        self, indexers: Mapping[Any, int | slice | np.ndarray | Variable]
    ) -> Self | None:
        """Preserve voxel-to-world geometry through indexing.

        A scalar indexer on a voxel dimension fixes that dimension (see
        `fixed_voxel_coords`) rather than dropping the geometry outright.

        Parameters
        ----------
        indexers : mapping[Any, int or slice or numpy.ndarray or xarray.Variable]
            Indexers keyed by dimension name.

        Returns
        -------
        VoxelToWorldIndex or None
            The indexed index, or `None` when the indexer is unsupported (a
            multi-dimensional fancy index) or every active dimension would be fixed.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        new_transform = transform.isel(indexers)
        if new_transform is None:
            return None
        new_transforms = self._isel_named_transforms(indexers)
        if new_transforms is None:
            return None
        return type(self)(
            CoordinateTransformIndex(new_transform),
            new_transform.voxel_to_world,
            units=self.units,
            transforms=new_transforms,
        )

    def _isel_named_transforms(
        self, indexers: Mapping[Any, int | slice | np.ndarray | Variable]
    ) -> dict[str, npt.NDArray[np.float64]] | None:
        """Index space transforms alongside the geometry.

        Parameters
        ----------
        indexers : mapping[Any, int or slice or numpy.ndarray or xarray.Variable]
            Indexers keyed by dimension name.

        Returns
        -------
        dict[str, numpy.ndarray] or None
            Indexed space transforms, or `None` when an indexer is unsupported.
            Shared `(4, 4)` transforms are unchanged; geometry-dependent stacks are
            sliced or reduced exactly like `voxel_to_world`.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        result = {}
        for name, affine in self.named_transforms.items():
            if affine.ndim == 2:
                result[name] = affine
            else:
                result[name], _ = _index_geometry(
                    affine, transform.geometry_coords, indexers
                )
        return result

    def sel(
        self, labels: dict[Any, Any], method=None, tolerance=None
    ) -> IndexSelResult:
        """Select by world coordinates.

        Each *requested* world coordinate is resolved independently per axis
        (supporting slices and single-axis queries, like an ordinary dimension
        coordinate) whenever its own affine row depends on exactly one voxel
        dimension -- true for every row on ordinary axis-aligned geometry, but also
        true for just one row of an otherwise-oblique affine (e.g. a probe swept
        along a physically world-aligned axis while the other two stay genuinely
        oblique). If any requested row depends on more than one voxel dimension,
        the whole query instead delegates to `CoordinateTransformIndex.sel`, which
        only supports point-wise `nearest` queries providing all axes at once.
        Affine terms that are zero up to single-precision noise are ignored when
        deciding which rows are axis-aligned. Labels sharing a dimension select one
        voxel per label, as with an ordinary Xarray index.

        Geometry dimensions have separate ordinary indexes. Select a scalar on
        every geometry dependency before selecting world coordinates in a separate
        call, for example `.isel(view=0).sel(z=..., y=..., x=...)`.

        Parameters
        ----------
        labels : dict[Any, Any]
            World coordinate labels to select, keyed by world coordinate name.
        method : str, optional
            Selection method. Unused when every requested axis resolves
            independently (per-axis selection always supports both exact and
            nearest lookup); forwarded to `CoordinateTransformIndex.sel` otherwise,
            defaulting to `"nearest"`.
        tolerance : float, optional
            Maximum absolute distance, in world units, between a requested label and
            the matched voxel's world coordinate, for exact and nearest lookup alike.
            If not provided, exact lookup uses `1e-8` to absorb float roundoff and
            nearest lookup accepts any label within the axis range. Point-wise
            lookup on oblique geometry follows the same rule per world axis: points
            outside the grid never match.

        Returns
        -------
        xarray.core.indexing.IndexSelResult
            Resolved voxel-dimension indexers.

        Raises
        ------
        ValueError
            If `data` still carries geometry-dependent (stacked) geometry and `labels`
            selects world coordinates; select all geometry dependencies first. Also
            if a range (slice) is requested on a world coordinate that depends on
            several voxel dimensions.
        KeyError
            If a world coordinate label or point is farther than `tolerance` from
            every voxel (for nearest lookup, only when a tolerance is given), or
            falls outside the grid by more than `tolerance`.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)

        coord_labels: dict[Hashable, Any] = {
            name: labels[name] for name in WORLD_DIMS if name in labels
        }
        if transform.geometry_coords:
            if coord_labels:
                dependencies = " and ".join(f"`{d}`" for d in transform.geometry_coords)
                raise ValueError(
                    f"Selecting world coordinates requires reducing {dependencies} to a scalar "
                    "first. Select geometry dimensions in a separate .isel()/.sel() call "
                    "before selecting world coordinates; a single combined call is not supported."
                )
            return IndexSelResult({})
        if not coord_labels:
            return IndexSelResult({})

        # A requested world coordinate is axis-aligned when its affine row has exactly
        # one nonzero column. Then it depends on one voxel dimension only. The test is
        # per row, not per affine: an oblique affine can still have one axis-aligned
        # row.
        linear = np.asarray(transform.voxel_to_world, dtype=np.float64)[:-1, :-1]
        negligible = get_negligible_linear_terms(linear)
        single_axis: dict[Hashable, tuple[int, int]] = {}
        for name in coord_labels:
            row = WORLD_DIMS.index(name)
            nonzero_columns = np.nonzero(~negligible[row])[0]
            if nonzero_columns.size == 1:
                single_axis[name] = (row, int(nonzero_columns[0]))

        # If any requested coordinate is not axis-aligned, the whole query goes to
        # `CoordinateTransformIndex.sel`, which supports only nearest lookup with
        # all axes given at once.
        if len(single_axis) != len(coord_labels):
            ranges = [
                str(name)
                for name, label in coord_labels.items()
                if isinstance(label, slice)
            ]
            if ranges:
                # The delegated lookup fails on slices with an arithmetic TypeError
                # that says nothing about the geometry.
                raise ValueError(
                    f"Cannot select a range of world coordinate(s) {ranges} on "
                    "oblique geometry: they depend on several voxel dimensions, so a "
                    "range does not select a rectangular block of voxels. Select the "
                    "voxel nearest to a full (z, y, x) point with method='nearest', "
                    "or select voxels by index with .isel()."
                )
            # Xarray's transform index only accepts Variable/DataArray labels;
            # scalars become 0D variables so a point query returns one sample.
            point_labels = {
                name: label
                if isinstance(label, Variable | xr.DataArray)
                else Variable((), label)
                if np.ndim(label) == 0
                else label
                for name, label in coord_labels.items()
            }
            # Unmatched positions are NaN; the delegated lookup rounds them before
            # they are rejected below, which would otherwise warn on the cast.
            with np.errstate(invalid="ignore"):
                result = self._index.sel(
                    point_labels, method=method or "nearest", tolerance=tolerance
                )
            self._require_point_matches(point_labels, tolerance)
            return result

        # Each axis-aligned coordinate resolves on its own voxel dimension. This
        # path supports slices, exact lookup, and nearest lookup.
        dim_indexers: dict[Hashable, Any] = {}
        # An explicit tolerance also bounds nearest matches, as for ordinary
        # Xarray indexes; without one, nearest lookup accepts any in-range label.
        bound_matches = method != "nearest" or tolerance is not None
        if tolerance is None:
            tolerance = 1e-8
        for name, (row, column) in single_axis.items():
            dim = VOXEL_DIMS[column]
            scale = linear[row, column]
            offset = transform.voxel_to_world[row, -1]
            label = coord_labels[name]
            # The world coordinates users read include the negligible off-axis terms
            # that this per-axis lookup ignores, so labels taken from the array may
            # differ from the per-axis values by up to their largest contribution.
            axis_tolerance = tolerance + sum(
                abs(linear[row, other])
                * _get_voxel_extent(transform, VOXEL_DIMS[other])
                for other in range(linear.shape[1])
                if other != column
            )
            if dim in transform.fixed_voxel_coords:
                # A scalar `isel` reduced this dim, so the array lies in a single world
                # plane. Validate the label against that plane instead of silently
                # dropping it; there is no dimension left to emit an indexer (or an
                # empty result) for, so a miss must raise.
                plane = scale * transform.fixed_voxel_coords[dim] + offset
                if isinstance(label, slice):
                    hit = pd.Index([plane]).slice_indexer(
                        label.start, label.stop, label.step
                    )
                    matched = len(range(*hit.indices(1))) == 1
                else:
                    matched = not bound_matches or bool(
                        np.all(
                            np.abs(np.asarray(label, dtype=np.float64) - plane)
                            <= axis_tolerance
                        )
                    )
                if not matched:
                    raise KeyError(
                        f"World coordinate {name}={label!r} does not match the "
                        f"fixed plane {name}={plane!r} (dimension {dim!r} was "
                        "reduced to a scalar)."
                    )
                continue
            voxel_axis = transform.active_voxel_coords[dim]
            if isinstance(label, slice):
                values = scale * voxel_axis + offset
                dim_indexers[dim] = pd.Index(values).slice_indexer(
                    label.start, label.stop, label.step
                )

            else:
                label_array = np.asarray(label, dtype=np.float64)
                voxel_label = (label_array - offset) / scale
                position = _reverse_lookup_positions(voxel_label, voxel_axis)
                # `np.interp` clamps out-of-domain queries to the boundary sample
                # instead of raising, so the domain check runs on the label itself
                # rather than on the already-clamped `position`. Both checks compare
                # world coordinates, so `tolerance` means the same distance on every
                # axis regardless of voxel spacing.
                world_axis = scale * voxel_axis + offset
                valid = (
                    ~np.isnan(position)
                    & (label_array >= np.min(world_axis) - axis_tolerance)
                    & (label_array <= np.max(world_axis) + axis_tolerance)
                )
                if bound_matches:
                    snapped = np.rint(np.nan_to_num(position)).astype(int)
                    valid &= np.abs(label_array - world_axis[snapped]) <= axis_tolerance
                if not np.all(valid):
                    raise KeyError(
                        f"World coordinate {name}={label!r} not found along "
                        f"dimension {dim!r}."
                    )
                indexer = np.rint(position).astype(int)
                # Labels with their own dimensions request one voxel per label, as
                # for an ordinary Xarray index. A plain array indexer would select
                # the outer product of the per-axis matches instead.
                if isinstance(label, Variable | xr.DataArray):
                    indexer = Variable(label.dims, indexer)
                dim_indexers[dim] = indexer
        return IndexSelResult(dim_indexers)

    def _require_point_matches(
        self, point_labels: Mapping[Hashable, Any], tolerance: float | None
    ) -> None:
        """Reject world points that the oblique lookup cannot honestly match.

        `CoordinateTransformIndex.sel` clamps points outside the grid to its
        nearest edge sample and ignores `tolerance`. This applies the same rules
        as the axis-aligned path.

        Parameters
        ----------
        point_labels : mapping[Hashable, Any]
            Requested `z`/`y`/`x` labels, as arrays or Xarray objects of one shape.
        tolerance : float, optional
            Maximum absolute distance, in world units and per world axis, between a
            requested point and its matched voxel. If not provided, any point
            inside the grid matches.

        Raises
        ------
        KeyError
            If a point lies outside the grid, has no matching voxel label, or is
            farther than `tolerance` from its matched voxel.
        """
        transform = self._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        affine = np.asarray(transform.voxel_to_world, dtype=np.float64)
        world = np.stack(
            [
                np.asarray(getattr(point_labels[name], "values", point_labels[name]))
                for name in WORLD_DIMS
            ]
        ).astype(np.float64)
        points = world.reshape(len(WORLD_DIMS), -1)
        voxels = (
            np.linalg.inv(affine) @ np.vstack([points, np.ones(points.shape[1])])
        )[:-1]

        # The grid edge nearest to each point: active dimensions are clamped to
        # their label range, and a scalar-selected dimension keeps the point's own
        # value so that distance from the selected plane is only bounded by an
        # explicit tolerance, as on the axis-aligned path.
        edge = voxels.copy()
        matched = voxels.copy()
        found = np.ones(points.shape[1], dtype=bool)
        for row, dim in enumerate(VOXEL_DIMS):
            if dim in transform.fixed_voxel_coords:
                matched[row] = transform.fixed_voxel_coords[dim]
                continue
            voxel_axis = np.asarray(transform.active_voxel_coords[dim], np.float64)
            edge[row] = np.clip(voxels[row], np.min(voxel_axis), np.max(voxel_axis))
            position = _reverse_lookup_positions(voxels[row], voxel_axis)
            found &= ~np.isnan(position)
            matched[row] = voxel_axis[np.rint(np.nan_to_num(position)).astype(int)]

        linear, offset = affine[:-1, :-1], affine[:-1, -1:]
        # Without a tolerance, only float roundoff separates a point from the grid.
        grid_tolerance = 1e-8 if tolerance is None else tolerance
        valid = found & np.all(
            np.abs(points - (linear @ edge + offset)) <= grid_tolerance, axis=0
        )
        if tolerance is not None:
            valid &= np.all(
                np.abs(points - (linear @ matched + offset)) <= tolerance, axis=0
            )
        if not np.all(valid):
            point = dict(zip(WORLD_DIMS, points[:, ~valid][:, 0].tolist(), strict=True))
            raise KeyError(
                f"World point {point!r} not found: it lies outside the grid or "
                "farther than the tolerance from the nearest voxel."
            )

    def join(self, other: Index, how: str = "inner") -> Self:
        """Align indexes on the same world grid, merging their space transforms.

        Parameters
        ----------
        other : xarray.Index
            The other index Xarray is trying to align with this one.
        how : str, default: "inner"
            Join method requested by Xarray.

        Returns
        -------
        VoxelToWorldIndex
            This index, carrying the union of both indexes' space transforms, when
            `other` represents the same world grid.

        Raises
        ------
        ValueError
            If `other` represents a different world grid, or both indexes carry a
            transform to the same space with different values.
        """
        if self._grid_equals(other):
            assert isinstance(other, VoxelToWorldIndex)
            if _named_transforms_match(self.named_transforms, other.named_transforms):
                return self
            return self.with_named_transforms(
                _union_named_transforms(self.named_transforms, other.named_transforms)
            )
        raise ValueError(
            f"Cannot automatically align VoxelData arrays using join={how!r}: "
            f"{self._describe_mismatch(other)}"
        )

    def reindex_like(self, other: Index) -> dict[Hashable, Any]:
        """Reindex onto an index of the same world grid, rejecting other grids.

        Parameters
        ----------
        other : xarray.Index
            The other index Xarray is trying to reindex against.

        Returns
        -------
        dict[Hashable, Any]
            Positional indexers when `other` represents the same world grid: empty
            if both carry the same space transforms, otherwise an identity indexer
            on one voxel dimension.

        Raises
        ------
        ValueError
            If `other` represents a different world grid.
        """
        if self._grid_equals(other):
            assert isinstance(other, VoxelToWorldIndex)
            if _named_transforms_match(self.named_transforms, other.named_transforms):
                return {}
            # Without indexers Xarray keeps each object's own index, dropping the
            # transforms merged by `join`. An identity indexer makes it install the
            # aligned index; Xarray turns it back into a full slice, so no data is
            # copied (see `reindex_variables` in
            # https://github.com/pydata/xarray/blob/main/xarray/structure/alignment.py).
            transform = self._index.transform
            assert isinstance(transform, VoxelToWorldTransform)
            dim = self.voxel_dims[0]
            return {dim: np.arange(len(transform.active_voxel_coords[dim]))}
        raise ValueError(
            "Cannot automatically reindex VoxelData arrays: "
            f"{self._describe_mismatch(other)}"
        )

    def _describe_mismatch(self, other: Index) -> str:
        """Explain why `other` represents a different world grid, and how to fix it.

        Parameters
        ----------
        other : xarray.Index
            The index that failed to align with this one.

        Returns
        -------
        str
            The cause of the mismatch and the operation that resolves it.
        """
        if not isinstance(other, VoxelToWorldIndex):
            return f"the other array has a {type(other).__name__} instead."
        if self.units != other.units:
            return (
                f"their world units differ ({self.units!r} and {other.units!r}). "
                "Convert one with .vd.convert_world_units() first."
            )
        transform = self._index.transform
        other_transform = other._index.transform
        assert isinstance(transform, VoxelToWorldTransform)
        assert isinstance(other_transform, VoxelToWorldTransform)
        if self.geometry_dims == other.geometry_dims and all(
            np.array_equal(
                transform.geometry_coords[d], other_transform.geometry_coords[d]
            )
            for d in self.geometry_dims
        ):
            if np.allclose(transform.voxel_to_world, other_transform.voxel_to_world):
                return (
                    "they share a world grid but cover different voxels. Select "
                    "the same voxel labels in both first, for example with "
                    "a.sel(k=b.k, j=b.j, i=b.i)."
                )
            # Error path only, so comparing every world coordinate is affordable.
            if transform.dim_size == other_transform.dim_size and all(
                np.allclose(world, other_world)
                for world, other_world in zip(
                    transform.generate_coords().values(),
                    other_transform.generate_coords().values(),
                    strict=True,
                )
            ):
                return (
                    "they occupy the same world grid with different voxel labels. "
                    "Relabel one with .vd.reindex_voxels_like() first."
                )
        return "they lie on different world grids. Resample one onto the other first."

    def equals(
        self, other: Index, *, exclude: frozenset[Hashable] | None = None
    ) -> bool:
        """Check equality with another voxel-to-world index.

        Xarray only merges space transforms through `join` when indexes differ, so
        equality covers them: arrays on the same grid with different transforms are
        aligned rather than silently keeping the first array's transforms.

        Parameters
        ----------
        other : xarray.Index
            Index to compare against.
        exclude : frozenset[Hashable], optional
            Dimensions to ignore, as used by Xarray's alignment machinery when
            checking whether indexes can be concatenated along one of them. With
            geometry dimensions excluded, space transforms are not compared:
            `concat` merges them.

        Returns
        -------
        bool
            Whether the two indexes represent the same world grid and, unless
            geometry dimensions are excluded, carry the same space transforms.
        """
        if not self._grid_equals(other, exclude=exclude):
            return False
        if set(exclude or ()) & set(self.geometry_dims):
            return True
        assert isinstance(other, VoxelToWorldIndex)
        return _named_transforms_match(self.named_transforms, other.named_transforms)

    def _grid_equals(
        self, other: Index, *, exclude: frozenset[Hashable] | None = None
    ) -> bool:
        """Check whether another index represents the same world grid.

        Parameters
        ----------
        other : xarray.Index
            Index to compare against.
        exclude : frozenset[Hashable], optional
            Dimensions to ignore, as used by Xarray's alignment machinery when
            checking whether indexes can be concatenated along one of them (e.g.
            `xr.concat(..., dim="view")` first aligns every other dimension while
            excluding `"view"` from the comparison). Excluded geometry labels and
            affine values are not compared; remaining geometry labels, units, voxel
            coordinates, and fixed voxel dimensions must still match.

        Returns
        -------
        bool
            Whether the two indexes have equal units, affines, and wrapped transforms
            (or, with geometry dimensions excluded, matching remaining geometry).
            Space transforms are not compared.
        """
        if not isinstance(other, VoxelToWorldIndex):
            return False
        self_transform = self._index.transform
        other_transform = other._index.transform
        assert isinstance(self_transform, VoxelToWorldTransform)
        assert isinstance(other_transform, VoxelToWorldTransform)
        excluded = set(exclude or ()) & set(self.geometry_dims)
        if excluded:
            if (
                self.geometry_dims != other.geometry_dims
                or self.voxel_dims != other.voxel_dims
            ):
                return False
            return (
                self.units == other.units
                and self_transform.fixed_voxel_coords
                == other_transform.fixed_voxel_coords
                and all(
                    np.array_equal(
                        self_transform.active_voxel_coords[d],
                        other_transform.active_voxel_coords[d],
                    )
                    for d in self.voxel_dims
                )
                and all(
                    np.array_equal(
                        self_transform.geometry_coords[d],
                        other_transform.geometry_coords[d],
                    )
                    for d in self.geometry_dims
                    if d not in excluded
                )
            )
        return (
            self.units == other.units
            and self.voxel_to_world.shape == other.voxel_to_world.shape
            and voxel_affines_match(self.voxel_to_world, other.voxel_to_world)
            and bool(
                cast(Index, self._index).equals(
                    cast(Index, other._index), exclude=exclude
                )
            )
        )

    @classmethod
    def concat(
        cls,
        indexes: Sequence[Index],
        dim: Hashable,
        positions: Iterable[Iterable[int]] | None = None,
    ) -> Self:
        """Concatenate indexes along an existing geometry-dependent dimension.

        Parameters
        ----------
        indexes : sequence[xarray.Index]
            Indexes to concatenate, in `xarray.concat`'s array order. Each must
            depend on the concatenation dimension. Other geometry labels, units,
            voxel coordinates, and fixed voxel dimensions must match.
        dim : Hashable
            Existing geometry dimension being concatenated. Spatial concatenation
            is not supported. Other geometry coordinates and voxel labels must match.
        positions : iterable[iterable[int]], optional
            Explicit positions are not supported; omit to follow input order.

        Returns
        -------
        VoxelToWorldIndex
            Index with concatenated geometry labels, affine stacks, and space
            transforms.

        Raises
        ------
        ValueError
            If any index does not depend on `dim`, other geometry differs,
            or explicit concat positions are supplied.
        """
        if positions is not None:
            raise ValueError(
                "Explicit concat positions are not supported for geometry indexes."
            )
        first_index = indexes[0]
        assert isinstance(first_index, VoxelToWorldIndex)
        first = first_index._index.transform
        assert isinstance(first, VoxelToWorldTransform)
        transforms: list[VoxelToWorldTransform] = []
        if dim not in first.geometry_coords:
            raise ValueError(
                f"Cannot concatenate along {dim!r}; every input must already depend on that geometry dimension."
            )
        for index in indexes:
            if (
                not isinstance(index, VoxelToWorldIndex)
                or dim not in index.geometry_dims
            ):
                raise ValueError(
                    "Every input must already be geometry-dependent along the concatenation dimension."
                )
            if index.units != first_index.units or not first_index.equals(
                index, exclude=frozenset({dim})
            ):
                raise ValueError(
                    "Cannot concatenate indexes with different spatial geometry or geometry dimensions."
                )
            transform = index._index.transform
            assert isinstance(transform, VoxelToWorldTransform)
            transforms.append(transform)
        assert isinstance(dim, str)
        axis = first_index.geometry_dims.index(dim)
        coords = dict(first.geometry_coords)
        coords[dim] = np.concatenate([t.geometry_coords[dim] for t in transforms])
        affine = np.concatenate([t.voxel_to_world for t in transforms], axis=axis)
        transform = VoxelToWorldTransform(
            first.active_voxel_coords,
            affine,
            fixed_voxel_coords=first.fixed_voxel_coords,
            geometry_coords=coords,
        )
        return cls(
            CoordinateTransformIndex(transform),
            affine,
            units=first_index.units,
            transforms=_concat_named_transforms(
                [cast(VoxelToWorldIndex, i) for i in indexes], axis=axis
            ),
        )


def _normalize_named_transforms(
    transforms: Mapping[str, npt.ArrayLike] | None,
    geometry_shape: tuple[int, ...],
) -> dict[str, npt.NDArray[np.float64]]:
    """Validate and normalize space transforms.

    Parameters
    ----------
    transforms : mapping[str, numpy.typing.ArrayLike], optional
        Space transforms, each mapping world space to the space named by its key.
    geometry_shape : tuple[int, ...]
        Expected ordered affine batch shape; empty for shared geometry.

    Returns
    -------
    dict[str, numpy.ndarray]
        Validated shared or complete geometry-shaped float64 affine arrays.

    Raises
    ------
    TypeError
        If a transform is not a numeric array: only affine transforms are supported
        for now.
    ValueError
        If an affine has an incompatible shape, non-finite value, or invalid
        homogeneous final row.
    """
    if transforms is None:
        return {}
    result: dict[str, npt.NDArray[np.float64]] = {}
    for name, transform in transforms.items():
        affine = np.asarray(transform)
        if affine.dtype.kind not in "biuf":
            raise TypeError(
                f"Transform {name!r} must be an affine matrix; only affine transforms "
                f"are supported for now. Got {type(transform).__name__}."
            )
        # Copied so later mutation of the caller's matrix cannot change the transform.
        array = np.array(affine, dtype=np.float64)
        if array.shape not in ((4, 4), (*geometry_shape, 4, 4)):
            raise ValueError(
                f"Transform {name!r} must have shape (4, 4) or {(*geometry_shape, 4, 4)}, got {array.shape}."
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Transform {name!r} contains non-finite values.")
        if not np.allclose(array[..., -1, :], np.array([0.0, 0.0, 0.0, 1.0])):
            raise ValueError(
                f"Transform {name!r} must have a homogeneous last row [0, 0, 0, 1]."
            )
        result[name] = array
    return result


def _named_transforms_match(
    first: Mapping[str, npt.NDArray[np.float64]],
    second: Mapping[str, npt.NDArray[np.float64]],
) -> bool:
    """Check whether two sets of space transforms are equal.

    Parameters
    ----------
    first, second : mapping[str, numpy.ndarray]
        Space transforms keyed by target space name.

    Returns
    -------
    bool
        Whether both carry the same names with matching shapes and values.
    """
    return first.keys() == second.keys() and not _find_conflicting_transforms(
        first, second
    )


def _find_conflicting_transforms(
    first: Mapping[str, npt.NDArray[np.float64]],
    second: Mapping[str, npt.NDArray[np.float64]],
) -> list[str]:
    """Find the target spaces both sides transform to differently.

    Parameters
    ----------
    first, second : mapping[str, numpy.ndarray]
        Space transforms keyed by target space name.

    Returns
    -------
    list[str]
        Sorted names present on both sides with different shapes or values.
    """
    return sorted(
        name
        for name in first.keys() & second.keys()
        if first[name].shape != second[name].shape
        or not np.allclose(first[name], second[name])
    )


def _union_named_transforms(
    first: Mapping[str, npt.NDArray[np.float64]],
    second: Mapping[str, npt.NDArray[np.float64]],
) -> dict[str, npt.NDArray[np.float64]]:
    """Merge the space transforms of two indexes on the same world grid.

    Arrays on the same world grid share a world space, so a transform known to
    one of them is valid for both.

    Parameters
    ----------
    first, second : mapping[str, numpy.ndarray]
        Space transforms keyed by target space name.

    Returns
    -------
    dict[str, numpy.ndarray]
        Every transform of either side; shared names keep `first`'s values.

    Raises
    ------
    ValueError
        If both carry a transform to the same space with different values or shapes.
    """
    conflicts = _find_conflicting_transforms(first, second)
    if conflicts:
        raise ValueError(
            "Cannot automatically align VoxelData arrays: their space transforms to "
            f"{conflicts!r} differ. Make them agree with .vd.assign_transforms(), or "
            "remove one side's with .vd.drop_transforms(), first."
        )
    return {**second, **first}


def _concat_named_transforms(
    indexes: Sequence[VoxelToWorldIndex],
    *,
    axis: int = 0,
) -> dict[str, npt.NDArray[np.float64]]:
    """Merge space transforms across geometry-concatenated indexes.

    Parameters
    ----------
    indexes : sequence[VoxelToWorldIndex]
        Indexes being concatenated along a geometry dimension, in order.
    axis : int, default: 0
        Affine batch axis corresponding to the concatenation dimension.

    Returns
    -------
    dict[str, numpy.ndarray]
        Union of space transforms. Shared transforms must match across every index
        and are kept once; geometry-dependent stacks concatenate along `axis`.

    Raises
    ------
    ValueError
        If the indexes carry different target space names, or mix shared and
        geometry-dependent transforms for the same name.
    """
    if not indexes:
        return {}
    names = set(indexes[0].named_transforms)
    for index in indexes[1:]:
        if set(index.named_transforms) != names:
            raise ValueError(
                "Cannot concatenate VoxelToWorldIndex objects with different space "
                f"transforms: {sorted(names)} vs {sorted(index.named_transforms)}."
            )
    result: dict[str, npt.NDArray[np.float64]] = {}
    for name in names:
        affines = [index.named_transforms[name] for index in indexes]
        if all(affine.ndim == 2 for affine in affines):
            first_affine = affines[0]
            if not all(np.allclose(affine, first_affine) for affine in affines[1:]):
                raise ValueError(
                    f"Shared transform {name!r} differs across concatenated indexes."
                )
            result[name] = first_affine
        elif all(affine.ndim > 2 for affine in affines):
            result[name] = np.concatenate(affines, axis=axis)
        else:
            raise ValueError(
                f"Transform {name!r} mixes shared and geometry-dependent stacks across "
                "concatenated indexes."
            )
    return result


def _validate_voxel_to_world_affine(
    affine: npt.NDArray[np.float64],
    ndim: int,
    *,
    geometry_shape: tuple[int, ...],
) -> None:
    """Validate a voxel-to-world affine's shape, finiteness, and homogeneous row.

    Parameters
    ----------
    affine : (ndim+1, ndim+1) numpy.ndarray or (*geometry_shape, ndim+1, ndim+1) numpy.ndarray
        Homogeneous affine, or a stack of one such affine per geometry.
    ndim : int
        Number of spatial dimensions the affine covers.
    geometry_shape : tuple[int, ...]
        Expected ordered affine batch shape.

    Raises
    ------
    ValueError
        If the affine shape does not match, or any matrix is nonfinite or has an
        invalid homogeneous final row.
    """
    expected_shape = (*geometry_shape, ndim + 1, ndim + 1)
    if affine.shape != expected_shape:
        raise ValueError(
            f"voxel_to_world stack length or matrix shape must match geometry dimensions: "
            f"must have shape {expected_shape}, got {affine.shape}."
        )
    homogeneous_row = np.zeros(ndim + 1)
    homogeneous_row[-1] = 1.0
    if not np.all(np.isfinite(affine)) or not np.allclose(
        affine[..., -1, :], homogeneous_row
    ):
        raise ValueError(
            "Each affine must be finite with a valid homogeneous final row."
        )


class VoxelToWorldTransform(CoordinateTransform):
    """Coordinate transform from voxel-space coordinates to world space.

    The transform combines:

    1. a dense array-position -> voxel-space lookup using the 1D coordinate arrays
       attached to each dimension, and
    2. a homogeneous affine that maps voxel-space coordinates to world-space
       coordinates.

    This lets a dense array with dimensions `(k, j, i)` carry irregular voxel-space
    coordinates such as `i = [0, 2, 3]`, while still exposing exact world coordinates
    through Xarray's `CoordinateTransformIndex`.

    Voxel dimensions are always exactly `(k, j, i)`, and world coordinates are always
    exactly `(z, y, x)` in that fixed row order. A voxel dimension can become "fixed" (see
    `fixed_voxel_coords`) when a scalar `isel` selection removes it as an array
    dimension, but it is never dropped from the affine: the affine itself is never
    reduced so a fixed dimension's contribution to the world coordinates stays exact,
    and a fixed dimension can later be reinstated (e.g. by
    [canonicalize_voxeldata][voxeldata.validation.canonicalize_voxeldata]) without any
    loss of precision.

    Parameters
    ----------
    active_voxel_coords : mapping[str, array-like]
        Ordered mapping from active dimension name `(k, j, i)` to its 1D voxel-space
        coordinates.
    voxel_to_world : (4, 4) or (*geometry_shape, 4, 4) numpy.ndarray
        Homogeneous affine mapping voxel-space to world-space. The input column order
        must be `(k, j, i)`. The output row order must be `(z, y, x)`. Leading
        axes match `geometry_coords` in order and size.
    fixed_voxel_coords : mapping[str, float], optional
        Voxel-space coordinate value pinned for each dimension that was removed as an
        array dimension by a scalar `isel` selection.
    geometry_coords : mapping[str, numpy.typing.ArrayLike], optional
        Ordered 1D coordinate labels for every nonspatial affine batch dimension.
        Omit for a single shared affine. Spatial coordinate conventions do not change.

    Raises
    ------
    ValueError
        If any voxel coordinate is not 1D, if `active_voxel_coords` and
        `fixed_voxel_coords` together do not exactly cover `voxeldata._dims.VOXEL_DIMS`,
        if the affine shape does not match `geometry_coords`, or if any affine is
        nonfinite or has an invalid homogeneous final row.
    """

    active_voxel_coords: dict[str, npt.NDArray[np.float64]]
    voxel_to_world: npt.NDArray[np.float64]
    fixed_voxel_coords: dict[str, float]
    geometry_coords: dict[str, np.ndarray]

    def __init__(
        self,
        active_voxel_coords: Mapping[str, npt.ArrayLike],
        voxel_to_world: npt.ArrayLike,
        *,
        fixed_voxel_coords: Mapping[str, float] | None = None,
        geometry_coords: Mapping[str, npt.ArrayLike] | None = None,
    ) -> None:
        active_voxel_coords_np = {
            str(dim): np.asarray(values, dtype=np.float64)
            for dim, values in active_voxel_coords.items()
        }
        fixed = {
            str(dim): float(value) for dim, value in (fixed_voxel_coords or {}).items()
        }
        ndim = len(VOXEL_DIMS)

        if not active_voxel_coords_np:
            raise ValueError("VoxelToWorldTransform requires at least one active dim.")
        if (
            set(active_voxel_coords_np) | set(fixed) != set(VOXEL_DIMS)
            or len(active_voxel_coords_np) + len(fixed) != ndim
        ):
            raise ValueError(
                f"active_voxel_coords {tuple(active_voxel_coords_np)!r} and fixed_voxel_coords "
                f"{tuple(fixed)!r} together must exactly cover {VOXEL_DIMS!r}."
            )

        for dim, values in active_voxel_coords_np.items():
            if values.ndim != 1:
                raise ValueError(
                    f"Voxel coordinate {dim!r} must be 1D, got shape {values.shape}."
                )

        # Copied so later mutation of the caller's matrix cannot move the grid.
        affine = np.array(voxel_to_world, dtype=np.float64)
        coords = {
            str(dim): np.asarray(values)
            for dim, values in (geometry_coords or {}).items()
        }
        for dim, values in coords.items():
            if dim in (*VOXEL_DIMS, *WORLD_DIMS) or values.ndim != 1:
                raise ValueError(
                    f"Geometry coordinate {dim!r} must be a nonspatial 1D coordinate."
                )
        _validate_voxel_to_world_affine(
            affine,
            ndim,
            geometry_shape=tuple(len(v) for v in coords.values()),
        )
        dim_size = {dim: len(values) for dim, values in coords.items()}
        dim_size.update(
            {dim: len(values) for dim, values in active_voxel_coords_np.items()}
        )
        super().__init__(coord_names=WORLD_DIMS, dim_size=dim_size)
        self.active_voxel_coords = active_voxel_coords_np
        self.voxel_to_world = affine
        self.fixed_voxel_coords = fixed
        self.geometry_coords = coords

    def forward(self, dim_positions: dict[str, Any]) -> dict[Hashable, Any]:
        """Transform dense array positions into world coordinates.

        Parameters
        ----------
        dim_positions : dict[str, Any]
            Dense integer array positions keyed by the dimensions in `self.dims`.

        Returns
        -------
        dict[Hashable, Any]
            World-space coordinate values keyed by `self.coord_names`.
        """
        positions = np.broadcast_arrays(
            *(np.asarray(dim_positions[d]) for d in self.dims)
        )
        by_dim = dict(zip(self.dims, positions, strict=True))
        geometry_positions = tuple(by_dim[d].astype(int) for d in self.geometry_coords)
        voxel_values = {
            d: self.active_voxel_coords[d][by_dim[d]] for d in self.active_voxel_coords
        }
        result = {}
        for row, name in enumerate(self.coord_names):
            value = np.broadcast_to(
                self.voxel_to_world[..., row, -1][geometry_positions],
                positions[0].shape,
            ).copy()
            for column, dim in enumerate(VOXEL_DIMS):
                labels = voxel_values.get(dim, self.fixed_voxel_coords.get(dim))
                value += (
                    self.voxel_to_world[..., row, column][geometry_positions] * labels
                )
            result[name] = value
        return result

    def reverse(self, coord_labels: dict[Hashable, Any]) -> dict[str, Any]:
        """Transform world coordinates back into dense array positions.

        The returned positions are floating-point dense positions. Xarray rounds them
        during nearest-neighbour selection.

        Parameters
        ----------
        coord_labels : dict[Hashable, Any]
            World-space coordinate labels keyed by `self.coord_names`.

        Returns
        -------
        dict[str, Any]
            Dense array positions keyed by `self.dims`.

        Raises
        ------
        ValueError
            If this transform is geometry-dependent. Geometry dependencies must be
            reduced to a single affine before reverse world-coordinate lookup
            (see `VoxelToWorldIndex.sel`).
        """
        if self.geometry_coords:
            raise ValueError(
                "Reverse world-coordinate lookup requires a single "
                f"geometry; select a scalar for geometry dimensions {tuple(self.geometry_coords)!r} first."
            )
        world_values = [np.asarray(coord_labels[name]) for name in self.coord_names]
        shape = np.asarray(world_values[0]).shape
        ones = np.ones(shape, dtype=np.float64)
        stacked = np.stack([*world_values, ones], axis=0).reshape(
            len(self.coord_names) + 1, -1
        )
        voxel_values = (np.linalg.inv(self.voxel_to_world) @ stacked).reshape(
            (len(VOXEL_DIMS) + 1, *shape)
        )

        dim_positions: dict[str, Any] = {}
        for i, dim in enumerate(VOXEL_DIMS):
            if dim not in self.dims:
                continue
            dim_positions[dim] = _reverse_lookup_positions(
                voxel_values[i].reshape(-1), self.active_voxel_coords[dim]
            ).reshape(shape)
        return dim_positions

    def equals(
        self,
        other: CoordinateTransform,
        *,
        exclude: frozenset[Hashable] | None = None,
    ) -> bool:
        """Check equality with another voxel-space affine transform.

        Parameters
        ----------
        other : xarray.indexes.CoordinateTransform
            Transform to compare against.
        exclude : frozenset[Hashable], optional
            Unused compatibility argument required by Xarray's transform API.

        Returns
        -------
        bool
            Whether the two transforms have identical coordinate names, dimensions,
            voxel-space coordinates, fixed voxel coordinates, and affine.
        """
        if not isinstance(other, VoxelToWorldTransform):
            return False
        geometry_equal = tuple(self.geometry_coords) == tuple(
            other.geometry_coords
        ) and all(
            np.array_equal(values, other.geometry_coords[dim])
            for dim, values in self.geometry_coords.items()
        )
        return (
            self.dims == other.dims
            and self.fixed_voxel_coords == other.fixed_voxel_coords
            and geometry_equal
            and all(
                np.array_equal(
                    self.active_voxel_coords[dim], other.active_voxel_coords[dim]
                )
                for dim in self.active_voxel_coords
            )
            and self.voxel_to_world.shape == other.voxel_to_world.shape
            and voxel_affines_match(self.voxel_to_world, other.voxel_to_world)
        )

    def isel(self, indexers: Mapping[str, Any]) -> Self | None:
        """Return the indexed transform, or `None` for unsupported indexers.

        Scalar (0D) indexers fix the corresponding dimension (see
        `fixed_voxel_coords`) rather than dropping the transform outright.

        Parameters
        ----------
        indexers : mapping[str, Any]
            Indexers keyed by dimension name, covering any subset of `self.dims`.

        Returns
        -------
        VoxelToWorldTransform or None
            The updated transform, or `None` when an indexer is unsupported (a
            multi-dimensional fancy index) or every active dimension would be fixed.
            A scalar geometry indexer selects the corresponding matrices and
            removes that dependency. Scalar spatial selections instead retain the
            native label in `fixed_voxel_coords`.
        """
        for dim, indexer in indexers.items():
            if dim not in self.dims or isinstance(indexer, slice):
                continue
            values = np.asarray(indexer)
            if values.size and values.dtype.kind not in "iub":
                return None
            if values.ndim > 1 and not isinstance(indexer, Variable | xr.DataArray):
                return None
        new_affine, coords = _index_geometry(
            self.voxel_to_world, self.geometry_coords, indexers
        )
        new_active = dict(self.active_voxel_coords)
        new_fixed = dict(self.fixed_voxel_coords)
        for dim, indexer in indexers.items():
            if dim not in new_active:
                continue
            if _is_scalar_indexer(indexer):
                new_fixed[dim] = float(
                    new_active.pop(dim)[_scalar_indexer_value(indexer)]
                )
            else:
                if isinstance(indexer, Variable):
                    if indexer.ndim != 1 or indexer.dims != (dim,):
                        return None
                    indexer = indexer.values
                values = new_active[dim][indexer]
                if values.ndim != 1:
                    return None
                new_active[dim] = values
        if not new_active:
            return None
        return type(self)(
            new_active, new_affine, fixed_voxel_coords=new_fixed, geometry_coords=coords
        )

    def __repr__(self) -> str:
        """Return a compact repr."""
        return (
            f"VoxelToWorldTransform(dims={self.dims!r}, "
            f"coord_names={self.coord_names!r})"
        )


def assign_index[T: (xr.DataArray, xr.Dataset)](
    data: T,
    voxel_to_world: npt.ArrayLike,
    *,
    units: str = "mm",
    transforms: Mapping[str, npt.ArrayLike] | None = None,
    geometry_dims: tuple[str, ...] | None = None,
) -> T:
    """Attach world coordinates to a DataArray, making it a VoxelData array.

    `data` must carry all three native voxel dims `k`/`j`/`i` (a lower-dimensional
    slice is represented as a singleton voxel dim, never a missing one). The
    resulting world coordinates are always `z`/`y`/`x`: a world coordinate's affine
    row is, in general (e.g. an oblique/rotated affine), a linear combination of
    every voxel dimension, so there is no meaningful per-dim `k`->`z` style
    correspondence to preserve for a partial dim set.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        Input array that already carries 1D integer voxel-space coordinates on its
        native voxel dims `k`/`j`/`i`, or a Dataset whose variables share them.
    voxel_to_world : (4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray
        Homogeneous affine mapping voxel-space coordinates to world-space
        coordinates, or matrices indexed by `geometry_dims`. Unrelated dimensions
        share geometry and never expand the derived world coordinates.
    units : str, default: "mm"
        Physical unit shared by every derived world coordinate.
    transforms : mapping[str, numpy.typing.ArrayLike], optional
        Space transforms to store on the resulting index, each mapping world space
        to the space named by its key. Values are affine for now: `(4, 4)` or full
        geometry-shaped stacks.

    geometry_dims : tuple[str, ...], optional
        Ordered nonspatial affine batch dimensions, validated against `data`.
        A single affine uses `()`. Stacks always require explicit names.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        A new object of the input type with derived world coordinates attached. Axis-aligned
        affines produce ordinary 1D coordinates; oblique affines produce lazily
        generated coordinates attached via a `CoordinateTransformIndex`.

    Raises
    ------
    ValueError
        If `data` does not have all three native voxel dims `k`/`j`/`i`, if their
        coordinates are not 1D dimension coordinates, or the affine shape does
        not match the explicitly named geometry dimensions.
    TypeError
        If a voxel dimension's coordinate does not have integer dtype.
    """
    if not all(dim in data.dims for dim in VOXEL_DIMS):
        raise ValueError(
            f"data must have all native voxel dims {VOXEL_DIMS!r}, got dims "
            f"{data.dims!r}."
        )
    active_voxel_coords: dict[str, npt.NDArray[np.int64]] = {}
    for dim in VOXEL_DIMS:
        if dim not in data.coords:
            raise ValueError(
                f"Voxel dimension {dim!r} must have a matching 1D coordinate."
            )
        coord = data.coords[dim]
        if coord.dims != (dim,):
            raise ValueError(
                f"Voxel coordinate {dim!r} must be a 1D dimension coordinate; got "
                f"dims {coord.dims!r}."
            )
        if not np.issubdtype(coord.dtype, np.integer):
            raise TypeError(
                f"Voxel coordinate {dim!r} must have integer dtype (native voxel "
                f"indices), got {coord.dtype}."
            )
        active_voxel_coords[dim] = np.asarray(coord.values, dtype=np.int64)

    voxel_to_world_array = np.asarray(voxel_to_world, dtype=np.float64)

    if geometry_dims is None:
        if voxel_to_world_array.ndim != 2:
            raise ValueError(
                "A stacked voxel_to_world requires explicit geometry_dims."
            )
        geometry_dims = ()
    geometry_dims = tuple(geometry_dims)
    if len(set(geometry_dims)) != len(geometry_dims):
        raise ValueError("Geometry dimensions must not contain duplicates.")
    coords = {}
    for dim in geometry_dims:
        if dim not in data.dims or dim in (*VOXEL_DIMS, *WORLD_DIMS):
            raise ValueError(
                f"Geometry dimension {dim!r} must exist as a nonspatial data dimension."
            )
        if dim in data.coords and data.coords[dim].dims != (dim,):
            # Acquisition timestamps may themselves be multidimensional; positions
            # still select geometry independently of timestamp values.
            coords[dim] = np.arange(data.sizes[dim])
        else:
            coords[dim] = (
                data.coords[dim].values
                if dim in data.coords
                else np.arange(data.sizes[dim])
            )
    _validate_voxel_to_world_affine(
        voxel_to_world_array,
        3,
        geometry_shape=tuple(data.sizes[d] for d in geometry_dims),
    )

    base = data.drop_vars(
        [name for name in WORLD_DIMS if name in data.coords], errors="ignore"
    )
    index = VoxelToWorldIndex.from_affine(
        active_voxel_coords,
        voxel_to_world_array,
        units=units,
        geometry_coords=coords,
        transforms=transforms,
    )
    return base.assign_coords(xr.Coordinates.from_xindex(index))


def _index_geometry(
    affine: np.ndarray,
    geometry_coords: Mapping[str, np.ndarray],
    indexers: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Index an affine stack by named dimensions using Xarray's own semantics.

    Parameters
    ----------
    affine : numpy.ndarray
        Affine stack to index.
    geometry_coords : mapping[str, numpy.ndarray]
        Ordered coordinate labels for its batch axes.
    indexers : mapping[str, Any]
        Scalar, slice, outer, or vectorized dimension indexers.

    Returns
    -------
    affine : numpy.ndarray
        Selected affine stack.
    geometry_coords : dict[str, numpy.ndarray]
        Remaining batch dimensions and coordinate labels.
    """
    row, column = object(), object()
    values = xr.DataArray(
        affine, dims=(*geometry_coords, row, column), coords=geometry_coords
    )
    selected = values.isel({d: v for d, v in indexers.items() if d in geometry_coords})
    coords = {
        str(d): selected.coords[d].values
        if d in selected.coords and selected.coords[d].dims == (d,)
        else np.arange(selected.sizes[d])
        for d in selected.dims[:-2]
    }
    return selected.values, coords


def _get_voxel_extent(transform: VoxelToWorldTransform, dim: str) -> float:
    """Return the largest absolute voxel label of a dimension.

    Parameters
    ----------
    transform : VoxelToWorldTransform
        Transform holding the voxel labels.
    dim : str
        Voxel dimension name.

    Returns
    -------
    float
        Largest absolute label along `dim`, or the absolute fixed label when the
        dimension was reduced to a scalar.
    """
    if dim in transform.fixed_voxel_coords:
        return abs(float(transform.fixed_voxel_coords[dim]))
    return float(np.max(np.abs(transform.active_voxel_coords[dim])))
