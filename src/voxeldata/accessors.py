"""The `.vd` accessor, registered on every DataArray when `voxeldata` is imported."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import xarray as xr

from voxeldata._affine import is_axis_aligned_affine
from voxeldata._dims import TIME_DIM, WORLD_DIMS
from voxeldata._lookup import (
    get_array_origin,
    get_array_spacing,
    get_voxel_to_world_affine,
    get_voxel_to_world_direction_matrix,
    get_voxel_to_world_index,
    get_voxel_to_world_units,
    require_voxel_to_world_index,
    restore_scalar_voxel_dims,
)
from voxeldata.coordinates import convert_length_units
from voxeldata.geometry import (
    TransformCenter,
    apply_affine,
    apply_flip,
    apply_rotation,
    apply_translation,
    apply_zoom,
    get_bounding_box,
    get_geometry_center,
    reindex_voxels,
    reindex_voxels_like,
    set_world_space,
)
from voxeldata.index import VoxelToWorldIndex, assign_index
from voxeldata.validation import (
    canonicalize_voxeldata,
    validate_voxeldata,
)

if TYPE_CHECKING:
    import numpy.typing as npt


@xr.register_dataarray_accessor("vd")
class VoxelDataAccessor:
    """VoxelData operations exposed as ``data.vd.<name>``.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray wrapped by xarray when the accessor is resolved.
    """

    def __init__(self, data: xr.DataArray) -> None:
        self._obj = data

    def extract_with_mask(
        self, mask: xr.DataArray, *, join: Literal["exact", "inner"] = "exact"
    ) -> xr.DataArray:
        """Flatten selected mask samples into a `space` dimension.

        Parameters
        ----------
        mask : xarray.DataArray
            Boolean or binary numeric VoxelData mask on the same physical grid.
            All mask dimensions are flattened, including extra feature axes.
        join : {"exact", "inner"}, default: "exact"
            How to match labels in mask order. Use `"exact"` for equal sets or
            `"inner"` to extract only overlapping labels on each indexed axis.

        Returns
        -------
        xarray.DataArray
            Extracted samples with a `space` MultiIndex of native labels.
            Dask-backed signal data remain lazy.

        Raises
        ------
        TypeError
            If the mask is not boolean or binary numeric.
        ValueError
            If geometry, dimensions, or coordinates are incompatible.

        See Also
        --------
        voxeldata.extract.extract_with_mask : Module-level extraction function.
        """
        from voxeldata.extract import extract_with_mask

        return extract_with_mask(self._obj, mask, join=join)

    def extract_with_labels(
        self,
        labels: xr.DataArray,
        reduction: Literal[
            "mean", "sum", "median", "min", "max", "var", "std"
        ] = "mean",
    ) -> xr.DataArray:
        """Aggregate samples by integer regions or overlapping mask layers.

        Parameters
        ----------
        labels : xarray.DataArray
            Integer VoxelData label map, optionally spanning nonspatial data
            dimensions and stacked along `mask`. Background zero is excluded.
            Physical grids must agree.
        reduction : {"mean", "sum", "median", "min", "max", "var", "std"}, default: "mean"
            Reduction applied to voxel samples in each region.

        Returns
        -------
        xarray.DataArray
            Samples with voxel dimensions replaced by `region`, retaining
            nonspatial dimensions. Dask-backed signal data remain lazy.

        Raises
        ------
        TypeError
            If labels do not have integer dtype.
        ValueError
            If grids, dimensions, reduction, or labels are invalid.

        See Also
        --------
        voxeldata.extract.extract_with_labels : Module-level aggregation function.
        """
        from voxeldata.extract import extract_with_labels

        return extract_with_labels(self._obj, labels, reduction=reduction)

    def unmask(self, mask: xr.DataArray, fill_value: float = 0.0) -> xr.DataArray:
        """Reconstruct the full mask grid from positional `space` samples.

        Available on geometry-free signals arrays; the mask supplies the output
        geometry. No acquisition metadata defaults or validation are applied.

        Parameters
        ----------
        mask : xarray.DataArray
            Original boolean or binary numeric VoxelData mask. Supplies native
            labels, extra feature axes, units, geometry, and space transforms.
        fill_value : float, default: 0.0
            Value outside the mask; it must be representable in the signal dtype.

        Returns
        -------
        xarray.DataArray
            Eager reconstructed VoxelData array. The signal name, attributes, and
            coordinates independent of `space` are preserved; samples are not
            label-realigned.

        Raises
        ------
        TypeError
            If the mask is not boolean or binary numeric.
        ValueError
            If mask geometry or signal dimensions/count are invalid, or
            `fill_value` cannot be represented in the signal dtype.

        See Also
        --------
        voxeldata.extract.unmask : Module-level reconstruction function.
        """
        from voxeldata.extract import unmask

        return unmask(self._obj, mask, fill_value=fill_value)

    @property
    def index(self) -> VoxelToWorldIndex:
        """Attached voxel-to-world index.

        Returns
        -------
        VoxelToWorldIndex
            The DataArray's voxel-to-world index.

        Raises
        ------
        ValueError
            If the DataArray carries no voxel-to-world index.
        """
        return require_voxel_to_world_index(self._obj)

    @property
    def geometry_dims(self) -> tuple[str, ...]:
        """Named affine dependencies, in affine batch-axis order.

        Returns
        -------
        tuple[str, ...]
            Geometry-dependent nonspatial dimension names.
        """
        return self.index.geometry_dims

    @property
    def is_axis_aligned(self) -> bool:
        """Whether `k`, `j`, and `i` map to `z`, `y`, and `x` respectively.

        Each voxel dimension may have its own scale, negative for flips. A rotation
        that permutes the axes makes this `False`.

        Returns
        -------
        bool
            Whether the linear part of every voxel-to-world affine is diagonal.
        """
        # Test the index's full affine: a scalar selection drops a column from the
        # affine of the remaining dimensions, but not from the index's.
        return is_axis_aligned_affine(
            require_voxel_to_world_index(self._obj).voxel_to_world
        )

    @property
    def world_units(self) -> str:
        """Physical unit of the world coordinates.

        Returns
        -------
        str
            World coordinate unit.
        """
        return get_voxel_to_world_units(self._obj)

    @property
    def voxel_to_world(self) -> np.ndarray:
        """Voxel-to-world affine.

        Returns
        -------
        (4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray
            Affine mapping active voxel dimensions to world coordinates, shared or
            stacked along `geometry_dims`.
        """
        return get_voxel_to_world_affine(self._obj)

    @property
    def origin(self) -> dict[str, float]:
        """World position of the first sampled voxel.

        Returns
        -------
        dict[str, float]
            Spatial origin keyed by `z`, `y`, `x`, in `.vd.world_units`.
            Retained voxel labels account for cropping and striding.

        Raises
        ------
        ValueError
            If geometry is missing or geometry dependencies remain unselected.
        """
        require_voxel_to_world_index(self._obj)
        return get_array_origin(self._obj)

    @property
    def spacing(self) -> dict[str, float | None]:
        """Physical sample spacing along native voxel axes only.

        Returns
        -------
        dict[str, float or None]
            World-space step lengths keyed by active voxel dimensions `k`, `j`,
            `i`. Irregular voxel labels have undefined spacing (`None`).
            Time sampling is exposed separately through `.vd.dt`.

        Raises
        ------
        ValueError
            If geometry is missing or spatial scalings differ across geometries.
        """
        require_voxel_to_world_index(self._obj)
        return get_array_spacing(self._obj)

    @property
    def dt(self) -> float | None:
        """Sampling interval of a shared time coordinate.

        Returns
        -------
        float or None
            Median time interval in the time coordinate's units, normally seconds.
            Sampling is uniform when every interval differs from the median by
            at most 1%. Irregular sampling or fewer than two timestamps returns
            `None`. Signal data is not evaluated.

        Raises
        ------
        ValueError
            If geometry or the time coordinate is missing, additional timestamp
            dependencies remain unselected, or timestamps are not finite, real,
            and strictly increasing.
        """
        require_voxel_to_world_index(self._obj)
        if TIME_DIM not in self._obj.coords:
            raise ValueError("DataArray must have a 'time' coordinate.")
        time = self._obj.coords[TIME_DIM]
        if time.dims not in ((), (TIME_DIM,)):
            raise ValueError(
                "Timestamp dependencies must be selected before computing dt."
            )
        values = np.asarray(time.values)
        if (
            values.dtype.kind not in "iuf"
            or not np.all(np.isfinite(values))
            or np.any(values.reshape(-1)[1:] <= values.reshape(-1)[:-1])
        ):
            raise ValueError(
                "'time' coordinate must be finite, real, and strictly increasing."
            )
        if values.size < 2:
            return None
        intervals = np.diff(values.astype(np.float64))
        interval = float(np.median(intervals))
        return (
            interval if np.allclose(intervals, interval, rtol=1e-2, atol=0.0) else None
        )

    @property
    def direction(self) -> np.ndarray:
        """World-space direction matrix.

        Returns
        -------
        (3, 3) numpy.ndarray
            Unit world direction of each voxel axis; identity for axis-aligned
            data.
        """
        return get_voxel_to_world_direction_matrix(self._obj)

    @property
    def bounding_box(self) -> dict[str, tuple[float, float]]:
        """World-space bounding box enclosing every voxel across all grids.

        Returns
        -------
        dict[str, tuple[float, float]]
            World axis names mapped to `(min, max)` bounds in `.vd.world_units`.
            Select geometry dependencies first for grid-specific bounds.
        """
        return get_bounding_box(self._obj)

    @property
    def geometry_center(self) -> dict[str, float]:
        """Midpoint of the world-space bounding box enclosing all grids.

        Returns
        -------
        dict[str, float]
            Shared center keyed by world axis name, in `.vd.world_units`. Select
            geometry dependencies first for a grid-specific center.
        """
        return get_geometry_center(self._obj)

    @property
    def transforms(self) -> Mapping[str, np.ndarray]:
        """Space transforms stored on the index, keyed by target space name.

        Each entry maps world space to the space named by its key, such as `"lab"`
        or `"scanner"`. Transforms are affine for now.

        Returns
        -------
        collections.abc.Mapping[str, numpy.ndarray]
            Read-only copy of the transforms: shared `(4, 4)` matrices or stacks in
            `geometry_dims` order, with both sides expressed in `world_units`. Use
            [`assign_transforms`][voxeldata.accessors.VoxelDataAccessor.assign_transforms]
            and [`drop_transforms`][voxeldata.accessors.VoxelDataAccessor.drop_transforms]
            to change them.
        """
        return MappingProxyType(
            {
                name: transform.copy()
                for name, transform in require_voxel_to_world_index(
                    self._obj
                ).named_transforms.items()
            }
        )

    def assign_transforms(
        self,
        transforms: Mapping[str, Any] | None = None,
        *,
        inplace: bool = False,
        **transforms_kwargs: Any,
    ) -> xr.DataArray:
        """Store transforms from world space to the spaces they are keyed by.

        A transform to a space that already has one replaces it.

        Parameters
        ----------
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            Transforms keyed by target space name, such as `"lab"`. Each is a
            homogeneous `(4, 4)` affine, or a full stack in `geometry_dims` order,
            mapping world coordinates to that space. Both sides use `world_units`:
            a transform has no unit of its own. Only affine transforms are supported
            for now.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.
        **transforms_kwargs : numpy.typing.ArrayLike
            Keyword form of `transforms`.

        Returns
        -------
        xarray.DataArray
            DataArray with the new transforms.

        Raises
        ------
        TypeError
            If a transform is not an affine matrix or stack.
        ValueError
            If an affine has an incompatible shape, non-finite values, or an
            invalid homogeneous last row.
        """
        index = require_voxel_to_world_index(self._obj)
        updated = {**index.named_transforms, **(transforms or {}), **transforms_kwargs}
        return self._replace_index(index=index, transforms=updated, inplace=inplace)

    def drop_transforms(
        self, names: str | Iterable[str], *, inplace: bool = False
    ) -> xr.DataArray:
        """Remove the transforms to the given spaces.

        Parameters
        ----------
        names : str or iterable of str
            Target space name, or names, of the transforms to remove.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray without the transforms.

        Raises
        ------
        KeyError
            If no transform to one of `names` is stored.
        """
        index = require_voxel_to_world_index(self._obj)
        names = [names] if isinstance(names, str) else list(names)
        missing = [name for name in names if name not in index.named_transforms]
        if missing:
            raise KeyError(f"{missing!r} not found among space transforms.")
        remaining = {
            name: transform
            for name, transform in index.named_transforms.items()
            if name not in names
        }
        return self._replace_index(index=index, transforms=remaining, inplace=inplace)

    def set_voxel_to_world(
        self,
        voxel_to_world: Any,
        *,
        units: str | None = None,
        geometry_dims: tuple[str, ...] | None = None,
        transforms: dict[str, Any] | None = None,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Attach a new voxel-to-world affine.

        This bootstraps geometry on a plain DataArray (one without a
        voxel-to-world index). Reconstruction through `.vd.unmask` also
        accepts geometry-free signals, using the mask's geometry instead.
        If the DataArray already carries space transforms and `transforms` is not
        provided, they are dropped with a warning: they are expressed relative to
        the old world space and cannot be carried over automatically. Use `apply`
        to change the world space while preserving them.

        Parameters
        ----------
        voxel_to_world : numpy.typing.ArrayLike
            Homogeneous `(4, 4)` affine, or a full stack in `geometry_dims` order.
        units : str, optional
            World coordinate unit. If not provided, keeps the existing unit, or
            defaults to `"mm"` for a plain DataArray.
        geometry_dims : tuple[str, ...], optional
            Ordered nonspatial dimensions indexing the affine stack. A shared
            affine uses `()`. Stacks always require explicit names.
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            Space transforms for the new geometry, keyed by target space name.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray carrying the new voxel-to-world geometry.
        """
        existing = get_voxel_to_world_index(self._obj)
        if existing is not None and existing.named_transforms and transforms is None:
            warnings.warn(
                "Replacing voxel-to-world geometry drops existing space transforms. "
                "Use apply() to change the world space while preserving them, or "
                "pass transforms explicitly.",
                stacklevel=2,
            )
        resolved_units = (
            units
            if units is not None
            else (existing.units if existing is not None else "mm")
        )
        data = (
            self._obj
            if existing is None
            else restore_scalar_voxel_dims(self._obj, inplace=inplace)
        )
        result = assign_index(
            data,
            voxel_to_world,
            geometry_dims=geometry_dims,
            units=resolved_units,
            transforms=transforms,
        )
        return _maybe_inplace(self._obj, result, inplace)

    def assign_geometry_coords(
        self,
        coords: Mapping[str, Any] | None = None,
        *,
        inplace: bool = False,
        **coords_kwargs: Any,
    ) -> xr.DataArray:
        """Relabel geometry dimensions, keeping every grid at its position.

        Xarray's `assign_coords` cannot tell the index that labels changed, so
        relabelling a geometry dimension through it invalidates the array. This
        assigns the labels and rebuilds the index with them. Data, affines, and
        space transforms keep their order; use `.isel()`/`.sel()` to reorder.

        Parameters
        ----------
        coords : mapping[str, Any], optional
            New labels keyed by geometry dimension, as accepted by
            `DataArray.assign_coords`.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.
        **coords_kwargs : Any
            Keyword form of `coords`.

        Returns
        -------
        xarray.DataArray
            DataArray whose geometry dimensions carry the new labels.

        Raises
        ------
        ValueError
            If a key is not a geometry dimension, or the DataArray has no
            voxel-to-world index.
        """
        labels = {**(coords or {}), **coords_kwargs}
        require_voxel_to_world_index(self._obj)
        data = restore_scalar_voxel_dims(self._obj, inplace=inplace)
        index = require_voxel_to_world_index(data)
        unknown = [dim for dim in labels if dim not in index.geometry_dims]
        if unknown:
            raise ValueError(
                f"{unknown!r} are not geometry dimensions {index.geometry_dims!r}; "
                "use assign_coords for other coordinates."
            )
        relabeled = data.drop_vars(WORLD_DIMS)
        for dim, values in labels.items():
            # Plain labels keep the attributes of the coordinate they replace.
            if dim in data.coords and not isinstance(
                values, xr.DataArray | xr.Variable | tuple
            ):
                values = (dim, np.asarray(values), data.coords[dim].attrs)
            relabeled = relabeled.assign_coords({dim: values})
        result = assign_index(
            relabeled,
            index.voxel_to_world,
            geometry_dims=index.geometry_dims,
            units=index.units,
            transforms=index.named_transforms,
        )
        return _maybe_inplace(self._obj, result, inplace)

    def convert_world_units(self, units: str, *, inplace: bool = False) -> xr.DataArray:
        """Express the geometry in another length unit, keeping physical positions.

        The voxel-to-world affine and the translations of space transforms are
        rescaled, so every voxel stays at the same physical place: a grid with
        1 mm spacing becomes a grid with 1000 um spacing. Samples and native
        voxel labels are unchanged. Use `set_world_units` instead to relabel the
        unit without rescaling.

        Parameters
        ----------
        units : str
            Target length unit: `"mm"`, `"cm"`, `"m"`, `"um"`/`"µm"`, or `"nm"`.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray whose world coordinates and space transforms use `units`.

        Raises
        ------
        ValueError
            If the current or target unit is not a recognized length unit, or the
            DataArray has no voxel-to-world index.
        """
        require_voxel_to_world_index(self._obj)
        data = restore_scalar_voxel_dims(self._obj, inplace=inplace)
        index = require_voxel_to_world_index(data)
        factor = float(convert_length_units(1.0, index.units, units))
        scale = np.diag([factor, factor, factor, 1.0])
        unscale = np.diag([1 / factor, 1 / factor, 1 / factor, 1.0])
        result = assign_index(
            data,
            scale @ index.voxel_to_world,
            geometry_dims=index.geometry_dims,
            units=units,
            # Transforms share the array's unit: both of their sides are rescaled,
            # which leaves rotations alone and converts translations.
            transforms={
                name: scale @ transform @ unscale
                for name, transform in index.named_transforms.items()
            },
        )
        return _maybe_inplace(self._obj, result, inplace)

    def set_world_units(self, units: str, *, inplace: bool = False) -> xr.DataArray:
        """Relabel the world coordinate unit without rescaling the geometry.

        Use `convert_world_units` to change unit while keeping physical positions.

        Parameters
        ----------
        units : str
            New world coordinate unit.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray with the new unit.
        """
        index = require_voxel_to_world_index(self._obj)
        return self._replace_index(index=index, units=units, inplace=inplace)

    def set_world_space(self, name: str, *, inplace: bool = False) -> xr.DataArray:
        """Make a stored reference space the world space, without resampling.

        See [set_world_space][voxeldata.geometry.set_world_space].

        Parameters
        ----------
        name : str
            Name of a stored space transform, such as `"lab"`. That transform
            becomes the identity and every other one is re-expressed.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray with world coordinates in `name` space. Scalar-selected voxel
            dims are restored unless modifying in place.
        """
        return set_world_space(self._obj, name, inplace=inplace)

    def apply_affine(
        self,
        affine: npt.ArrayLike,
        *,
        geometry_dims: tuple[str, ...] | None = None,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Move the grid in world space by an affine, without resampling.

        See [apply_affine][voxeldata.geometry.apply_affine].

        Parameters
        ----------
        affine : (4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray
            Homogeneous world-space affine, or a stack of them.
        geometry_dims : tuple[str, ...], optional
            Named batch axes of a stacked affine. Defaults to the existing geometry
            dimensions for a stack, or `()` for a shared affine. New dimensions are
            broadcast by name and added to the geometry.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray with updated world coordinates and space transforms.
            Scalar-selected voxel dims are restored unless modifying in place.
        """
        return apply_affine(
            self._obj, affine, inplace=inplace, geometry_dims=geometry_dims
        )

    def translate(
        self, translation: npt.ArrayLike, *, inplace: bool = False
    ) -> xr.DataArray:
        """Translate world geometry without resampling.

        Parameters
        ----------
        translation : (3,) array-like
            World `(z, y, x)` translation in `.vd.world_units`.
        inplace : bool, default: False
            Whether to modify the original array, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            Translated array. See [apply_translation][voxeldata.geometry.apply_translation].
        """
        return apply_translation(self._obj, translation, inplace=inplace)

    def rotate(
        self,
        angle: npt.ArrayLike,
        axis: str | npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        degrees: bool = True,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Rotate world geometry without resampling.

        Parameters
        ----------
        angle : float or (N,) array-like
            Angle, or one angle per axis name.
        axis : str or (3,) array-like
            World names or vector in `(z, y, x)` order. Names rotate left to right
            about fixed world axes, following the right-hand rule in this order.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Shared enclosing-box center or explicit world point in `(z, y, x)`
            order (or a mapping with those keys). `"origin"` uses the first sampled
            voxel and requires selecting all geometry dependencies first.
        degrees : bool, default: True
            Whether to interpret angles in degrees rather than radians.
        inplace : bool, default: False
            Whether to modify the original array, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            Rotated array. See [apply_rotation][voxeldata.geometry.apply_rotation].
        """
        return apply_rotation(
            self._obj, angle, axis, center=center, degrees=degrees, inplace=inplace
        )

    def zoom(
        self,
        zoom: npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        inplace: bool = False,
    ) -> xr.DataArray:
        """Rescale world geometry without resampling.

        Parameters
        ----------
        zoom : float or (3,) array-like
            Nonzero finite world scale factors. Negative values reflect.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Shared enclosing-box center or explicit world point in `(z, y, x)`
            order (or a mapping with those keys). `"origin"` uses the first sampled
            voxel and requires selecting all geometry dependencies first.
        inplace : bool, default: False
            Whether to modify the original array, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            Rescaled array. See [apply_zoom][voxeldata.geometry.apply_zoom].
        """
        return apply_zoom(self._obj, zoom, center=center, inplace=inplace)

    def flip(
        self, axis: str, *, center: TransformCenter = "geometry", inplace: bool = False
    ) -> xr.DataArray:
        """Reflect world geometry without reversing the voxel array.

        Parameters
        ----------
        axis : str
            Distinct world axis names, such as `"x"` or `"yx"`.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Shared enclosing-box center or explicit world point in `(z, y, x)`
            order (or a mapping with those keys). `"origin"` uses the first sampled
            voxel and requires selecting all geometry dependencies first.
        inplace : bool, default: False
            Whether to modify the original array, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            Reflected array. See [apply_flip][voxeldata.geometry.apply_flip].
        """
        return apply_flip(self._obj, axis, center=center, inplace=inplace)

    def reindex_voxels(self, *, inplace: bool = False) -> xr.DataArray:
        """Rebase voxel coordinates to dense positions.

        Parameters
        ----------
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray with voxel coordinates `0, 1, ..., n - 1`.
        """
        restore_scalar_voxel_dims(self._obj, inplace=inplace)
        return _maybe_inplace(self._obj, reindex_voxels(self._obj), inplace)

    def reindex_voxels_like(
        self,
        reference: xr.DataArray,
        *,
        atol: float = 1e-6,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Rebase voxel coordinates onto `reference`'s voxel labels.

        Parameters
        ----------
        reference : xarray.DataArray
            DataArray whose voxel labels and affine should be adopted.
        atol : float, default: 1e-6
            Absolute tolerance for the world-coordinate alignment check.
        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray aligned on `reference`'s voxel grid.
        """
        restore_scalar_voxel_dims(self._obj, inplace=inplace)
        return _maybe_inplace(
            self._obj,
            reindex_voxels_like(self._obj, reference, atol=atol),
            inplace,
        )

    def get_relative_transform(self, other: xr.DataArray, via: str) -> np.ndarray:
        """Return the transform mapping this world space into `other`'s.

        Parameters
        ----------
        other : xarray.DataArray
            Target VoxelData array.
        via : str
            Target space name of a transform stored on both arrays.

        Returns
        -------
        (4, 4) numpy.ndarray
            Affine mapping this DataArray's world coordinates to `other`'s. Only
            affine transforms are supported for now; once nonlinear transforms
            exist, this will return a transform object instead.

        Raises
        ------
        ValueError
            If either array lacks voxel-to-world geometry, or their world units
            differ.
        KeyError
            If either array has no transform to `via` space.
        """
        from voxeldata.geometry import get_relative_transform

        return get_relative_transform(self._obj, other, via)

    def validate(self, **kwargs: Any) -> None:
        """Validate that this DataArray follows the VoxelData model.

        Parameters
        ----------
        **kwargs : Any
            Forwarded to [validate_voxeldata][voxeldata.validation.validate_voxeldata].

        Returns
        -------
        None
            Validation raises on failure.
        """
        validate_voxeldata(self._obj, **kwargs)

    def canonicalize(self, **kwargs: Any) -> xr.DataArray:
        """Return a canonical, validated VoxelData array.

        Parameters
        ----------
        **kwargs : Any
            Forwarded to [canonicalize_voxeldata][voxeldata.validation.canonicalize_voxeldata].

        Returns
        -------
        xarray.DataArray
            Canonical, validated VoxelData array.
        """
        return canonicalize_voxeldata(self._obj, **kwargs)

    def _replace_index(
        self,
        *,
        index: VoxelToWorldIndex,
        units: str | None = None,
        transforms: dict[str, Any] | None = None,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Reattach the index with changed metadata.

        Parameters
        ----------
        index : VoxelToWorldIndex
            Existing index supplying the affine and defaults.
        units : str, optional
            New unit; defaults to the index's current unit.
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            New space transforms; defaults to the index's current ones.

        inplace : bool, default: False
            Whether to modify the DataArray in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            DataArray with the replaced index. Scalar-selected voxel dims are
            restored unless modifying in place.

        Raises
        ------
        ValueError
            If voxel dims are missing and `inplace` is set.
        """
        data = restore_scalar_voxel_dims(self._obj, inplace=inplace)
        result = assign_index(
            data,
            index.voxel_to_world,
            geometry_dims=index.geometry_dims,
            units=index.units if units is None else units,
            transforms=(index.named_transforms if transforms is None else transforms),
        )
        return _maybe_inplace(self._obj, result, inplace)


def _maybe_inplace(
    original: xr.DataArray, result: xr.DataArray, inplace: bool
) -> xr.DataArray:
    """Return `result`, or copy its coordinates and attributes into `original`.

    Parameters
    ----------
    original : xarray.DataArray
        DataArray to mutate when `inplace` is true.
    result : xarray.DataArray
        Result carrying the new coordinates and attributes.
    inplace : bool
        Whether to mutate `original`.

    Returns
    -------
    xarray.DataArray
        `original` after mutation, or `result`.
    """
    if not inplace:
        return result
    original.coords.update(result.coords)
    original.attrs.clear()
    original.attrs.update(result.attrs)
    return original
