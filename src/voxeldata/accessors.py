"""The `.vd` accessor, registered on every DataArray when `voxeldata` is imported."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import xarray as xr

from voxeldata._affine import is_axis_aligned_affine
from voxeldata._dims import VOXEL_DIMS, WORLD_DIMS
from voxeldata._lookup import (
    get_array_origin,
    get_array_spacing,
    get_sampling_interval,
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
    apply_permutation,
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


class _GeometryAccessor[T: (xr.DataArray, xr.Dataset)]:
    """Geometry properties shared by the DataArray and Dataset accessors.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        Object wrapped by xarray when the accessor is resolved.
    """

    def __init__(self, data: T) -> None:
        self._obj = data

    @property
    def _grid(self) -> xr.DataArray:
        """DataArray whose coordinates carry the wrapped object's grid.

        Returns
        -------
        xarray.DataArray
            The wrapped DataArray, or a zero-memory stand-in for a Dataset's grid.

        Raises
        ------
        NotImplementedError
            Always; accessors define it.
        """
        raise NotImplementedError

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
        return require_voxel_to_world_index(self._grid)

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
            require_voxel_to_world_index(self._grid).voxel_to_world
        )

    @property
    def world_units(self) -> str:
        """Physical unit of the world coordinates.

        Returns
        -------
        str
            World coordinate unit.
        """
        return get_voxel_to_world_units(self._grid)

    @property
    def voxel_to_world(self) -> np.ndarray:
        """Voxel-to-world affine.

        Returns
        -------
        (4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray
            Affine mapping active voxel dimensions to world coordinates, shared or
            stacked along `geometry_dims`.
        """
        return get_voxel_to_world_affine(self._grid)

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
        require_voxel_to_world_index(self._grid)
        return get_array_origin(self._grid)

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
        require_voxel_to_world_index(self._grid)
        return get_array_spacing(self._grid)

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
        return get_sampling_interval(self._obj)

    @property
    def direction(self) -> np.ndarray:
        """World-space direction matrix.

        Returns
        -------
        (3, 3) numpy.ndarray
            Unit world direction of each voxel axis; identity for axis-aligned
            data.
        """
        return get_voxel_to_world_direction_matrix(self._grid)

    @property
    def bounding_box(self) -> dict[str, tuple[float, float]]:
        """World-space bounding box enclosing every voxel across all grids.

        Returns
        -------
        dict[str, tuple[float, float]]
            World axis names mapped to `(min, max)` bounds in `.vd.world_units`.
            Select geometry dependencies first for grid-specific bounds.
        """
        return get_bounding_box(self._grid)

    @property
    def geometry_center(self) -> dict[str, float]:
        """Midpoint of the world-space bounding box enclosing all grids.

        Returns
        -------
        dict[str, float]
            Shared center keyed by world axis name, in `.vd.world_units`. Select
            geometry dependencies first for a grid-specific center.
        """
        return get_geometry_center(self._grid)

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
                    self._grid
                ).named_transforms.items()
            }
        )

    def get_relative_transform(
        self, other: xr.DataArray | xr.Dataset, via: str
    ) -> np.ndarray:
        """Return the transform mapping this world space into `other`'s.

        Parameters
        ----------
        other : xarray.DataArray or xarray.Dataset
            Target VoxelData array, or Dataset of them.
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

        if isinstance(other, xr.Dataset):
            other = _make_grid_array(other)
        return get_relative_transform(self._grid, other, via)


@xr.register_dataarray_accessor("vd")
class VoxelDataAccessor(_GeometryAccessor[xr.DataArray]):
    """VoxelData operations exposed as ``data.vd.<name>``.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray wrapped by xarray when the accessor is resolved.
    """

    def __init__(self, data: xr.DataArray) -> None:
        super().__init__(data)

    @property
    def _grid(self) -> xr.DataArray:
        """The wrapped DataArray, which carries its own grid.

        Returns
        -------
        xarray.DataArray
            The wrapped DataArray.
        """
        return self._obj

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
                "Use apply_affine() or set_world_space() to keep them, or "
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

    def permute(
        self, order: str, *, center: TransformCenter = "geometry", inplace: bool = False
    ) -> xr.DataArray:
        """Permute world axes without transposing the voxel array.

        Parameters
        ----------
        order : str
            Current world axis that becomes each new `z`, `y`, and `x`, as in
            [`numpy.transpose`][numpy.transpose]. For example, `"xzy"` moves `x`
            onto `z`.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Shared enclosing-box center or explicit world point in `(z, y, x)`
            order (or a mapping with those keys). `"origin"` uses the first sampled
            voxel and requires selecting all geometry dependencies first. Pass
            `(0, 0, 0)` to relabel world coordinates.
        inplace : bool, default: False
            Whether to modify the original array, requiring all native voxel dims.

        Returns
        -------
        xarray.DataArray
            Permuted array. See
            [apply_permutation][voxeldata.geometry.apply_permutation].
        """
        return apply_permutation(self._obj, order, center=center, inplace=inplace)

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


@xr.register_dataset_accessor("vd")
class VoxelDataDatasetAccessor(_GeometryAccessor[xr.Dataset]):
    """VoxelData operations on a Dataset's shared grid, exposed as ``ds.vd.<name>``.

    The spatial variables of a Dataset share one voxel-to-world index, so geometry is
    read once and moved once for all of them, such as the template and annotation of
    an atlas. Properties are those of
    [VoxelDataAccessor][voxeldata.accessors.VoxelDataAccessor]. Methods return a
    Dataset and never touch samples; variables without every voxel dimension pass
    through unchanged. Extraction works on variables instead, as in
    `ds["template"].vd.extract_with_mask(mask)`.

    Parameters
    ----------
    data : xarray.Dataset
        Dataset wrapped by xarray when the accessor is resolved.
    """

    def __init__(self, data: xr.Dataset) -> None:
        super().__init__(data)

    @property
    def _grid(self) -> xr.DataArray:
        """Zero-memory DataArray carrying the Dataset's grid.

        Returns
        -------
        xarray.DataArray
            See `_make_grid_array`.
        """
        return _make_grid_array(self._obj)

    def assign_transforms(
        self,
        transforms: Mapping[str, Any] | None = None,
        *,
        inplace: bool = False,
        **transforms_kwargs: Any,
    ) -> xr.Dataset:
        """Store transforms from world space to the spaces they are keyed by.

        See [VoxelDataAccessor.assign_transforms][voxeldata.accessors.VoxelDataAccessor.assign_transforms].

        Parameters
        ----------
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            Transforms keyed by target space name.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.
        **transforms_kwargs : numpy.typing.ArrayLike
            Keyword form of `transforms`.

        Returns
        -------
        xarray.Dataset
            Dataset with the new transforms.
        """
        return self._move(
            "assign_transforms", transforms, inplace=inplace, **transforms_kwargs
        )

    def drop_transforms(
        self, names: str | Iterable[str], *, inplace: bool = False
    ) -> xr.Dataset:
        """Remove the transforms to the given spaces.

        See [VoxelDataAccessor.drop_transforms][voxeldata.accessors.VoxelDataAccessor.drop_transforms].

        Parameters
        ----------
        names : str or iterable of str
            Target space name, or names, of the transforms to remove.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset without the transforms.
        """
        return self._move("drop_transforms", names, inplace=inplace)

    def set_voxel_to_world(
        self,
        voxel_to_world: Any,
        *,
        units: str | None = None,
        geometry_dims: tuple[str, ...] | None = None,
        transforms: dict[str, Any] | None = None,
        inplace: bool = False,
    ) -> xr.Dataset:
        """Attach a new voxel-to-world affine to a Dataset that already has geometry.

        See [VoxelDataAccessor.set_voxel_to_world][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world].

        Parameters
        ----------
        voxel_to_world : numpy.typing.ArrayLike
            Homogeneous `(4, 4)` affine, or a full stack in `geometry_dims` order.
        units : str, optional
            World coordinate unit. If not provided, keeps the existing unit.
        geometry_dims : tuple[str, ...], optional
            Ordered nonspatial dimensions indexing the affine stack.
        transforms : mapping[str, numpy.typing.ArrayLike], optional
            Space transforms for the new geometry, keyed by target space name.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset carrying the new voxel-to-world geometry.
        """
        return self._move(
            "set_voxel_to_world",
            voxel_to_world,
            inplace=inplace,
            units=units,
            geometry_dims=geometry_dims,
            transforms=transforms,
        )

    def assign_geometry_coords(
        self,
        coords: Mapping[str, Any] | None = None,
        *,
        inplace: bool = False,
        **coords_kwargs: Any,
    ) -> xr.Dataset:
        """Relabel geometry dimensions, keeping every grid at its position.

        See [VoxelDataAccessor.assign_geometry_coords][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords].

        Parameters
        ----------
        coords : mapping[str, Any], optional
            New labels keyed by geometry dimension.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.
        **coords_kwargs : Any
            Keyword form of `coords`.

        Returns
        -------
        xarray.Dataset
            Dataset whose geometry dimensions carry the new labels.
        """
        return self._move(
            "assign_geometry_coords", coords, inplace=inplace, **coords_kwargs
        )

    def convert_world_units(self, units: str, *, inplace: bool = False) -> xr.Dataset:
        """Express the geometry in another length unit, keeping physical positions.

        See [VoxelDataAccessor.convert_world_units][voxeldata.accessors.VoxelDataAccessor.convert_world_units].

        Parameters
        ----------
        units : str
            Target length unit.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset whose world coordinates and space transforms use `units`.
        """
        return self._move("convert_world_units", units, inplace=inplace)

    def set_world_units(self, units: str, *, inplace: bool = False) -> xr.Dataset:
        """Relabel the world coordinate unit without rescaling the geometry.

        See [VoxelDataAccessor.set_world_units][voxeldata.accessors.VoxelDataAccessor.set_world_units].

        Parameters
        ----------
        units : str
            New world coordinate unit.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset with the new unit.
        """
        return self._move("set_world_units", units, inplace=inplace)

    def set_world_space(self, name: str, *, inplace: bool = False) -> xr.Dataset:
        """Make a stored reference space the world space, without resampling.

        See [VoxelDataAccessor.set_world_space][voxeldata.accessors.VoxelDataAccessor.set_world_space].

        Parameters
        ----------
        name : str
            Name of a stored space transform.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset with world coordinates in `name` space.
        """
        return self._move("set_world_space", name, inplace=inplace)

    def apply_affine(
        self,
        affine: npt.ArrayLike,
        *,
        geometry_dims: tuple[str, ...] | None = None,
        inplace: bool = False,
    ) -> xr.Dataset:
        """Move the grid in world space by an affine, without resampling.

        See [VoxelDataAccessor.apply_affine][voxeldata.accessors.VoxelDataAccessor.apply_affine].

        Parameters
        ----------
        affine : (4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray
            Homogeneous world-space affine, or a stack of them.
        geometry_dims : tuple[str, ...], optional
            Named batch axes of a stacked affine.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset with updated world coordinates and space transforms.
        """
        return self._move(
            "apply_affine", affine, inplace=inplace, geometry_dims=geometry_dims
        )

    def translate(
        self, translation: npt.ArrayLike, *, inplace: bool = False
    ) -> xr.Dataset:
        """Translate world geometry without resampling.

        See [VoxelDataAccessor.translate][voxeldata.accessors.VoxelDataAccessor.translate].

        Parameters
        ----------
        translation : (3,) array-like
            World `(z, y, x)` translation in `.vd.world_units`.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Translated Dataset.
        """
        return self._move("translate", translation, inplace=inplace)

    def rotate(
        self,
        angle: npt.ArrayLike,
        axis: str | npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        degrees: bool = True,
        inplace: bool = False,
    ) -> xr.Dataset:
        """Rotate world geometry without resampling.

        See [VoxelDataAccessor.rotate][voxeldata.accessors.VoxelDataAccessor.rotate].

        Parameters
        ----------
        angle : float or (N,) array-like
            Angle, or one angle per axis name.
        axis : str or (3,) array-like
            World axis names or vector in `(z, y, x)` order.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Rotation center.
        degrees : bool, default: True
            Whether to interpret angles in degrees rather than radians.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Rotated Dataset.
        """
        return self._move(
            "rotate", angle, axis, inplace=inplace, center=center, degrees=degrees
        )

    def zoom(
        self,
        zoom: npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        inplace: bool = False,
    ) -> xr.Dataset:
        """Rescale world geometry without resampling.

        See [VoxelDataAccessor.zoom][voxeldata.accessors.VoxelDataAccessor.zoom].

        Parameters
        ----------
        zoom : float or (3,) array-like
            Nonzero finite world scale factors.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Scaling center.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Rescaled Dataset.
        """
        return self._move("zoom", zoom, inplace=inplace, center=center)

    def flip(
        self, axis: str, *, center: TransformCenter = "geometry", inplace: bool = False
    ) -> xr.Dataset:
        """Reflect world geometry without reversing the voxel arrays.

        See [VoxelDataAccessor.flip][voxeldata.accessors.VoxelDataAccessor.flip].

        Parameters
        ----------
        axis : str
            Distinct world axis names, such as `"x"` or `"yx"`.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Reflection center.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Reflected Dataset.
        """
        return self._move("flip", axis, inplace=inplace, center=center)

    def permute(
        self, order: str, *, center: TransformCenter = "geometry", inplace: bool = False
    ) -> xr.Dataset:
        """Permute world axes without transposing the voxel arrays.

        See [VoxelDataAccessor.permute][voxeldata.accessors.VoxelDataAccessor.permute].

        Parameters
        ----------
        order : str
            Permutation of `"zyx"`, such as `"xzy"`.
        center : {"origin", "geometry"} or (3,) array-like or mapping, default: "geometry"
            Permutation center.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Permuted Dataset.
        """
        return self._move("permute", order, inplace=inplace, center=center)

    def reindex_voxels(self, *, inplace: bool = False) -> xr.Dataset:
        """Rebase voxel coordinates to dense positions.

        See [VoxelDataAccessor.reindex_voxels][voxeldata.accessors.VoxelDataAccessor.reindex_voxels].

        Parameters
        ----------
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset with voxel coordinates `0, 1, ..., n - 1`.
        """
        return self._move("reindex_voxels", inplace=inplace)

    def reindex_voxels_like(
        self,
        reference: xr.DataArray | xr.Dataset,
        *,
        atol: float = 1e-6,
        inplace: bool = False,
    ) -> xr.Dataset:
        """Rebase voxel coordinates onto `reference`'s voxel labels.

        See [VoxelDataAccessor.reindex_voxels_like][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like].

        Parameters
        ----------
        reference : xarray.DataArray or xarray.Dataset
            VoxelData whose voxel labels and affine should be adopted.
        atol : float, default: 1e-6
            Absolute tolerance for the world-coordinate alignment check.
        inplace : bool, default: False
            Whether to modify the Dataset in-place, requiring all native voxel dims.

        Returns
        -------
        xarray.Dataset
            Dataset aligned on `reference`'s voxel grid.
        """
        if isinstance(reference, xr.Dataset):
            reference = _make_grid_array(reference)
        return self._move("reindex_voxels_like", reference, inplace=inplace, atol=atol)

    def validate(self, **kwargs: Any) -> None:
        """Validate every spatial variable against the VoxelData model.

        Parameters
        ----------
        **kwargs : Any
            Forwarded to [validate_voxeldata][voxeldata.validation.validate_voxeldata]
            for each variable carrying every voxel dimension.

        Raises
        ------
        ValueError
            If the Dataset has no spatial variable, a spatial variable lacks a
            geometry dimension (on its own, it would have no geometry), or a
            variable fails validation.
        """
        index = require_voxel_to_world_index(self._obj)
        spatial = _get_spatial_variables(self._obj, index)
        if not spatial:
            raise ValueError("Dataset has no variable with every voxel dimension.")
        for name in spatial:
            variable = self._obj[name]
            missing = [d for d in index.geometry_dims if d not in variable.dims]
            if missing:
                raise ValueError(
                    f"Variable {name!r} lacks geometry dimensions {missing!r}, so "
                    "selected on its own it has no voxel-to-world geometry."
                )
            validate_voxeldata(variable, **kwargs)

    def canonicalize(self, **kwargs: Any) -> xr.Dataset:
        """Return a canonical, validated VoxelData Dataset.

        Scalar-selected voxel dimensions are restored on spatial variables, whose
        voxel dimensions are placed last.

        Parameters
        ----------
        **kwargs : Any
            Forwarded to [validate_voxeldata][voxeldata.validation.validate_voxeldata].

        Returns
        -------
        xarray.Dataset
            Canonical, validated Dataset.
        """
        result = _restore_dataset_voxel_dims(self._obj, inplace=False)
        result = result.transpose(..., *VOXEL_DIMS)
        result.vd.validate(**kwargs)
        return result

    def _move(
        self, method: str, *args: Any, inplace: bool, **kwargs: Any
    ) -> xr.Dataset:
        """Apply a geometry method to the shared grid and reattach it to the Dataset.

        Parameters
        ----------
        method : str
            Name of the [VoxelDataAccessor][voxeldata.accessors.VoxelDataAccessor]
            method to apply.
        *args : Any
            Positional arguments of `method`.
        inplace : bool
            Whether to modify the Dataset in-place, requiring all native voxel dims.
        **kwargs : Any
            Keyword arguments of `method`.

        Returns
        -------
        xarray.Dataset
            Dataset whose coordinates come from the moved grid. Scalar-selected
            voxel dims are restored on spatial variables unless modifying in place.
        """
        dataset = _restore_dataset_voxel_dims(self._obj, inplace=inplace)
        grid = getattr(VoxelDataAccessor(_make_grid_array(dataset)), method)(
            *args, **kwargs
        )
        result = dataset.drop_vars(list(WORLD_DIMS)).assign_coords(grid.coords)
        if not inplace:
            return result
        self._obj.coords.update(result.coords)
        return self._obj


def _get_spatial_variables(
    dataset: xr.Dataset, index: VoxelToWorldIndex
) -> list[Hashable]:
    """Return the names of variables carrying every active voxel dimension.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with a voxel-to-world index.
    index : VoxelToWorldIndex
        The Dataset's index.

    Returns
    -------
    list[Hashable]
        Names of the Dataset's spatial variables.
    """
    return [
        name
        for name, variable in dataset.data_vars.items()
        if set(index.voxel_dims) <= set(variable.dims)
    ]


def _make_grid_array(dataset: xr.Dataset) -> xr.DataArray:
    """Return a zero-memory DataArray carrying a Dataset's grid.

    DataArray geometry operations only read and rewrite coordinates, so running
    them on this array and copying its coordinates back moves every variable.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with a voxel-to-world index.

    Returns
    -------
    xarray.DataArray
        Read-only broadcast array over the geometry and active voxel dimensions,
        with every coordinate on them, including the voxel-to-world index.

    Raises
    ------
    ValueError
        If the Dataset has no voxel-to-world index.
    """
    index = require_voxel_to_world_index(dataset)
    dims = (*index.geometry_dims, *index.voxel_dims)
    coords = {
        name: coord
        for name, coord in dataset.coords.items()
        if set(coord.dims) <= set(dims)
    }
    return xr.DataArray(
        np.broadcast_to(np.False_, tuple(dataset.sizes[d] for d in dims)),
        dims=dims,
        coords=xr.Coordinates(
            coords,
            indexes={
                name: idx for name, idx in dataset.xindexes.items() if name in coords
            },
        ),
    )


def _restore_dataset_voxel_dims(dataset: xr.Dataset, *, inplace: bool) -> xr.Dataset:
    """Restore scalar-selected voxel dimensions on a Dataset's spatial variables.

    Parameters
    ----------
    dataset : xarray.Dataset
        Dataset with a voxel-to-world index.
    inplace : bool
        Whether the caller modifies `dataset` in place, which cannot add dimensions.

    Returns
    -------
    xarray.Dataset
        `dataset` unchanged when it has all native voxel dims. Otherwise a Dataset
        whose spatial variables regain them as singletons, placed last; other
        variables are unchanged.

    Raises
    ------
    ValueError
        If voxel dims are missing and `inplace` is set, or a missing voxel dim has
        no scalar coordinate to restore it from.
    """
    index = require_voxel_to_world_index(dataset)
    missing = [d for d in VOXEL_DIMS if d not in dataset.dims]
    if not missing:
        return dataset
    if inplace:
        raise ValueError("inplace=True needs all native voxel dims; use inplace=False.")
    for dim in missing:
        if dim not in dataset.coords or dataset.coords[dim].shape != ():
            raise ValueError(
                f"Dataset is missing voxel dimension {dim!r}, and has no scalar "
                f"coordinate {dim!r} to restore it from."
            )
    restored = dataset.drop_vars([*missing, *WORLD_DIMS])
    for name in _get_spatial_variables(dataset, index):
        variable = dataset[name].variable
        restored[name] = variable.set_dims(
            {**dict.fromkeys(missing, 1), **variable.sizes}
        ).transpose(..., *VOXEL_DIMS)
    restored = restored.assign_coords(
        {
            dim: (dim, [dataset.coords[dim].item()], dataset.coords[dim].attrs)
            for dim in missing
        }
    )
    return assign_index(
        restored,
        index.voxel_to_world,
        geometry_dims=index.geometry_dims,
        units=index.units,
        transforms=index.named_transforms,
    )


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
