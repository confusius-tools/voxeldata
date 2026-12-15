"""Affine, bounding-box, and world-operation (translate, rotate, ...) regressions."""

from typing import Any

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


@pytest.mark.parametrize(
    "data_fixture, affine_fixture",
    [
        ("sample_voxeldata_3d", "voxel_affine"),
        ("sample_voxeldata_3d_oblique", "oblique_affine"),
    ],
)
def test_bounds_match_full_materialized_edge_grid(
    request: pytest.FixtureRequest, data_fixture: str, affine_fixture: str
) -> None:
    """The bounding box encloses every voxel edge of the grid, mapped to world."""
    data = request.getfixturevalue(data_fixture)
    affine = request.getfixturevalue(affine_fixture)
    # Independently enumerate all voxel edges, not just the implementation's corners.
    edges = np.stack(
        np.meshgrid(
            np.arange(-0.5, 2.5),
            np.arange(-0.5, 3.5),
            np.arange(-0.5, 4.5),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    world = edges @ affine[:3, :3].T + affine[:3, 3]
    expected = np.stack([world.min(axis=0), world.max(axis=0)])
    bounds = vd.get_bounding_box(data)
    assert isinstance(bounds, dict)
    assert tuple(bounds) == vd.WORLD_DIMS
    for axis, dim in enumerate(vd.WORLD_DIMS):
        assert isinstance(bounds[dim], tuple)
        assert all(isinstance(value, float) for value in bounds[dim])
        np.testing.assert_allclose(bounds[dim], expected[:, axis])
    assert data.vd.bounding_box == bounds


def test_bounds_use_stride_and_descending_coordinate_step(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A reversed, strided axis extends half its own step beyond the end samples."""
    data = sample_voxeldata_3d.isel(i=slice(None, None, -2))
    np.testing.assert_allclose(data.vd.bounding_box["x"], [30, 42])


def test_bounds_restore_singleton_axis(sample_voxeldata_3d: xr.DataArray) -> None:
    """A scalar-selected plane has the bounds of the same one-voxel-thick slab."""
    expected = [[10.5, 19, 28.5], [11.5, 25, 40.5]]
    for data in (sample_voxeldata_3d.isel(k=1), sample_voxeldata_3d.isel(k=[1])):
        bounds = vd.get_bounding_box(data)
        for axis, dim in enumerate(vd.WORLD_DIMS):
            np.testing.assert_allclose(bounds[dim], np.asarray(expected)[:, axis])


def test_irregular_bounds_are_rejected(
    sample_voxeldata_irregular: xr.DataArray,
) -> None:
    """Irregular voxel labels have no voxel extent, hence no bounding box."""
    with pytest.raises(ValueError, match="irregular"):
        vd.get_bounding_box(sample_voxeldata_irregular)


def test_view_bounds_enclose_all_grids_and_selection_recovers_individual_bounds(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """Stacked grids report enclosing bounds; one selected grid reports its own."""
    bounds = sample_voxeldata_views.vd.bounding_box
    assert bounds == {"z": (9.5, 111.5), "y": (-1.0, 25.0), "x": (28.5, 45.5)}
    assert sample_voxeldata_views.vd.geometry_center == {
        "z": 60.5,
        "y": 12.0,
        "x": 37.0,
    }
    for label, expected in [
        (10, [[9.5, 19, 28.5], [11.5, 25, 40.5]]),
        (20, [[109.5, -1, 33.5], [111.5, 5, 45.5]]),
    ]:
        selected = sample_voxeldata_views.sel(view=label)
        for axis, dim in enumerate(vd.WORLD_DIMS):
            np.testing.assert_allclose(
                selected.vd.bounding_box[dim], np.asarray(expected)[:, axis]
            )
            np.testing.assert_allclose(
                selected.vd.geometry_center[dim], np.mean(expected, axis=0)[axis]
            )


@pytest.mark.parametrize("fixture", ["sample_voxeldata_3d", "sample_voxeldata_views"])
@pytest.mark.parametrize("inplace", [False, True])
def test_reindex_preserves_samples_world_and_transforms(
    request: pytest.FixtureRequest, fixture: str, inplace: bool
) -> None:
    """Rebasing labels to zero folds crop, stride, and flips into the affine."""
    data = request.getfixturevalue(fixture).vd.assign_transforms(lab=np.eye(4))
    cropped = data.isel(k=slice(1, 2), j=slice(None, None, 2), i=slice(None, None, -2))
    before = cropped.copy(deep=True)
    result = cropped.vd.reindex_voxels(inplace=inplace)
    assert (result is cropped) is inplace
    for dim, expected in [("k", [0]), ("j", [0, 1]), ("i", [0, 1])]:
        np.testing.assert_array_equal(result.coords[dim], expected)
    expected_affine = np.array(
        [[1, 0, 0, 11], [0, 4, 0, 20], [0, 0, -6, 39], [0, 0, 0, 1]]
    )
    if fixture == "sample_voxeldata_views":
        second = expected_affine.copy()
        second[:3, 3] = [111, 0, 44]
        expected_affine = np.stack([expected_affine, second])
    np.testing.assert_allclose(result.vd.voxel_to_world, expected_affine)
    np.testing.assert_array_equal(result.values, before.values)
    np.testing.assert_array_equal(result.vd.transforms["lab"], np.eye(4))
    for name in ("z", "y", "x"):
        np.testing.assert_allclose(result.coords[name], before.coords[name])
    if not inplace:
        xr.testing.assert_identical(cropped, before)


def test_reindex_rejects_irregular_spacing(
    sample_voxeldata_irregular: xr.DataArray,
) -> None:
    """Irregular voxel labels cannot be rebased onto consecutive integers."""
    with pytest.raises(ValueError, match="spacing is undefined"):
        sample_voxeldata_irregular.vd.reindex_voxels()


@pytest.mark.parametrize("inplace", [False, True])
def test_reindex_like_matches_reference_labels_without_replacing_transforms(
    sample_voxeldata_3d: xr.DataArray, plain_volume: xr.DataArray, inplace: bool
) -> None:
    """Adopting reference labels needs the same world grid and keeps source transforms."""
    reference = sample_voxeldata_3d.isel(i=slice(None, None, 2)).vd.assign_transforms(
        reference_only=np.eye(4)
    )
    values = np.arange(12).reshape(2, 3, 2)
    source = vd.create_voxeldata(
        values,
        dims=("k", "j", "i"),
        voxel_to_world=np.array(
            [[1, 0, 0, 10], [0, 2, 0, 20], [0, 0, 6, 30], [0, 0, 0, 1]]
        ),
        transforms={"source_only": np.eye(4)},
    )
    result = source.vd.reindex_voxels_like(reference, inplace=inplace)
    assert (result is source) is inplace
    np.testing.assert_array_equal(result.coords["i"], [0, 2])
    np.testing.assert_array_equal(result.values, values)
    assert set(result.vd.transforms) == {"source_only"}
    np.testing.assert_allclose(result.coords["x"].isel(k=0, j=0), [30, 36])
    with pytest.raises(ValueError, match="same voxel grid shape"):
        vd.reindex_voxels_like(source.isel(i=[0]), reference)
    with pytest.raises(ValueError, match="not aligned in world space"):
        vd.reindex_voxels_like(
            source.vd.set_voxel_to_world(np.eye(4), transforms={}), reference
        )
    with pytest.raises(ValueError, match="data must have a voxel-to-world index"):
        vd.reindex_voxels_like(plain_volume, reference)
    with pytest.raises(ValueError, match="reference must have a voxel-to-world index"):
        vd.reindex_voxels_like(source, plain_volume)


def test_view_reindex_like_preserves_per_view_world_coordinates(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """Per-view grids adopt reference labels without moving in world space."""
    reference = sample_voxeldata_views.isel(i=slice(None, None, 2))
    source = reference.vd.reindex_voxels().vd.assign_transforms(source_only=np.eye(4))
    result = source.vd.reindex_voxels_like(reference)
    assert set(result.vd.transforms) == {"source_only"}
    np.testing.assert_array_equal(result.coords["i"], [0, 2])
    np.testing.assert_allclose(result.coords["x"].isel(k=0, j=0), [[30, 36], [35, 41]])
    np.testing.assert_array_equal(result.values, reference.values)


@pytest.mark.parametrize("mismatch", ["labels", "length", "missing"])
def test_view_reindex_like_requires_corresponding_grids(
    sample_voxeldata_views: xr.DataArray, mismatch: str
) -> None:
    """Reference and data must carry the same geometry labels in the same order."""
    reference = sample_voxeldata_views
    if mismatch == "labels":
        data = reference.isel(view=[1, 0])
    elif mismatch == "length":
        data = reference.isel(view=slice(0, 1))
    else:
        data = reference.isel(view=0)
    with pytest.raises(ValueError, match="same geometry coordinates"):
        vd.reindex_voxels_like(data, reference)


@pytest.mark.parametrize(
    "affine, kwargs, message",
    [
        (np.eye(3), {}, "shape matching"),
        (np.ones((3, 4, 4)), {}, "shape matching"),
        (np.diag([1.0, 1.0, 1.0, 2.0]), {}, "finite and homogeneous"),
        (np.full((4, 4), np.nan), {}, "finite and homogeneous"),
        (np.eye(4), {"geometry_dims": ("k",)}, "unique nonspatial"),
        (np.eye(4), {"geometry_dims": ("view", "view")}, "unique nonspatial"),
    ],
)
def test_apply_affine_rejects_invalid_actions(
    sample_voxeldata_views: xr.DataArray,
    affine: np.ndarray,
    kwargs: dict[str, Any],
    message: str,
) -> None:
    """An action is a finite homogeneous matrix stacked along unique nonspatial dims."""
    data = sample_voxeldata_views.vd.assign_transforms(lab=np.eye(4))
    with pytest.raises(ValueError, match=message):
        data.vd.apply_affine(affine, **kwargs)


def test_apply_affine_points_space_names_to_set_world_space(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """A space name is not an affine: the error names the method that takes one."""
    data = sample_voxeldata_views.vd.assign_transforms(lab=np.eye(4))
    with pytest.raises(TypeError, match=r"set_world_space\('lab'\)"):
        data.vd.apply_affine("lab")  # type: ignore[arg-type]


def test_shared_rotation_applies_to_every_grid(
    sample_voxeldata_views: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """A single world affine moves every grid of a stack and leaves samples alone."""
    result = sample_voxeldata_views.vd.apply_affine(transforms["lab"])
    origins = result.coords["z"].isel(k=0, j=0, i=0)
    np.testing.assert_allclose(origins, [-15, 5])
    np.testing.assert_allclose(result.coords["y"].isel(k=0, j=0, i=0), [17, 117])
    np.testing.assert_array_equal(result.values, sample_voxeldata_views.values)


def test_reindex_and_bounds_preserve_descending_unsigned_axis():
    """Descending unsigned labels do not wrap around in bounds or rebasing."""
    data = vd.create_voxeldata(
        [10, 20, 30],
        dims=("i",),
        i=np.array([2, 1, 0], dtype=np.uint8),
        voxel_to_world=np.eye(4),
    )
    assert data.vd.bounding_box["x"] == (-0.5, 2.5)
    reindexed = data.vd.reindex_voxels()
    np.testing.assert_array_equal(reindexed.i, [0, 1, 2])
    np.testing.assert_array_equal(reindexed.x.values.ravel(), [2, 1, 0])


@pytest.mark.parametrize(
    "fixture", ["sample_voxeldata_3d_oblique", "sample_voxeldata_views"]
)
def test_geometry_centers_match_sampled_world_extents(
    request: pytest.FixtureRequest, fixture: str
) -> None:
    """The center is the midpoint of the world extent over all grids."""
    data = request.getfixturevalue(fixture).isel(i=slice(None, None, -2))
    expected = np.stack(
        [(data.coords[d].min() + data.coords[d].max()) / 2 for d in vd.WORLD_DIMS],
        axis=-1,
    )
    center = vd.get_geometry_center(data)
    assert isinstance(center, dict)
    assert tuple(center) == vd.WORLD_DIMS
    assert all(isinstance(value, float) for value in center.values())
    np.testing.assert_allclose([center[dim] for dim in vd.WORLD_DIMS], expected)
    assert center == data.vd.geometry_center


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    ("method", "args", "linear", "offset"),
    [
        ("translate", ([2, -3, 4],), np.eye(3), [2, -3, 4]),
        ("rotate", (90, "x"), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], None),
        ("zoom", ([2, -3, 4],), np.diag([2, -3, 4]), None),
        ("flip", ("yx",), np.diag([1, -1, -1]), None),
        ("permute", ("xzy",), [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [0, 0, 0]),
    ],
)
def test_world_operations_preserve_samples_labels_and_reexpress_transforms(
    sample_voxeldata_views: xr.DataArray,
    transforms: dict[str, np.ndarray],
    inplace: bool,
    method: str,
    args: tuple[Any, ...],
    linear: Any,
    offset: Any,
) -> None:
    """Each operation composes its action on the left and re-expresses transforms."""
    data = sample_voxeldata_views.isel(i=slice(None, None, -2))
    stored = {**transforms, "stacked": np.stack(list(transforms.values()))}
    for name, transform in stored.items():
        data = data.vd.assign_transforms({name: transform})
    before = data.copy(deep=True)
    # Midpoint of the enclosing bounds, not the first grid's center.
    pivot = np.array([60.5, 12, 38.5])
    action = np.eye(4)
    action[:3, :3] = linear
    action[:3, 3] = offset if offset is not None else pivot - np.asarray(linear) @ pivot
    result = getattr(data.vd, method)(*args, inplace=inplace)
    assert (result is data) is inplace
    assert result.data is data.data
    np.testing.assert_array_equal(result.values, before.values)
    for dim in data.dims:
        np.testing.assert_array_equal(result.coords[dim], before.coords[dim])
    np.testing.assert_allclose(
        result.vd.voxel_to_world, action @ before.vd.voxel_to_world, atol=1e-13
    )
    for name, transform in stored.items():
        np.testing.assert_allclose(
            result.vd.transforms[name],
            transform @ np.linalg.inv(action),
            atol=1e-13,
        )
    vd.validate_voxeldata(result)
    if not inplace:
        xr.testing.assert_identical(data, before)


@pytest.mark.parametrize("axis", ["z", "y", "x", [1, 2, 3], [1e300, -1e300, 1e300]])
def test_rotation_matches_independent_quaternion_reference(
    sample_voxeldata_3d_oblique: xr.DataArray, axis: Any
) -> None:
    """Axis-angle rotations match the quaternion rotation formula."""
    vector = (
        np.eye(3)[vd.WORLD_DIMS.index(axis)]
        if isinstance(axis, str)
        else np.array(axis, dtype=float)
    )
    vector /= np.max(np.abs(vector))
    vector /= np.linalg.norm(vector)
    w = np.cos(0.37 / 2)
    a, b, c = np.sin(0.37 / 2) * vector
    expected = np.array(
        [
            [1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)],
            [2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)],
            [2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)],
        ]
    )
    action = np.eye(4)
    action[:3, :3] = expected
    result = vd.apply_rotation(
        sample_voxeldata_3d_oblique, 0.37, axis, center=[0, 0, 0], degrees=False
    )
    np.testing.assert_allclose(
        result.vd.voxel_to_world, action @ sample_voxeldata_3d_oblique.vd.voxel_to_world
    )


def test_rotation_sequence_is_fixed_world_axis_order(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A sequence rotates about fixed world axes, the first one applied first."""
    data = sample_voxeldata_3d
    rotation_z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_x = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    action = np.eye(4)
    action[:3, :3] = rotation_x @ rotation_z @ rotation_x
    result = data.vd.rotate([90, 90, 90], "xzx", center=[0, 0, 0])
    np.testing.assert_allclose(
        result.vd.voxel_to_world, action @ data.vd.voxel_to_world, atol=1e-13
    )


@pytest.mark.parametrize(
    "center",
    [[3, 4, 5], {"x": 5, "z": 3, "y": 4, "ignored": 9}, np.array([3, 4, 5])],
)
def test_explicit_center_is_shared(
    sample_voxeldata_views: xr.DataArray, center: Any
) -> None:
    """A center given as a point or mapping is one pivot for every grid."""
    result = sample_voxeldata_views.vd.zoom(2, center=center)
    action = np.diag([2, 2, 2, 1])
    action[:3, 3] = [-3, -4, -5]
    np.testing.assert_allclose(
        result.vd.voxel_to_world, action @ sample_voxeldata_views.vd.voxel_to_world
    )


def test_origin_pivot_uses_cropped_descending_native_labels(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """The origin pivot is the world position of the first stored sample."""
    data = sample_voxeldata_views.sel(view=20).isel(
        k=slice(1, 2), i=slice(None, None, -1)
    )
    result = data.vd.zoom(2, center="origin")
    first = {"k": 0, "j": 0, "i": 0}
    for name in vd.WORLD_DIMS:
        np.testing.assert_allclose(
            result.coords[name].isel(first), data.coords[name].isel(first)
        )
    expected = data.vd.voxel_to_world.copy()
    expected[..., :3, :3] *= 2
    expected[..., :3, 3] -= [1, 0, 9]
    np.testing.assert_allclose(result.vd.voxel_to_world, expected)


@pytest.mark.parametrize(
    "method,args",
    [("rotate", (30, "y")), ("zoom", (3,)), ("flip", ("x",))],
)
@pytest.mark.parametrize("views", [[10, 20], [20]])
def test_origin_pivot_requires_selecting_geometry_dependencies(
    sample_voxeldata_views: xr.DataArray,
    method: str,
    args: tuple[Any, ...],
    views: list[int],
) -> None:
    """Stacked grids have no single origin to pivot about."""
    with pytest.raises(ValueError, match="geometry dimensions"):
        getattr(sample_voxeldata_views.sel(view=views).vd, method)(
            *args, center="origin"
        )


@pytest.mark.parametrize(
    "method,args,expected_offset",
    [
        ("rotate", (90, "x"), [-2, 1, 3]),
        ("zoom", (3,), [3, 6, 9]),
        ("flip", ("x",), [1, 2, -3]),
    ],
)
@pytest.mark.parametrize(
    "center_kind",
    ["origin", "geometry", "point", "mapping", "origin_mapping", "geometry_mapping"],
)
def test_pivots_fix_center_and_transform_displaced_point(
    sample_voxeldata_3d_oblique: xr.DataArray,
    oblique_affine: np.ndarray,
    method: str,
    args: tuple[Any, ...],
    expected_offset: list[float],
    center_kind: str,
) -> None:
    """Every kind of center stays fixed while a displaced point is moved."""
    data = sample_voxeldata_3d_oblique.isel(k=1, i=slice(None, None, -1)).expand_dims(
        "channel"
    )
    if center_kind in ("origin", "origin_mapping"):
        pivot = (oblique_affine @ [1, 0, 3, 1])[:3]
        center = "origin" if center_kind == "origin" else data.vd.origin
    elif center_kind in ("geometry", "geometry_mapping"):
        pivot = np.array(
            [
                (data.coords[dim].min().item() + data.coords[dim].max().item()) / 2
                for dim in vd.WORLD_DIMS
            ]
        )
        center = "geometry" if center_kind == "geometry" else data.vd.geometry_center
    else:
        pivot = np.array([5.0, -7.0, 2.0])
        center = (
            pivot
            if center_kind == "point"
            else {"x": 2.0, "z": 5.0, "y": -7.0, "ignored": 12.0}
        )
    result = getattr(data.vd, method)(*args, center=center)
    action = result.vd.voxel_to_world @ np.linalg.inv(oblique_affine)
    np.testing.assert_allclose(action @ [*pivot, 1], [*pivot, 1], atol=1e-12)
    np.testing.assert_allclose(
        (action @ [*(pivot + [1, 2, 3]), 1])[:3], pivot + expected_offset, atol=1e-12
    )
    np.testing.assert_array_equal(
        result.values, data.expand_dims(k=[1], axis=-3).values
    )
    if center_kind == "geometry":
        np.testing.assert_allclose(
            getattr(data.vd, method)(*args).vd.voxel_to_world, result.vd.voxel_to_world
        )


@pytest.mark.parametrize("method", ["translate", "rotate", "zoom", "flip", "permute"])
def test_scalar_selected_voxel_dims_are_restored(
    sample_voxeldata_3d: xr.DataArray, method: str
) -> None:
    """Transforms restore a scalar-selected voxel dim, except in place."""
    args = {
        "translate": ([1, 2, 3],),
        "rotate": (90, "x"),
        "zoom": (2,),
        "flip": ("x",),
        "permute": ("xzy",),
    }[method]
    selected = sample_voxeldata_3d.isel(k=1)
    expected = getattr(sample_voxeldata_3d.isel(k=[1]).vd, method)(*args)
    result = getattr(selected.vd, method)(*args)
    xr.testing.assert_identical(result, expected)
    with pytest.raises(ValueError, match="inplace=True needs all native voxel dims"):
        getattr(selected.vd, method)(*args, inplace=True)


@pytest.mark.parametrize(
    "function,args",
    [
        (vd.apply_translation, ([1, 2, 3],)),
        (vd.apply_rotation, (30, "x")),
        (vd.apply_zoom, (2,)),
        (vd.apply_flip, ("x",)),
        (vd.apply_permutation, ("xzy",)),
    ],
)
def test_world_operations_reject_plain_arrays(
    plain_volume: xr.DataArray, function: Any, args: tuple[Any, ...]
) -> None:
    """World operations need a voxel-to-world index."""
    with pytest.raises(ValueError, match="voxel-to-world index|VoxelToWorldIndex"):
        function(plain_volume, *args)


@pytest.mark.parametrize(
    "function,args,message",
    [
        (vd.apply_translation, ([1, 2],), "translation must be finite real"),
        (vd.apply_translation, ([1, np.nan, 3],), "translation must be finite real"),
        (vd.apply_translation, (["1", "2", "3"],), "translation must be finite real"),
        (vd.apply_translation, ([True] * 3,), "translation must be finite real"),
        (vd.apply_translation, ([1j, 2, 3],), "translation must be finite real"),
        (vd.apply_translation, ([[1], [2, 3]],), "translation must be finite real"),
        (vd.apply_rotation, (np.inf, "x"), "angle must be finite real"),
        (vd.apply_rotation, (1, "xy"), "angle must be finite real"),
        (vd.apply_rotation, ([1, 2], "x"), "angle must be finite real"),
        (vd.apply_rotation, (1, ""), "axis must be one or more of"),
        (vd.apply_rotation, (1, "k"), "axis must be one or more of"),
        (vd.apply_rotation, (1, [0, 0, 0]), "axis must have a non-zero"),
        (vd.apply_rotation, (1, [1, 2]), "axis must be finite real"),
        (vd.apply_rotation, (1, [np.nan, 0, 0]), "axis must be finite real"),
        (vd.apply_zoom, (0,), "zoom factors must be non-zero"),
        (vd.apply_zoom, ([1, 0, 2],), "zoom factors must be non-zero"),
        (vd.apply_zoom, ([1, 2],), "zoom must be finite real"),
        (vd.apply_zoom, (True,), "zoom must be finite real"),
        (vd.apply_zoom, ("2",), "zoom must be finite real"),
        (vd.apply_zoom, (np.inf,), "zoom must be finite real"),
        (vd.apply_flip, ("xx",), "axis must contain distinct names"),
        (vd.apply_flip, ("",), "axis must contain distinct names"),
        (vd.apply_flip, ("k",), "axis must contain distinct names"),
        (vd.apply_permutation, ("zy",), "order must be a permutation"),
        (vd.apply_permutation, ("zzx",), "order must be a permutation"),
        (vd.apply_permutation, ("kji",), "order must be a permutation"),
    ],
)
def test_invalid_world_operation_inputs(
    sample_voxeldata_3d: xr.DataArray,
    function: Any,
    args: tuple[Any, ...],
    message: str,
) -> None:
    """Each malformed argument is rejected with an error naming that argument."""
    with pytest.raises(ValueError, match=message):
        function(sample_voxeldata_3d, *args)


@pytest.mark.parametrize(
    ("function", "args", "message"),
    [
        (vd.apply_flip, (1,), "axis must be a string"),
        (vd.apply_permutation, (["x", "z", "y"],), "order must be a string"),
    ],
)
def test_world_operations_reject_non_string_axis_names(
    sample_voxeldata_3d: xr.DataArray,
    function: Any,
    args: tuple[Any, ...],
    message: str,
) -> None:
    """Axis names must be given as a string."""
    with pytest.raises(TypeError, match=message):
        function(sample_voxeldata_3d, *args)


@pytest.mark.parametrize(
    "center", ["invalid", [1, 2], [0, np.inf, 0], {"x": 1}, ["1", "2", "3"]]
)
def test_invalid_centers(sample_voxeldata_3d: xr.DataArray, center: Any) -> None:
    """A center must be a known keyword or three finite world coordinates."""
    with pytest.raises(ValueError, match="center"):
        sample_voxeldata_3d.vd.zoom(2, center=center)


def test_irregular_geometry_needs_explicit_or_origin_pivot(
    sample_voxeldata_irregular: xr.DataArray,
) -> None:
    """Irregular labels have no geometry center, so a pivot must be given."""
    data = sample_voxeldata_irregular
    with pytest.raises(ValueError, match="irregular"):
        data.vd.zoom(2)
    result = data.vd.zoom(2, center=[0, 0, 0])
    np.testing.assert_allclose(
        result.vd.voxel_to_world[:3], 2 * data.vd.voxel_to_world[:3]
    )


def test_world_operations_keep_lazy_signal_uncomputed(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """Chained world operations share the lazy samples and schedule no task."""
    da = pytest.importorskip("dask.array")
    from dask.callbacks import Callback

    data = sample_voxeldata_views.chunk({"view": 1})
    with Callback(pretask=lambda *args: pytest.fail("Signal data computed")):
        result = (
            data.vd.translate([1, 2, 3]).vd.rotate(90, "x").vd.zoom(2).vd.flip("yx")
        )
        assert isinstance(result.data, da.Array)
        assert result.data is data.data
    np.testing.assert_array_equal(result.compute().values, data.compute().values)


@pytest.mark.parametrize(
    "function,method,args",
    [
        (vd.apply_translation, "translate", ([1, 2, 3],)),
        (vd.apply_rotation, "rotate", (45, "y")),
        (vd.apply_zoom, "zoom", (2,)),
        (vd.apply_flip, "flip", ("z",)),
        (vd.apply_permutation, "permute", ("xzy",)),
    ],
)
def test_function_and_accessor_keep_nonspatial_shared_geometry(
    sample_voxeldata_3dt: xr.DataArray,
    function: Any,
    method: str,
    args: tuple[Any, ...],
) -> None:
    """Function and accessor forms agree and add no geometry dims."""
    data = sample_voxeldata_3dt
    result = function(data, *args)
    assert result.vd.geometry_dims == ()
    assert result.vd.voxel_to_world.shape == (4, 4)
    xr.testing.assert_identical(result, getattr(data.vd, method)(*args))
    np.testing.assert_array_equal(result.values, data.values)


def test_zoom_about_geometry_center_supports_several_geometry_dims_and_scales() -> None:
    """Zooming grids of different scales keeps their common center fixed."""
    affines = np.broadcast_to(np.eye(4), (2, 3, 4, 4)).copy()
    affines[..., 0, 0] = [[1, 2, 3], [4, 5, 6]]
    affines[..., :3, 3] = np.arange(18).reshape(2, 3, 3)
    data = vd.create_voxeldata(
        np.arange(48).reshape(3, 2, 2, 2, 2),
        dims=("time", "view", "k", "j", "i"),
        extra_coords={"view": [5, 8]},
        time=[0, 1, 2],
        voxel_to_world=affines,
        geometry_dims=("view", "time"),
    )
    result = data.vd.zoom([2, 3, 4])
    assert result.vd.geometry_dims == ("view", "time")
    for dim in vd.WORLD_DIMS:
        np.testing.assert_allclose(
            result.vd.geometry_center[dim], data.vd.geometry_center[dim]
        )
    np.testing.assert_allclose(
        result.vd.voxel_to_world[..., :3, :3], np.diag([2, 3, 4]) @ affines[..., :3, :3]
    )
    np.testing.assert_array_equal(result.values, data.values)


@pytest.mark.parametrize(
    ("order", "angle", "flip"),
    [("zyx", 0, ""), ("xzy", 120, ""), ("yxz", 240, ""), ("zxy", 90, "y")],
)
def test_permutation_matches_rotation_and_flip(
    sample_voxeldata_3d_oblique: xr.DataArray, order: str, angle: float, flip: str
) -> None:
    """Permutations rename world coordinates: rotations and reflections about zero."""
    data = sample_voxeldata_3d_oblique
    result = data.vd.permute(order)
    for new, old in zip(vd.WORLD_DIMS, order, strict=True):
        np.testing.assert_allclose(result[new].values, data[old].values, atol=1e-12)
    center = (0, 0, 0)
    if flip:
        expected = data.vd.rotate(angle, "z", center=center).vd.flip(
            flip, center=center
        )
    else:
        expected = data.vd.rotate(angle, [1, 1, 1], center=center)
    np.testing.assert_allclose(
        result.vd.voxel_to_world,
        expected.vd.voxel_to_world,
        atol=1e-12,
    )
