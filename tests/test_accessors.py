"""Public accessor contracts and space transforms, with independent oracles."""

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


def test_properties_expose_index_geometry(sample_voxeldata_3d: xr.DataArray) -> None:
    """Units, spacing, origin, direction, and affine read back the attached geometry."""
    data = sample_voxeldata_3d
    assert data.vd.world_units == "mm"
    assert not data.vd.geometry_dims
    assert data.vd.is_axis_aligned
    assert data.vd.spacing == {"k": 1.0, "j": 2.0, "i": 3.0}
    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}
    np.testing.assert_allclose(data.vd.direction, np.eye(3))
    np.testing.assert_allclose(
        data.vd.voxel_to_world,
        [[1, 0, 0, 10], [0, 2, 0, 20], [0, 0, 3, 30], [0, 0, 0, 1]],
    )


def test_spacing_and_origin_exclude_nonspatial_dims(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Spatial summaries ignore extra dims; `dt` reports the time sampling."""
    data = sample_voxeldata_3dt.expand_dims(channel=["a", "b"], echo=2)
    assert data.vd.spacing == {"k": 1.0, "j": 2.0, "i": 3.0}
    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}
    assert data.vd.dt == 0.5


def test_set_voxel_to_world_on_plain_dataarray(plain_volume: xr.DataArray) -> None:
    """Setting an affine bootstraps a plain array without touching the input."""
    with pytest.raises(ValueError, match="voxel-to-world index"):
        _ = plain_volume.vd.origin
    result = plain_volume.vd.set_voxel_to_world(
        np.diag([2.0, 3.0, 4.0, 1.0]), units="um"
    )
    assert result.vd.world_units == "um"
    assert result.vd.spacing == {"k": 2.0, "j": 3.0, "i": 4.0}
    assert not isinstance(plain_volume.xindexes.get("z"), vd.VoxelToWorldIndex)
    np.testing.assert_array_equal(result.values, plain_volume.values)


def test_set_voxel_to_world_drops_transforms_with_warning(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Replacing the affine discards space transforms, with a warning, on the result only."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=np.eye(4))
    with pytest.warns(UserWarning, match="space transforms"):
        result = data.vd.set_voxel_to_world(np.eye(4))
    assert result.vd.transforms == {}
    assert set(data.vd.transforms) == {"lab"}


@pytest.mark.parametrize("inplace", [False, True])
def test_apply_space_transform_composition(
    sample_voxeldata_3d: xr.DataArray,
    transforms: dict[str, np.ndarray],
    inplace: bool,
) -> None:
    """Applying a transform moves world coordinates and re-expresses the other one."""
    data = sample_voxeldata_3d.vd.assign_transforms(
        lab=transforms["lab"], atlas=transforms["atlas"]
    )
    before = data.copy(deep=True)
    result = data.vd.set_world_space("lab", inplace=inplace)
    assert (result is data) is inplace
    np.testing.assert_array_equal(result.vd.transforms["lab"], np.eye(4))
    np.testing.assert_allclose(
        result.vd.transforms["atlas"],
        [[0, 2, 0, -1], [-3, 0, 0, 32], [0, 0, 4, -25], [0, 0, 0, 1]],
    )
    point = result.isel(k=1, j=2, i=3)
    np.testing.assert_allclose(
        [point.coords[d].item() for d in ("z", "y", "x")], [-19, 18, 50]
    )
    np.testing.assert_array_equal(result.values, before.values)
    assert result.attrs == before.attrs
    if not inplace:
        xr.testing.assert_identical(data, before)
        np.testing.assert_array_equal(data.vd.transforms["lab"], transforms["lab"])


def test_apply_per_view_transform_broadcasts_shared_transforms(
    sample_voxeldata_views: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """A per-view transform turns a shared one into one re-expressed copy per view."""
    lab_transforms = np.stack([transforms["lab"], transforms["lab"].copy()])
    lab_transforms[1, :3, 3] += [10, 20, 30]
    data = sample_voxeldata_views.vd.assign_transforms(
        lab=lab_transforms, atlas=transforms["atlas"]
    )
    result = data.vd.set_world_space("lab")
    np.testing.assert_array_equal(result.vd.transforms["lab"], np.eye(4))
    np.testing.assert_allclose(
        result.vd.transforms["atlas"],
        [
            [[0, 2, 0, -1], [-3, 0, 0, 32], [0, 0, 4, -25], [0, 0, 0, 1]],
            [[0, 2, 0, -41], [-3, 0, 0, 62], [0, 0, 4, -145], [0, 0, 0, 1]],
        ],
    )
    point = result.isel(view=1, k=0, j=0, i=0)
    np.testing.assert_allclose(
        [point.coords[d].item() for d in ("z", "y", "x")], [15, 137, 76]
    )
    np.testing.assert_array_equal(data.vd.transforms["lab"], lab_transforms)


def test_get_relative_transform_uses_both_nonidentity_transforms(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """The relative affine is `inv(target transform) @ source transform`."""
    source = sample_voxeldata_3d.vd.assign_transforms(common=transforms["lab"])
    target = sample_voxeldata_3d.vd.assign_transforms(common=transforms["atlas"])
    expected = [
        [0, -0.5, 0, -4],
        [1 / 3, 0, 0, -10 / 3],
        [0, 0, 0.25, -2],
        [0, 0, 0, 1],
    ]
    np.testing.assert_allclose(
        source.vd.get_relative_transform(target, "common"), expected
    )
    np.testing.assert_allclose(
        vd.get_relative_transform(source, target, "common"), expected
    )


@pytest.mark.parametrize("missing_side", ["source", "target"])
def test_get_relative_transform_requires_transform_on_both_sides(
    sample_voxeldata_3d: xr.DataArray, missing_side: str
) -> None:
    """A transform missing from either array raises a `KeyError` naming it."""
    with_transform = sample_voxeldata_3d.vd.assign_transforms(lab=np.eye(4))
    source, target = (
        (sample_voxeldata_3d, with_transform)
        if missing_side == "source"
        else (with_transform, sample_voxeldata_3d)
    )
    with pytest.raises(KeyError, match="lab"):
        source.vd.get_relative_transform(target, "lab")


@pytest.mark.parametrize(
    "indexer, positions",
    [(0, [0]), (slice(1, 2), [1]), ([1, 0], [1, 0]), (np.array([1]), [1])],
)
def test_view_selection_slices_space_transforms(
    sample_voxeldata_views: xr.DataArray,
    view_affines: np.ndarray,
    indexer: object,
    positions: list[int],
) -> None:
    """Selecting views slices stacked transforms and leaves shared ones whole."""
    data = sample_voxeldata_views.vd.assign_transforms(
        lab=view_affines, shared=np.eye(4)
    )
    selected = data.isel(view=indexer)
    expected = (
        view_affines[positions[0]]
        if isinstance(indexer, int)
        else view_affines[positions]
    )
    assert bool(selected.vd.geometry_dims) is not isinstance(indexer, int)
    np.testing.assert_array_equal(selected.vd.transforms["lab"], expected)
    np.testing.assert_array_equal(selected.vd.transforms["shared"], np.eye(4))
    np.testing.assert_array_equal(data.vd.transforms["lab"], view_affines)


def test_spatial_selection_preserves_space_transforms(
    sample_voxeldata_views: xr.DataArray, view_affines: np.ndarray
) -> None:
    """Selecting voxels does not slice transforms stacked along a geometry dim."""
    data = sample_voxeldata_views.vd.assign_transforms(lab=view_affines)
    np.testing.assert_array_equal(data.isel(j=1).vd.transforms["lab"], view_affines)


def test_concat_merges_space_transforms(
    sample_voxeldata_views: xr.DataArray, view_affines: np.ndarray
) -> None:
    """Concatenating views stacks per-view transforms in order and keeps shared ones."""
    data = sample_voxeldata_views.vd.assign_transforms(
        lab=view_affines, shared=np.eye(4)
    )
    combined = xr.concat(
        [data.isel(view=slice(1, 2)), data.isel(view=slice(0, 1))], dim="view"
    )
    np.testing.assert_array_equal(combined.coords["view"], [20, 10])
    np.testing.assert_array_equal(combined.vd.transforms["lab"], view_affines[[1, 0]])
    np.testing.assert_array_equal(combined.vd.transforms["shared"], np.eye(4))
    np.testing.assert_array_equal(combined.values[:, 0, 0, 0], [24, 0])


@pytest.mark.parametrize(
    "case, message",
    [
        ("names", "different space transforms"),
        ("shared", "differs"),
        ("mixed", "mixes shared"),
    ],
)
def test_concat_rejects_incompatible_transforms(
    sample_voxeldata_views: xr.DataArray, case: str, message: str
) -> None:
    """Concatenation needs equal transform names, equal shared ones, and one form."""
    left = sample_voxeldata_views.isel(view=slice(0, 1)).vd.assign_transforms(
        lab=np.eye(4)
    )
    right = sample_voxeldata_views.isel(view=slice(1, 2))
    if case == "shared":
        right = right.vd.assign_transforms(lab=np.diag([2.0, 2.0, 2.0, 1.0]))
    elif case == "mixed":
        right = right.vd.assign_transforms(lab=np.eye(4)[None])
    with pytest.raises(ValueError, match=message):
        xr.concat([left, right], dim="view")


@pytest.mark.parametrize(
    "affine, message",
    [
        (np.eye(3), "shape"),
        (np.full((4, 4), np.nan), "finite"),
        (np.diag([1.0, 1.0, 1.0, 2.0]), "homogeneous"),
        (np.eye(4)[None], "shape"),
    ],
)
def test_transform_validation(
    sample_voxeldata_3d: xr.DataArray, affine: np.ndarray, message: str
) -> None:
    """A transform must be a finite homogeneous `(4, 4)` matrix or a full stack."""
    with pytest.raises(ValueError, match=message):
        sample_voxeldata_3d.vd.assign_transforms(bad=affine)
    assert sample_voxeldata_3d.vd.transforms == {}


@pytest.mark.parametrize("value", [lambda p: p, "identity", object()])
def test_assign_transforms_rejects_non_affine_kinds(
    sample_voxeldata_3d: xr.DataArray, value: object
) -> None:
    """Only affine matrices are supported, so other transform kinds raise."""
    with pytest.raises(TypeError, match="only affine transforms are supported"):
        sample_voxeldata_3d.vd.assign_transforms(bad=value)
    assert sample_voxeldata_3d.vd.transforms == {}


def test_transforms_may_have_different_scales_per_grid(
    sample_voxeldata_views: xr.DataArray,
) -> None:
    """Transforms may scale each grid differently and take part in index equality."""
    lab_transforms = np.stack([np.eye(4), np.diag([2.0, 3.0, 4.0, 1.0])])
    data = sample_voxeldata_views.vd.assign_transforms(lab=lab_transforms)
    np.testing.assert_array_equal(data.vd.transforms["lab"], lab_transforms)
    assert data.vd.index.equals(data.copy(deep=True).vd.index)
    assert not data.vd.index.equals(sample_voxeldata_views.vd.index)


def test_transforms_are_assigned_and_dropped_by_name(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Several transforms are set or removed at once; the mapping itself is read-only."""
    data = sample_voxeldata_3d.vd.assign_transforms(
        {"lab": transforms["lab"]}, atlas=transforms["atlas"]
    )
    assert set(data.vd.transforms) == {"lab", "atlas"}
    replaced = data.vd.assign_transforms(lab=np.eye(4))
    np.testing.assert_array_equal(replaced.vd.transforms["lab"], np.eye(4))
    np.testing.assert_array_equal(replaced.vd.transforms["atlas"], transforms["atlas"])
    assert data.vd.drop_transforms(["lab", "atlas"]).vd.transforms == {}
    with pytest.raises(KeyError, match="scanner"):
        data.vd.drop_transforms(["lab", "scanner"])
    with pytest.raises(TypeError):
        data.vd.transforms["scanner"] = np.eye(4)  # type: ignore[index]


@pytest.mark.parametrize("inplace", [False, True])
def test_transform_mutators_and_world_units_preserve_geometry(
    sample_voxeldata_3d: xr.DataArray,
    transforms: dict[str, np.ndarray],
    inplace: bool,
) -> None:
    """Transform and unit setters return copies by default and the input in place."""
    data = sample_voxeldata_3d
    before = data.copy(deep=True)
    with_transform = data.vd.assign_transforms(lab=transforms["lab"], inplace=inplace)
    assert (with_transform is data) is inplace
    changed = with_transform.vd.set_world_units("um", inplace=inplace)
    assert (changed is with_transform) is inplace
    assert changed.vd.world_units == "um"
    assert changed.attrs["units"] == "a.u."
    np.testing.assert_array_equal(changed.vd.transforms["lab"], transforms["lab"])
    np.testing.assert_array_equal(changed.vd.voxel_to_world, before.vd.voxel_to_world)
    removed = changed.vd.drop_transforms("lab", inplace=inplace)
    assert (removed is changed) is inplace
    assert removed.vd.transforms == {}
    if not inplace:
        xr.testing.assert_identical(data, before)
        # Transforms are not part of index equality, so check them separately.
        assert data.vd.transforms == {}
        assert with_transform.vd.world_units == "mm"
        assert set(changed.vd.transforms) == {"lab"}
