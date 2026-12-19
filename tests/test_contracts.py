"""Cross-cutting contracts: ownership, units, scalar-selected axes, and metadata."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


def test_version_matches_installed_distribution() -> None:
    """The package exposes the version of its installed distribution."""
    from importlib import metadata

    assert vd.__version__ == metadata.version("voxeldata")


def test_grids_with_different_units_are_not_equal(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Numerically equal affines in different units describe different grids."""
    other = sample_voxeldata_3d.vd.set_world_units("m")

    assert not sample_voxeldata_3d.vd.index.equals(other.vd.index)
    with pytest.raises(ValueError, match="units"):
        sample_voxeldata_3d + other
    with pytest.raises(ValueError, match="units"):
        xr.concat(
            [
                sample_voxeldata_3d.expand_dims(time=[0.0]),
                other.expand_dims(time=[1.0]),
            ],
            dim="time",
            join="outer",
        )


def test_index_equality_rejects_foreign_indexes(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Only another voxel-to-world index can equal one."""
    assert not sample_voxeldata_3d.vd.index.equals(sample_voxeldata_3d.xindexes["k"])


def test_created_geometry_does_not_alias_caller_matrices(
    plain_volume: xr.DataArray, voxel_affine: np.ndarray
) -> None:
    """Mutating input matrices after construction leaves the array untouched."""
    affine = voxel_affine.copy()
    transform = np.eye(4)
    data = vd.create_voxeldata(
        plain_volume.values,
        dims=("k", "j", "i"),
        voxel_to_world=affine,
        transforms={"lab": transform},
    )

    affine[:3, 3] += 100.0
    transform[0, 3] = 7.0

    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}
    np.testing.assert_array_equal(data.vd.transforms["lab"], np.eye(4))


def test_returned_transforms_do_not_alias_the_index(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Editing matrices read from an array does not change it."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    expected = transforms["lab"].copy()

    data.isel(i=slice(0, 2)).vd.transforms["lab"][0, 3] = 99.0
    data.vd.transforms["lab"][1, 3] = 99.0
    data.vd.voxel_to_world[2, 3] = 99.0

    np.testing.assert_array_equal(data.vd.transforms["lab"], expected)
    assert data.vd.origin == {"z": 10.0, "y": 20.0, "x": 30.0}


def test_metadata_setters_restore_scalar_selected_voxel_dims(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Setters restore a scalar-selected voxel dim without moving the plane."""
    plane = sample_voxeldata_3d.isel(k=1)
    expected_origin = {"z": 11.0, "y": 20.0, "x": 30.0}

    with_transform = plane.vd.assign_transforms(lab=transforms["lab"])
    with_units = plane.vd.set_world_units("um")
    without_transform = with_transform.isel(k=0).vd.drop_transforms("lab")
    replaced = plane.vd.set_voxel_to_world(np.eye(4))
    rebased = plane.vd.reindex_voxels()

    for result in (with_transform, with_units, without_transform, rebased):
        assert result.dims == ("k", "j", "i")
        assert result.vd.origin == expected_origin
        np.testing.assert_array_equal(result.values, plane.values[np.newaxis])
    np.testing.assert_array_equal(
        with_transform.vd.transforms["lab"], transforms["lab"]
    )
    assert with_units.vd.world_units == "um"
    assert without_transform.vd.transforms == {}
    assert replaced.vd.origin == {"z": 1.0, "y": 0.0, "x": 0.0}
    np.testing.assert_array_equal(with_transform.k.values, [1])
    np.testing.assert_array_equal(rebased.k.values, [0])


def test_reindex_voxels_like_restores_scalar_selected_voxel_dims(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A scalar-selected plane adopts the labels of its restored reference."""
    reference = sample_voxeldata_3d.isel(k=[1])
    plane = sample_voxeldata_3d.isel(k=1).vd.reindex_voxels()

    result = plane.isel(k=0).vd.reindex_voxels_like(reference.isel(k=0))

    np.testing.assert_array_equal(result.k.values, [1])
    assert result.vd.origin == reference.vd.origin


def test_reindex_voxels_like_takes_only_voxel_labels_from_the_reference(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Scalar coordinates of the reference, such as a selected time, stay behind."""
    reference = sample_voxeldata_3dt.isel(time=1, k=[1])
    data = sample_voxeldata_3dt.isel(k=[1]).vd.reindex_voxels()

    result = data.vd.reindex_voxels_like(reference)

    np.testing.assert_array_equal(result.time.values, sample_voxeldata_3dt.time.values)
    np.testing.assert_array_equal(result.k.values, [1])
    np.testing.assert_array_equal(result.values, data.values)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda plane: plane.vd.assign_transforms(lab=np.eye(4), inplace=True),
        lambda plane: plane.vd.set_world_units("um", inplace=True),
        lambda plane: plane.vd.set_voxel_to_world(np.eye(4), inplace=True),
        lambda plane: plane.vd.reindex_voxels(inplace=True),
    ],
)
def test_inplace_setters_reject_scalar_selected_voxel_dims(
    sample_voxeldata_3d: xr.DataArray, mutate
) -> None:
    """In-place mutation cannot restore a missing voxel dim."""
    with pytest.raises(ValueError, match="inplace=True needs all native voxel dims"):
        mutate(sample_voxeldata_3d.isel(k=1))


def test_missing_transform_raises_key_error(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Applying or removing an unknown transform names the missing key."""
    with pytest.raises(KeyError, match="lab"):
        sample_voxeldata_3d.vd.set_world_space("lab")
    with pytest.raises(KeyError, match="lab"):
        sample_voxeldata_3d.vd.drop_transforms("lab")


def test_set_voxel_to_world_keeps_existing_units(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Replacing the affine keeps non-default units unless new ones are given."""
    data = sample_voxeldata_3d.vd.set_world_units("um")

    assert data.vd.set_voxel_to_world(np.eye(4)).vd.world_units == "um"
    assert data.vd.set_voxel_to_world(np.eye(4), units="m").vd.world_units == "m"


def test_concat_requires_matching_geometry_dependencies(
    sample_voxeldata_views: xr.DataArray, sample_voxeldata_3d: xr.DataArray
) -> None:
    """Geometry concatenation rejects foreign dims, shared grids, and other units."""
    first = sample_voxeldata_views.isel(view=[0])
    second = sample_voxeldata_views.isel(view=[1])
    index = first.vd.index

    with pytest.raises(ValueError, match="already depend on that geometry dimension"):
        vd.VoxelToWorldIndex.concat([index, second.vd.index], "time")
    with pytest.raises(ValueError, match="geometry-dependent along"):
        vd.VoxelToWorldIndex.concat([index, sample_voxeldata_3d.vd.index], "view")
    for other in (second.vd.set_world_units("m"), second.isel(i=slice(1, None))):
        with pytest.raises(ValueError, match="different spatial geometry"):
            vd.VoxelToWorldIndex.concat([index, other.vd.index], "view")
        with pytest.raises(ValueError, match="Cannot automatically align"):
            xr.concat([first, other], dim="view", join="outer")


def test_unmask_preserves_signal_identity_and_coordinates(
    sample_voxeldata_3dt: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Reconstruction keeps the name, attributes, and non-space coordinates."""
    mask = make_sample_voxeldata_mask()
    mask.values[0, :, 1:3] = True
    data = sample_voxeldata_3dt.assign_coords(
        condition=("time", ["a", "b", "a", "b"]), run=3
    )
    signals = data.vd.extract_with_mask(mask)

    result = signals.vd.unmask(mask)

    assert result.name == "intensity"
    assert result.attrs == {"units": "a.u."}
    assert result.coords["run"].item() == 3
    assert result.coords["condition"].dims == ("time",)
    np.testing.assert_array_equal(result.coords["condition"], ["a", "b", "a", "b"])
    assert result.coords["time"].attrs == {"units": "s"}
    np.testing.assert_array_equal(result.values, data.where(mask, 0.0).values)
    assert vd.unmask(signals, mask, attrs={"kind": "map"}).attrs == {"kind": "map"}


def test_unmask_rejects_fill_value_outside_signal_dtype(
    sample_voxeldata_3d: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """A fill value the signal dtype cannot hold raises instead of being cast."""
    mask = make_sample_voxeldata_mask()
    mask.values[1, 0, :2] = True
    signals = sample_voxeldata_3d.astype(np.int64).vd.extract_with_mask(mask)

    with pytest.raises(ValueError, match="cannot be represented"):
        signals.vd.unmask(mask, fill_value=np.nan)
    with pytest.raises(ValueError, match="cannot be represented"):
        signals.vd.unmask(mask, fill_value=0.5)

    filled = signals.vd.unmask(mask, fill_value=-1)
    assert filled.dtype == np.int64
    np.testing.assert_array_equal(
        filled.values, sample_voxeldata_3d.astype(np.int64).where(mask, -1).values
    )
    as_float = signals.astype(float).vd.unmask(mask, fill_value=np.nan)
    assert np.isnan(as_float.values[~mask.values]).all()


@pytest.mark.parametrize(
    "name",
    [
        "voxel_to_world",
        "voxel_to_world_units",
        "voxel_to_world_named_transforms",
        "voxel_to_world_geometry_dims",
    ],
)
@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
def test_save_rejects_reserved_geometry_attributes(
    sample_voxeldata_3d: xr.DataArray, tmp_path: Path, name: str, suffix: str
) -> None:
    """User attributes must not be overwritten by persisted geometry metadata."""
    data = sample_voxeldata_3d.assign_attrs({name: "mine"})
    path = tmp_path / f"array{suffix}"

    with pytest.raises(ValueError, match="reserved for persisted geometry"):
        vd.save(data, path)
    with pytest.raises(ValueError, match="reserved for persisted geometry"):
        vd.save(xr.Dataset({"signal": data}), tmp_path / "dataset.zarr")
    assert not path.exists()


def test_equal_indexes_join_and_reindex_without_indexers(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """Equal grids align as themselves; a different grid is rejected."""
    index = sample_voxeldata_3d.vd.index
    same = sample_voxeldata_3d.copy(deep=True).vd.index
    shifted = sample_voxeldata_3d.vd.translate([1.0, 0.0, 0.0]).vd.index

    assert index.join(same) is index
    assert index.reindex_like(same) == {}
    with pytest.raises(ValueError, match="Cannot automatically align"):
        index.join(shifted)
    with pytest.raises(ValueError, match="Cannot automatically reindex"):
        index.reindex_like(shifted)


ALIGNING_OPERATIONS = {
    "arithmetic": lambda a, b: a + b,
    "dataset": lambda a, b: xr.Dataset({"a": a, "b": b}),
    "merge": lambda a, b: xr.merge([a.rename("a"), b.rename("b")], join="outer"),
    "concat": lambda a, b: xr.concat([a, b], dim="run", join="outer"),
    "where": lambda a, b: a.where(b > 5),
}
"""Operations aligning two arrays through `VoxelToWorldIndex.join`."""


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "operation", ALIGNING_OPERATIONS.values(), ids=ALIGNING_OPERATIONS
)
def test_alignment_merges_space_transforms(
    sample_voxeldata_3d: xr.DataArray,
    transforms: dict[str, np.ndarray],
    operation,
    reverse: bool,
) -> None:
    """Arrays on one grid keep every transform either side has, in any order."""
    lab = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    atlas = sample_voxeldata_3d.vd.assign_transforms(atlas=transforms["atlas"])
    result = operation(atlas, lab) if reverse else operation(lab, atlas)

    merged = result.xindexes["z"].named_transforms
    assert set(merged) == {"lab", "atlas"}
    np.testing.assert_array_equal(merged["lab"], transforms["lab"])
    np.testing.assert_array_equal(merged["atlas"], transforms["atlas"])


@pytest.mark.parametrize(
    "operation",
    [*ALIGNING_OPERATIONS.values(), lambda a, b: xr.align(a, b)[0]],
    ids=[*ALIGNING_OPERATIONS, "align"],
)
def test_alignment_rejects_conflicting_space_transforms(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray], operation
) -> None:
    """Arrays transforming to the same space differently cannot be combined."""
    shifted = transforms["lab"].copy()
    shifted[0, 3] += 1.0
    first = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    second = sample_voxeldata_3d.vd.assign_transforms(lab=shifted)

    with pytest.raises(ValueError, match=r"transforms to \['lab'\] differ"):
        operation(first, second)


def test_alignment_tolerates_floating_point_noise_in_transforms(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Transforms equal up to rounding error count as the same transform."""
    first = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    second = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"] + 1e-12)

    assert first.vd.index.equals(second.vd.index)
    np.testing.assert_array_equal(
        (first + second).vd.transforms["lab"], transforms["lab"]
    )


def test_alignment_merges_geometry_dependent_transforms(
    sample_voxeldata_views: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Stacked and shared transforms merge; a name in both forms conflicts."""
    stack = np.stack([transforms["lab"], transforms["atlas"]])
    stacked = sample_voxeldata_views.vd.assign_transforms(lab=stack)
    shared = sample_voxeldata_views.vd.assign_transforms(atlas=transforms["atlas"])

    merged = (shared + stacked).vd.transforms
    np.testing.assert_array_equal(merged["lab"], stack)
    np.testing.assert_array_equal(merged["atlas"], transforms["atlas"])
    with pytest.raises(ValueError, match="differ"):
        stacked + sample_voxeldata_views.vd.assign_transforms(lab=transforms["lab"])


def test_exact_alignment_requires_identical_transforms(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Exact joins never merge transforms; masks without an index still apply."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    mask = sample_voxeldata_3d > 5

    with pytest.raises(xr.AlignmentError):
        data.where(mask, 0)
    with pytest.raises(xr.AlignmentError):
        xr.where(mask, data, 0)
    result = data.where(mask.values, 0)
    np.testing.assert_array_equal(result.values, np.where(mask.values, data.values, 0))
    assert set(result.vd.transforms) == {"lab"}


def test_merging_transforms_does_not_copy_samples(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Installing merged transforms reindexes by identity, sharing sample memory."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])

    _, aligned = xr.align(data, sample_voxeldata_3d, copy=False)

    assert np.shares_memory(aligned.values, sample_voxeldata_3d.values)
    np.testing.assert_array_equal(aligned.vd.transforms["lab"], transforms["lab"])


def test_merging_transforms_does_not_compute_lazy_samples(
    sample_voxeldata_3d: xr.DataArray,
    transforms: dict[str, np.ndarray],
    make_uncomputable_signal,
) -> None:
    """Merging transforms leaves lazy samples unevaluated."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    lazy = sample_voxeldata_3d.copy(
        data=make_uncomputable_signal(sample_voxeldata_3d.shape)
    )

    result = xr.Dataset({"lazy": lazy, "data": data})

    np.testing.assert_array_equal(
        result["lazy"].vd.transforms["lab"], transforms["lab"]
    )


@pytest.mark.parametrize(
    ("make_pair", "hint"),
    [
        (lambda d: (d, d.vd.convert_world_units("m")), r"convert_world_units"),
        (lambda d: (d, d.isel(i=slice(1, None))), r"a\.sel\(k=b\.k"),
        (
            lambda d: (
                d.isel(i=slice(1, None)).vd.reindex_voxels(),
                d.isel(i=slice(1, None)),
            ),
            r"reindex_voxels_like",
        ),
        (lambda d: (d, d.vd.translate([1.0, 0.0, 0.0])), r"Resample one onto"),
    ],
    ids=["units", "different-voxels", "different-labels", "different-grids"],
)
def test_alignment_errors_name_the_fix(
    sample_voxeldata_3d: xr.DataArray, make_pair, hint: str
) -> None:
    """Each kind of grid mismatch suggests the operation that resolves it."""
    first, second = make_pair(sample_voxeldata_3d)

    with pytest.raises(ValueError, match=hint):
        first + second
    with pytest.raises(ValueError, match=hint):
        first.reindex_like(second)


def test_transform_compares_describes_itself_and_reverses_one_geometry(
    sample_voxeldata_3d: xr.DataArray, sample_voxeldata_views: xr.DataArray
) -> None:
    """Transforms compare by type, describe themselves, and reverse one geometry."""
    labels = {dim: sample_voxeldata_3d[dim].values for dim in ("k", "j", "i")}
    affine = sample_voxeldata_3d.vd.voxel_to_world
    transform = vd.VoxelToWorldTransform(labels, affine)
    stacked = vd.VoxelToWorldTransform(
        labels,
        sample_voxeldata_views.vd.voxel_to_world,
        geometry_coords={"view": [10, 20]},
    )

    assert transform.equals(vd.VoxelToWorldTransform(labels, affine))
    assert not transform.equals(stacked)
    assert repr(transform) == (
        "VoxelToWorldTransform(dims=('k', 'j', 'i'), coord_names=('z', 'y', 'x'))"
    )
    positions = transform.reverse({"z": 11.0, "y": 24.0, "x": 39.0})
    assert {dim: float(value) for dim, value in positions.items()} == {
        "k": 1.0,
        "j": 2.0,
        "i": 3.0,
    }
    with pytest.raises(ValueError, match="requires a single geometry"):
        stacked.reverse({"z": 11.0, "y": 24.0, "x": 39.0})


def test_multidimensional_voxel_indexer_drops_geometry(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A voxel axis indexed onto new dimensions no longer has a regular grid."""
    indexer = xr.DataArray([[0, 1], [1, 0]], dims=("row", "column"))

    result = sample_voxeldata_3d.isel(k=indexer)

    assert not isinstance(result.xindexes.get("z"), vd.VoxelToWorldIndex)


def test_nearest_lookup_honours_explicit_tolerance(
    sample_voxeldata_3d: xr.DataArray,
) -> None:
    """A tolerance bounds nearest matches; without one any in-range label matches."""
    # World x is 3 * i + 30, so 31.2 lies 1.2 from the nearest sample at 30.
    assert sample_voxeldata_3d.sel(x=31.2, method="nearest").i.item() == 0
    assert (
        sample_voxeldata_3d.sel(x=31.2, method="nearest", tolerance=1.5).i.item() == 0
    )
    with pytest.raises(KeyError, match="not found along dimension 'i'"):
        sample_voxeldata_3d.sel(x=31.2, method="nearest", tolerance=1.0)

    plane = sample_voxeldata_3d.isel(k=0)
    assert plane.sel(z=10.4, method="nearest").dims == ("j", "i")
    with pytest.raises(KeyError, match="does not match the fixed plane"):
        plane.sel(z=10.4, method="nearest", tolerance=0.1)


def test_oblique_range_selection_raises_naming_the_alternatives(
    sample_voxeldata_3d_oblique: xr.DataArray,
) -> None:
    """A world range on an oblique grid is rejected with a message about geometry."""
    with pytest.raises(ValueError, match="range of world coordinate.*oblique"):
        sample_voxeldata_3d_oblique.sel(
            z=slice(10, 11), y=slice(20, 21), x=slice(30, 31)
        )


def test_single_precision_noise_keeps_geometry_axis_aligned() -> None:
    """Off-axis terms at single-precision level do not make a grid oblique.

    An affine rebuilt from a NIfTI qform quaternion is diagonal only up to float32
    noise. Per-axis selection must still work, including with labels read from the
    array's own world coordinates, which include the noise.
    """
    affine = np.diag([0.4, 0.1, 0.2, 1.0])
    affine[0, 1] = 4e-9
    volume = vd.create_voxeldata(
        np.arange(4 * 6 * 8).reshape(4, 6, 8),
        dims=("k", "j", "i"),
        voxel_to_world=affine,
    )

    assert volume.vd.is_axis_aligned
    assert volume.sel(z=slice(0.3, 0.9)).k.values.tolist() == [1, 2]
    own_label = float(volume.z.isel(k=2, j=5, i=7))
    assert own_label != 0.8
    assert volume.sel(z=own_label).k.item() == 2


def test_small_rotation_is_not_axis_aligned() -> None:
    """A rotation well above single-precision noise still counts as oblique."""
    angle = 1e-4
    affine = np.eye(4)
    affine[:3, :3] = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    ) @ np.diag([0.4, 0.1, 0.2])
    volume = vd.create_voxeldata(
        np.zeros((4, 6, 8)), dims=("k", "j", "i"), voxel_to_world=affine
    )

    assert not volume.vd.is_axis_aligned
    with pytest.raises(ValueError, match="oblique"):
        volume.sel(z=slice(0, 1))


@pytest.mark.parametrize("dim", ["k", "j", "i"])
def test_axis_alignment_does_not_depend_on_scalar_selection(
    sample_voxeldata_3d: xr.DataArray,
    sample_voxeldata_3d_oblique: xr.DataArray,
    dim: str,
) -> None:
    """Selecting any voxel dimension with a scalar keeps a grid's alignment."""
    assert sample_voxeldata_3d.vd.is_axis_aligned
    assert sample_voxeldata_3d.isel({dim: 1}).vd.is_axis_aligned
    assert not sample_voxeldata_3d_oblique.vd.is_axis_aligned
    assert not sample_voxeldata_3d_oblique.isel({dim: 1}).vd.is_axis_aligned


def test_oblique_point_lookup_accepts_scalar_labels(
    sample_voxeldata_3d_oblique: xr.DataArray,
) -> None:
    """Scalar world labels on an oblique grid select the single nearest sample."""
    expected = sample_voxeldata_3d_oblique.isel(k=1, j=2, i=3)
    point = {name: float(expected[name]) for name in ("z", "y", "x")}

    result = sample_voxeldata_3d_oblique.sel(point)

    assert result.dims == ()
    assert result.item() == expected.item() == 23.0
    assert {dim: result[dim].item() for dim in ("k", "j", "i")} == {
        "k": 1,
        "j": 2,
        "i": 3,
    }


def test_extraction_and_restoration_keep_leading_dim_order(
    sample_voxeldata_3dt: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Nonspatial dimensions keep their input order, even with `time` first."""
    data = sample_voxeldata_3dt.expand_dims(run=[1, 2], axis=1).copy(deep=True)
    data.data = np.arange(data.size, dtype=float).reshape(data.shape)
    assert data.dims == ("time", "run", "k", "j", "i")
    mask = make_sample_voxeldata_mask()
    mask.values[0, 1, :] = True
    labels = mask.astype(int)

    signals = data.vd.extract_with_mask(mask)
    regions = data.vd.extract_with_labels(labels)
    restored = data.isel(k=0).vd.translate([1.0, 0.0, 0.0])

    assert signals.dims == ("time", "run", "space")
    np.testing.assert_array_equal(signals.values, data.values[:, :, 0, 1, :])
    assert regions.dims == ("time", "run", "region")
    np.testing.assert_allclose(
        regions.sel(region=1).values, data.values[:, :, 0, 1, :].mean(axis=-1)
    )
    assert restored.dims == ("time", "run", "k", "j", "i")
    assert signals.vd.unmask(mask).dims == ("time", "run", "k", "j", "i")


def test_oblique_point_lookup_rejects_points_outside_the_grid(
    sample_voxeldata_3d_oblique: xr.DataArray, oblique_affine: np.ndarray
) -> None:
    """Oblique lookup matches in-grid points only, never the clamped edge sample."""
    inside = dict(zip("zyx", (oblique_affine @ [0.6, 1.4, 2.6, 1])[:3], strict=True))
    outside = dict(zip("zyx", (oblique_affine @ [3, 1, 1, 1])[:3], strict=True))

    result = sample_voxeldata_3d_oblique.sel(inside, method="nearest")

    assert result.item() == sample_voxeldata_3d_oblique.isel(k=1, j=1, i=3).item()
    with pytest.raises(KeyError, match="outside the grid"):
        sample_voxeldata_3d_oblique.sel(outside, method="nearest")
    points = {
        name: xr.DataArray([inside[name], outside[name]], dims="point")
        for name in "zyx"
    }
    with pytest.raises(KeyError, match="outside the grid"):
        sample_voxeldata_3d_oblique.sel(points, method="nearest")


def test_oblique_point_lookup_honours_explicit_tolerance(
    sample_voxeldata_3d_oblique: xr.DataArray, oblique_affine: np.ndarray
) -> None:
    """A tolerance bounds the world distance to the matched oblique voxel."""
    # The matched voxel (1, 1, 3) lies at most 0.2 away along any world axis.
    point = dict(zip("zyx", (oblique_affine @ [0.6, 1.4, 2.6, 1])[:3], strict=True))
    expected = sample_voxeldata_3d_oblique.isel(k=1, j=1, i=3).item()

    result = sample_voxeldata_3d_oblique.sel(point, method="nearest", tolerance=0.21)

    assert result.item() == expected
    with pytest.raises(KeyError, match="farther than the tolerance"):
        sample_voxeldata_3d_oblique.sel(point, method="nearest", tolerance=0.19)

    # A scalar-selected plane accepts off-plane points unless a tolerance is given.
    plane = sample_voxeldata_3d_oblique.isel(k=1)
    off_plane = dict(zip("zyx", (oblique_affine @ [0, 1, 3, 1])[:3], strict=True))
    assert plane.sel(off_plane, method="nearest").item() == expected
    with pytest.raises(KeyError, match="farther than the tolerance"):
        plane.sel(off_plane, method="nearest", tolerance=0.3)


def test_assign_geometry_coords_relabels_without_moving_grids(
    sample_voxeldata_views: xr.DataArray, view_affines: np.ndarray
) -> None:
    """Relabelling keeps data, affines, and transforms at their positions."""
    lab_transforms = np.stack([np.eye(4), np.diag([2.0, 2.0, 2.0, 1.0])])
    data = sample_voxeldata_views.vd.assign_transforms(lab=lab_transforms)
    data.coords["view"].attrs["units"] = "deg"

    result = data.vd.assign_geometry_coords(view=[-5.0, 5.0])

    assert result.coords["view"].attrs == {"units": "deg"}
    np.testing.assert_array_equal(result.vd.voxel_to_world, view_affines)
    np.testing.assert_array_equal(result.vd.transforms["lab"], lab_transforms)
    second = result.sel(view=5.0)
    np.testing.assert_array_equal(second.values, data.isel(view=1).values)
    np.testing.assert_array_equal(second.vd.voxel_to_world, view_affines[1])
    np.testing.assert_array_equal(second.vd.transforms["lab"], lab_transforms[1])
    # The input keeps its labels unless modified in place.
    np.testing.assert_array_equal(data.coords["view"], [10, 20])
    assert data.vd.assign_geometry_coords({"view": [1, 2]}, inplace=True) is data
    np.testing.assert_array_equal(data.sel(view=2).vd.voxel_to_world, view_affines[1])


def test_assign_geometry_coords_rejects_other_dimensions(
    sample_voxeldata_view_time: xr.DataArray,
) -> None:
    """Only geometry dimensions are relabelled through the index."""
    with pytest.raises(ValueError, match="not geometry dimensions"):
        sample_voxeldata_view_time.vd.assign_geometry_coords(k=[5, 6])


def test_representative_step_distinguishes_uniform_and_irregular_sampling() -> None:
    """The step is exact for uniform sampling and a flagged median otherwise."""
    assert vd.get_representative_step(np.array([0.0, 0.5, 1.0])) == (0.5, False)
    assert vd.get_representative_step(np.array([0.0, 1.0, 2.0, 4.0])) == (1.0, True)
    assert vd.get_representative_step(np.array([3.0])) == (None, False)
    # Narrow unsigned labels must not wrap around when they decrease.
    assert vd.get_representative_step(np.array([4, 2, 0], dtype=np.uint8)) == (
        -2.0,
        False,
    )
    # A 1.5 % drift is uniform only under a looser tolerance.
    drifting = np.array([0.0, 1.0, 2.0, 3.015])
    assert vd.get_representative_step(drifting)[1]
    assert not vd.get_representative_step(drifting, uniformity_tolerance=0.02)[1]


def test_coordinate_spacing_info_requires_one_step_for_every_series(
    sample_voxeldata_view_time: xr.DataArray,
) -> None:
    """Dependent timestamps have a spacing only when every series shares it."""
    shared = vd.get_coordinate_spacing_info("time", sample_voxeldata_view_time)
    uneven = sample_voxeldata_view_time.assign_coords(
        time=(("time", "view"), [[0.0, 10.0], [0.5, 11.0], [1.0, 12.0]])
    )
    differing = vd.get_coordinate_spacing_info("time", uneven)
    labels = sample_voxeldata_view_time.isel(time=0).assign_coords(
        tag=("view", ["a", "b"])
    )

    assert (shared.value, shared.median, shared.warn_msg) == (0.5, 0.5, None)
    assert (differing.value, differing.median) == (None, 0.75)
    assert differing.warn_msg is not None and "differs across" in differing.warn_msg
    assert vd.get_coordinate_spacing_info("view", labels).value == 10.0
    missing = vd.get_coordinate_spacing_info(
        "time", sample_voxeldata_view_time.isel(time=[0])
    )
    assert missing.value is None and "single coordinate point" in str(missing.warn_msg)
    assert vd.get_coordinate_spacing_info("absent", labels).warn_msg is not None


def test_convert_length_units_scales_between_named_units() -> None:
    """Lengths convert to millimetres by default and reject unknown units."""
    np.testing.assert_allclose(vd.convert_length_units(1.0, "cm"), 10.0)
    np.testing.assert_allclose(vd.convert_length_units(1000.0, "um", "mm"), 1.0)
    with pytest.raises(ValueError, match="Unrecognized length unit"):
        vd.convert_length_units(1.0, "parsec")


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [("millimeter", "mm"), ("\u00b5m", "um"), ("\u03bcm", "um"), ("micron", "um")],
)
def test_world_units_are_stored_in_canonical_form(
    plain_volume: xr.DataArray, voxel_affine: np.ndarray, alias: str, canonical: str
) -> None:
    """Unit aliases are normalized on creation and on relabelling."""
    created = vd.assign_index(plain_volume, voxel_affine, units=alias)
    relabelled = created.vd.set_world_units("m").vd.set_world_units(alias)

    assert created.vd.world_units == relabelled.vd.world_units == canonical
    # Arrays labelled with different spellings of one unit share a grid.
    xr.align(created, created.vd.set_world_units(canonical), join="exact")


def test_unknown_world_units_are_rejected(sample_voxeldata_3d: xr.DataArray) -> None:
    """An unrecognized unit raises where it is set, not at a later comparison."""
    with pytest.raises(ValueError, match="Unrecognized length unit 'pixel'"):
        sample_voxeldata_3d.vd.set_world_units("pixel")


def test_convert_world_units_keeps_physical_positions(
    sample_voxeldata_3d_oblique: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Converting rescales the affine and transforms; relabelling the unit does not."""
    data = sample_voxeldata_3d_oblique.vd.assign_transforms(lab=transforms["lab"])

    result = data.vd.convert_world_units("um")

    assert result.vd.world_units == result.x.attrs["units"] == "um"
    np.testing.assert_array_equal(result.values, data.values)
    for name in ("z", "y", "x"):
        np.testing.assert_allclose(result[name], data[name] * 1000)
        # Space transforms are converted too, so applying one stays consistent.
        np.testing.assert_allclose(
            result.vd.set_world_space("lab")[name],
            data.vd.set_world_space("lab")[name] * 1000,
        )
    np.testing.assert_array_equal(data.vd.set_world_units("um").x, data.x)
    # A round trip restores a grid that combines with the original again.
    restored = result.vd.convert_world_units("mm")
    np.testing.assert_allclose(restored.vd.voxel_to_world, data.vd.voxel_to_world)
    np.testing.assert_array_equal((restored + data).values, 2 * data.values)
    with pytest.raises(ValueError, match="Unrecognized length unit"):
        data.vd.convert_world_units("px")


def test_convert_world_units_rescales_every_grid_and_restores_voxel_dims(
    sample_voxeldata_views: xr.DataArray, view_affines: np.ndarray
) -> None:
    """Stacked affines convert together, as do scalar-selected arrays."""
    expected = view_affines.copy()
    expected[:, :3, :] /= 1000

    result = sample_voxeldata_views.isel(k=1).vd.convert_world_units("m")

    assert result.dims == ("view", "k", "j", "i")
    np.testing.assert_allclose(result.vd.voxel_to_world, expected)
    np.testing.assert_array_equal(result.k, [1])


def test_relative_transform_rejects_mixed_units(
    sample_voxeldata_3d: xr.DataArray, transforms: dict[str, np.ndarray]
) -> None:
    """Transforms follow their array's unit, so they cannot be composed across units."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=transforms["lab"])
    converted = data.vd.convert_world_units("um")

    with pytest.raises(ValueError, match="convert_world_units"):
        data.vd.get_relative_transform(converted, "lab")
    np.testing.assert_allclose(
        converted.vd.convert_world_units("mm").vd.get_relative_transform(data, "lab"),
        np.eye(4),
        atol=1e-12,
    )
