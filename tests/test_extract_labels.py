"""Label-map extraction: flat maps, stacked mask layers, and lazy label maps."""

import numpy as np
import pytest
import xarray as xr

import voxeldata as vd


def test_extract_with_labels_rejects_non_dataarray_labels(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """A bare NumPy label array has no grid to check and is rejected."""
    with pytest.raises(TypeError, match="xarray.DataArray"):
        vd.extract_with_labels(
            sample_voxeldata_3dt,
            np.zeros(sample_voxeldata_3dt.shape[1:], dtype=int),  # ty: ignore[invalid-argument-type]
        )


def test_extract_with_labels_rejects_labels_without_voxel_dims(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """A label map without native voxel dims cannot be placed on the data's grid."""
    labels = xr.DataArray(np.array([1, 0, 2]), dims=["w"])
    with pytest.raises(ValueError, match="missing voxel dimension 'k'"):
        vd.extract_with_labels(sample_voxeldata_3dt, labels)


def test_extract_with_labels_rejects_unknown_reduction(
    sample_voxeldata_3d: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Only the documented reduction names are accepted."""
    labels = make_sample_voxeldata_mask(int) + 1
    with pytest.raises(ValueError, match="Invalid reduction"):
        vd.extract_with_labels(sample_voxeldata_3d, labels, reduction="invalid")  # ty: ignore[invalid-argument-type]


@pytest.mark.usefixtures("label_backend")
def test_flat_labels_replace_voxel_dims_with_region_means(
    sample_voxeldata_3dt: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Each nonzero id becomes one `region` holding the mean of its voxels."""
    labels = make_sample_voxeldata_mask(int)
    labels.data[0] = 1
    labels.data[1] = 2

    result = vd.extract_with_labels(sample_voxeldata_3dt, labels)

    assert result.dims == ("time", "region")
    np.testing.assert_array_equal(result.coords["region"].values, [1, 2])
    np.testing.assert_allclose(
        result.values, [[5.5, 17.5], [29.5, 41.5], [53.5, 65.5], [77.5, 89.5]]
    )


@pytest.mark.usefixtures("label_backend")
def test_extract_with_labels_restores_scalar_selected_voxel_dim(
    sample_voxeldata_3dt: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Data with a scalar-selected voxel dim matches labels on the restored plane."""
    labels = make_sample_voxeldata_mask(int)
    labels.data[:, :, :2] = 1
    labels.data[:, :, 2:] = 2

    result = vd.extract_with_labels(sample_voxeldata_3dt.isel(k=0), labels.isel(k=[0]))

    assert result.dims == ("time", "region")
    np.testing.assert_array_equal(result.coords["region"].values, [1, 2])
    np.testing.assert_allclose(
        result.values, [[4.5, 6.5], [28.5, 30.5], [52.5, 54.5], [76.5, 78.5]]
    )


@pytest.mark.usefixtures("label_backend")
@pytest.mark.parametrize("layer_ids", [(1, 2), (-7, -7)], ids=["distinct", "repeated"])
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint", "overlapping"])
def test_stacked_layers_are_regions_named_by_the_mask_coordinate(
    sample_voxeldata_3dt: xr.DataArray,
    make_sample_voxeldata_mask,
    layer_ids: tuple[int, int],
    overlap: bool,
) -> None:
    """A layer is identified by its `mask` label, whatever id it holds or shares.

    Layers reusing one id, as hemisphere masks of a single atlas region do, and
    layers sharing voxels must still be reduced separately.
    """
    layers = np.zeros((2, *sample_voxeldata_3dt.shape[-3:]), dtype=int)
    layers[0, 0] = layer_ids[0]
    layers[1, slice(None) if overlap else 1] = layer_ids[1]
    labels = (
        make_sample_voxeldata_mask(int)
        .expand_dims(mask=["left", "right"])
        .copy(data=layers)
    )

    result = vd.extract_with_labels(sample_voxeldata_3dt, labels)

    assert result.dims == ("time", "region")
    np.testing.assert_array_equal(result.region, ["left", "right"])
    for index, name in enumerate(("left", "right")):
        expected = sample_voxeldata_3dt.values[:, layers[index] != 0].mean(axis=-1)
        np.testing.assert_allclose(result.sel(region=name), expected)


@pytest.mark.usefixtures("label_backend")
def test_overlapping_stacked_layers_share_voxels_but_not_background() -> None:
    """The shared voxel contributes to both means and background to neither."""
    data = vd.create_voxeldata(
        np.array([2, 8, 20, 100]), dims=("i",), spacing=(1.0, 1.0, 1.0)
    )
    labels = vd.create_voxeldata(
        np.array([[1, 1, 0, 0], [0, 2, 2, 0]]), dims=("mask", "i"), spacing=(1, 1, 1)
    ).assign_coords(mask=["A", "B"])

    result = vd.extract_with_labels(data, labels)

    np.testing.assert_array_equal(result.region, ["A", "B"])
    np.testing.assert_allclose(result, [5, 14])


@pytest.mark.parametrize("second_layer_ids", [(2, 3), (0, 0)], ids=["two-ids", "empty"])
def test_stacked_layer_without_exactly_one_id_raises(
    sample_voxeldata_3dt: xr.DataArray,
    make_sample_voxeldata_mask,
    second_layer_ids: tuple[int, int],
) -> None:
    """A layer holding several distinct ids, or none at all, is not one region."""
    layers = np.zeros((2, *sample_voxeldata_3dt.shape[-3:]), dtype=int)
    layers[0, 0] = 1
    layers[1, 1, :1] = second_layer_ids[0]
    layers[1, 1, 1:] = second_layer_ids[1]
    labels = (
        make_sample_voxeldata_mask(int).expand_dims(mask=["A", "B"]).copy(data=layers)
    )

    with pytest.raises(ValueError, match="layer 1 must have exactly one unique"):
        vd.extract_with_labels(sample_voxeldata_3dt, labels)


@pytest.mark.usefixtures("label_backend")
def test_lazy_labels_group_like_eager_labels(
    sample_voxeldata_3dt: xr.DataArray, make_sample_voxeldata_mask
) -> None:
    """Dask-backed labels are evaluated to form groups, which flox cannot infer."""
    pytest.importorskip("dask.array")
    labels = make_sample_voxeldata_mask(int)
    labels.data[0] = 1
    labels.data[1, :, :2] = 2

    result = vd.extract_with_labels(
        sample_voxeldata_3dt, labels.chunk({"k": 1, "j": 2, "i": 3})
    )

    np.testing.assert_array_equal(result.region, [1, 2])
    values = sample_voxeldata_3dt.values
    np.testing.assert_allclose(result.sel(region=1), values[:, 0].mean(axis=(-2, -1)))
    np.testing.assert_allclose(
        result.sel(region=2), values[:, 1, :, :2].mean(axis=(-2, -1))
    )
