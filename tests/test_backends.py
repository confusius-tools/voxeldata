"""Backend preservation, laziness, and numerics on NumPy, CuPy, and Dask arrays."""

from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

import voxeldata as vd


@contextmanager
def forbid_computing(data: xr.DataArray) -> Generator[None]:
    """Fail if any computation evaluates a Dask-backed array's samples.

    Computations that do not depend on the array, such as evaluating a lazy mask,
    are allowed.

    Parameters
    ----------
    data : xarray.DataArray
        Array whose samples must not be computed. Eager arrays are not checked.

    Yields
    ------
    None
        Control while computations are watched.
    """
    if data.chunks is None:
        yield
        return
    from dask.callbacks import Callback

    name = data.data.name

    class ForbidComputing(Callback):
        """Dask callback raising when a computed graph contains the array."""

        def _start(self, dsk: dict) -> None:
            """Check a graph before it runs.

            Parameters
            ----------
            dsk : dict
                Low-level task graph about to be computed.

            Raises
            ------
            AssertionError
                If the graph contains one of the array's chunks.
            """
            if any(isinstance(key, tuple) and key[0] == name for key in dsk):
                raise AssertionError("signal samples computed")

    with ForbidComputing():
        yield


def assert_backend(result: xr.DataArray, backend) -> None:
    """Check that a result is lazy when expected and holds the backend's arrays.

    Parameters
    ----------
    result : xarray.DataArray
        Operation result.
    backend : ArrayBackend
        Expected backend.
    """
    data = result.data
    assert (result.chunks is not None) == backend.lazy
    if backend.lazy:
        # Check computed chunks: Xarray's Dask median declares NumPy chunks for CuPy.
        data = data.compute()
    assert isinstance(data, backend.array_type)


def to_backend(data: xr.DataArray, backend) -> xr.DataArray:
    """Move an array's samples to a backend, keeping its coordinates and index.

    Parameters
    ----------
    data : xarray.DataArray
        NumPy-backed array.
    backend : ArrayBackend
        Target backend.

    Returns
    -------
    xarray.DataArray
        Shallow copy holding the converted samples.
    """
    return data.copy(deep=False, data=backend.convert(data.values))


@pytest.mark.parametrize("mask_on_backend", [False, True], ids=["numpy-mask", "mask"])
def test_extract_with_mask_keeps_signal_backend(
    array_backend, mask_on_backend, sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """Extraction selects the oracle's samples without moving or computing them."""
    mask = make_sample_voxeldata_mask()
    mask.data[0, 1:, ::2] = True
    mask.data[1, 0, 3] = True
    expected = sample_voxeldata_3dt.values[:, mask.values]
    if mask_on_backend:
        mask = to_backend(mask, array_backend)
    data = to_backend(sample_voxeldata_3dt, array_backend)

    with forbid_computing(data):
        result = vd.extract_with_mask(data, mask)

    assert_backend(result, array_backend)
    assert_array_equal(result.to_numpy(), expected)


@pytest.mark.usefixtures("label_backend")
@pytest.mark.parametrize("reduction", ["mean", "median"])
@pytest.mark.parametrize(
    "labels_on_backend", [False, True], ids=["numpy-labels", "labels"]
)
def test_extract_with_labels_keeps_signal_backend(
    array_backend,
    labels_on_backend,
    reduction,
    sample_voxeldata_3dt,
    make_sample_voxeldata_mask,
):
    """Region reductions match NumPy without moving or computing the samples."""
    labels = make_sample_voxeldata_mask(int)
    labels.data[0] = 1
    labels.data[1, :, :2] = 2
    values = sample_voxeldata_3dt.values
    reduce = getattr(np, reduction)
    expected = np.stack(
        [
            reduce(values[:, 0].reshape(4, -1), axis=-1),
            reduce(values[:, 1, :, :2].reshape(4, -1), axis=-1),
        ],
        axis=-1,
    )
    if labels_on_backend:
        labels = to_backend(labels, array_backend)
    data = to_backend(sample_voxeldata_3dt, array_backend)

    with forbid_computing(data):
        result = vd.extract_with_labels(data, labels, reduction)

    assert_backend(result, array_backend)
    assert_array_equal(result.region, [1, 2])
    assert_allclose(result.transpose("time", "region").to_numpy(), expected)


@pytest.mark.usefixtures("label_backend")
def test_overlapping_mask_layers_keep_signal_backend(
    array_backend, sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """Overlapping stacked layers pool their own voxels on every backend."""
    layers = np.zeros((2, 2, 3, 4), dtype=int)
    layers[0, 0] = 7
    layers[1, :, 0] = 7
    labels = (
        make_sample_voxeldata_mask(int).expand_dims(mask=["A", "B"]).copy(data=layers)
    )
    values = sample_voxeldata_3dt.values
    data = to_backend(sample_voxeldata_3dt, array_backend)

    with forbid_computing(data):
        result = vd.extract_with_labels(data, to_backend(labels, array_backend))

    assert_backend(result, array_backend)
    assert_allclose(result.sel(region="A").to_numpy(), values[:, 0].mean(axis=(-2, -1)))
    assert_allclose(
        result.sel(region="B").to_numpy(), values[:, :, 0].mean(axis=(-2, -1))
    )


@pytest.mark.parametrize("n_selected", [0, 5, 24], ids=["empty", "partial", "full"])
def test_unmask_keeps_backend_dtype_and_laziness(
    array_backend, n_selected, make_sample_voxeldata_mask
):
    """Reconstruction matches the scatter oracle without computing the samples."""
    mask = make_sample_voxeldata_mask()
    selected = np.random.default_rng(0).permutation(mask.size)[:n_selected]
    mask.data.flat[selected] = True
    samples = np.arange(1, 4 * n_selected + 1).reshape(4, n_selected)
    expected = np.full((4, *mask.shape), -1)
    expected[:, mask.values] = samples
    signals = xr.DataArray(
        array_backend.convert(samples),
        dims=("time", "space"),
        coords={"time": [0.0, 0.5, 1.0, 1.5]},
    )
    if array_backend.lazy and n_selected:
        # Chunks along `space` are merged so each output chunk holds whole volumes.
        signals = signals.chunk(space=2)

    with forbid_computing(signals):
        result = vd.unmask(signals, mask, fill_value=-1)

    assert_backend(result, array_backend)
    assert result.dtype == samples.dtype
    assert_array_equal(result.to_numpy(), expected)
    assert_array_equal(result.time, signals.time)
    if array_backend.lazy:
        assert result.data.chunks == ((2, 2), (2,), (3,), (4,))


def test_unmask_raw_array_without_leading_dimensions(
    array_backend, make_sample_voxeldata_mask
):
    """A raw backend array of samples reconstructs one volume on its backend."""
    mask = make_sample_voxeldata_mask()
    mask.data[0, 1] = True
    mask.data[1, :, 2] = True
    samples = np.arange(1.0, 8.0)
    expected = np.zeros(mask.shape)
    expected[mask.values] = samples

    result = vd.unmask(array_backend.convert(samples), mask)

    assert_backend(result, array_backend)
    assert_array_equal(result.to_numpy(), expected)
    if array_backend.lazy:
        assert result.data.chunks == ((2,), (3,), (4,))


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
@pytest.mark.parametrize("container", ["array", "dataset"])
def test_save_copies_device_samples_to_host(
    array_backend, suffix, container, sample_voxeldata_3dt, tmp_path
):
    """Saving writes device samples, deferring Dask chunks until the write runs."""
    pytest.importorskip("zarr" if suffix == ".zarr" else "h5netcdf")
    data = to_backend(sample_voxeldata_3dt, array_backend)
    trace = xr.DataArray(
        array_backend.convert(np.arange(4.0)), dims="time", coords={"time": data.time}
    )
    source = data if container == "array" else xr.Dataset({"v": data, "trace": trace})
    path = tmp_path / f"data{suffix}"

    # Deferred writes need Dask, which an `io`-only install lacks.
    deferred = {"compute": False} if array_backend.lazy else {}
    with forbid_computing(data):
        task = vd.save(source, path, **deferred)
    if array_backend.lazy:
        task.compute()

    if container == "array":
        with vd.load_array(path) as actual:
            assert_array_equal(actual.values, sample_voxeldata_3dt.values)
    else:
        with vd.load_dataset(path) as actual:
            assert_array_equal(actual["v"].values, sample_voxeldata_3dt.values)
            assert_array_equal(actual["trace"].values, np.arange(4.0))
