"""Array backend detection shared across modules."""

from typing import Any


def is_cuda_array(array: Any) -> bool:
    """Return whether an array, or a Dask array's chunks, live on a CUDA device.

    Parameters
    ----------
    array : Any
        Duck array, such as a NumPy, CuPy, or Dask array.

    Returns
    -------
    bool
        Whether the array, or the chunk type a Dask array declares, exposes the
        CUDA array interface.
    """
    return hasattr(getattr(array, "_meta", array), "__cuda_array_interface__")
