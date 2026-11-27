"""Optional CuPy GPU backend primitives (device detection, eigensolve, DF AO-to-MO).

All ``cupy`` imports are deferred so CPU-only environments incur zero import overhead
and require no GPU dependencies.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING, Any, Iterator, Literal

import numpy as np

from .errors import ValidationError
from .validate import ComplexArray, FloatArray

if TYPE_CHECKING:
    from ..tools.logger import Stages

Backend = Literal["cpu", "gpu", "auto"]
Precision = Literal["fp64", "mixed"]

_ACTIVE_GPU_EIGH: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cayleygw_gpu_eigh",
    default=False,
)


def has_cupy() -> bool:
    """Return whether CuPy is installed and at least one CUDA device is accessible."""

    try:
        import cupy as cp  # noqa: PLC0415

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def resolve_backend(backend: Backend) -> Literal["cpu", "gpu"]:
    """Validate ``backend`` and resolve ``'auto'`` to ``'gpu'`` if a CUDA device exists."""

    if backend not in ("cpu", "gpu", "auto"):
        raise ValidationError(f"backend must be 'cpu', 'gpu', or 'auto'; got {backend!r}")
    if backend == "cpu":
        return "cpu"
    if backend == "gpu":
        if not has_cupy():
            raise ValidationError("backend='gpu' requires CuPy and an accessible CUDA device")
        return "gpu"
    return "gpu" if has_cupy() else "cpu"


def resolve_precision(precision: Precision) -> Precision:
    """Validate ``precision`` (``'fp64'`` or ``'mixed'``)."""

    if precision not in ("fp64", "mixed"):
        raise ValidationError(f"precision must be 'fp64' or 'mixed'; got {precision!r}")
    return precision


@contextlib.contextmanager
def gpu_eigh_context(enabled: bool) -> Iterator[None]:
    """Enable GPU Hermitian eigensolves within the enclosed dynamic scope."""

    token = _ACTIVE_GPU_EIGH.set(bool(enabled))
    try:
        yield
    finally:
        _ACTIVE_GPU_EIGH.reset(token)


def use_gpu_eigh() -> bool:
    """Return whether GPU Hermitian eigensolves are currently active."""

    return _ACTIVE_GPU_EIGH.get()


def to_numpy(array: Any, dtype: Any | None = None) -> np.ndarray:
    """Convert a NumPy or CuPy array to a host NumPy array without requiring CuPy."""

    if hasattr(array, "get") and callable(array.get):
        array = array.get()
    return np.asarray(array, dtype=dtype) if dtype is not None else np.asarray(array)


def gpu_eigh(matrix: ComplexArray) -> tuple[FloatArray, ComplexArray]:
    """Diagonalize a Hermitian matrix on GPU via CuPy/cuSOLVER and return host arrays."""

    import cupy as cp  # noqa: PLC0415

    matrix_gpu = cp.asarray(matrix)
    eigenvalues_gpu, eigenvectors_gpu = cp.linalg.eigh(matrix_gpu)
    eigenvalues = cp.asnumpy(eigenvalues_gpu)
    eigenvectors = cp.asnumpy(eigenvectors_gpu)
    del matrix_gpu, eigenvalues_gpu, eigenvectors_gpu
    return np.ascontiguousarray(eigenvalues, dtype=np.float64), eigenvectors


def gpu_ao2mo_df(
    df_object: Any,
    coefficients: FloatArray,
    nmo: int,
    stages: Stages,
) -> FloatArray:
    """Transform packed PySCF DF AO blocks to MO factors on GPU in chunks."""

    import cupy as cp  # noqa: PLC0415
    from pyscf import lib  # noqa: PLC0415

    naux = int(df_object.get_naoaux())
    factor_store = np.empty((naux, nmo, nmo), dtype=np.float64)
    coeff_gpu = cp.asarray(coefficients, dtype=cp.float64)
    nao = int(coefficients.shape[0])
    offset = 0
    with stages.stage("AO-to-MO transform", n_aux=naux, n_mo=nmo):
        for packed_block in df_object.loop():
            ao_block = lib.unpack_tril(to_numpy(packed_block))
            nblk = int(ao_block.shape[0])
            ao_gpu = cp.asarray(ao_block, dtype=cp.float64)
            half = cp.matmul(ao_gpu.reshape(nblk * nao, nao), coeff_gpu).reshape(nblk, nao, nmo)
            mo_gpu = cp.matmul(
                cp.swapaxes(half, 1, 2).reshape(nblk * nmo, nao), coeff_gpu
            ).reshape(nblk, nmo, nmo)
            mo_gpu = cp.swapaxes(mo_gpu, 1, 2)
            stop = offset + nblk
            factor_store[offset:stop] = cp.asnumpy(mo_gpu)
            offset = stop
            del ao_gpu, half, mo_gpu
            stages.progress("AO-to-MO transform", offset, naux)
    del coeff_gpu
    return factor_store
