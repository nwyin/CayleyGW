"""Optional CuPy GPU helpers for unitary realization and spectral extraction.

All ``cupy`` imports are deferred inside functions so CPU-only environments
incur zero import overhead and require no GPU dependencies.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import schur

from ..._helpers import tolerances as limits
from ..._helpers.errors import RefusalError
from ..._helpers.gpu import use_gpu_eigh
from ..._helpers.validate import ComplexArray, FloatArray, _check

GPU_REALIZATION_MIN_DIM = 256


def gpu_realization_active(dimension: int) -> bool:
    """Return whether GPU realization helpers should run for ``dimension``."""

    return use_gpu_eigh() and dimension >= GPU_REALIZATION_MIN_DIM


def _seal_from_device(array_gpu: Any, name: str) -> np.ndarray:
    """Verify finiteness on device, copy to host, and mark read-only without copying."""

    import cupy as cp  # noqa: PLC0415

    if not bool(cp.all(cp.isfinite(array_gpu))):
        raise RefusalError(f"{name} must contain finite values", kind="block-cmv")
    host = cp.asnumpy(cp.ascontiguousarray(array_gpu))
    host.setflags(write=False)
    return host


def build_gpu_prefix_cache(
    matrix: ComplexArray,
    band: ComplexArray,
    rank: int,
    *,
    gpu_matrix: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Cache the prefix matrix, closure band slice, and selector on GPU."""

    import cupy as cp  # noqa: PLC0415

    matrix_gpu = gpu_matrix if gpu_matrix is not None else cp.asarray(matrix, dtype=cp.complex128)
    band_gpu = cp.asarray(band, dtype=cp.complex128)
    selector_gpu = cp.zeros((matrix.shape[0], rank), dtype=cp.complex128)
    selector_gpu[:rank] = cp.eye(rank, dtype=cp.complex128)
    return matrix_gpu, band_gpu, selector_gpu


def gpu_reclose_matrix(
    gpu_cache: tuple[Any, Any, Any],
    rotation: ComplexArray,
    start: int,
    stop: int,
    in_left: bool,
) -> tuple[ComplexArray, Any]:
    """Update the closure band of the cached prefix matrix on GPU."""

    import cupy as cp  # noqa: PLC0415

    prefix_matrix_gpu, band_gpu, _ = gpu_cache
    matrix_gpu = prefix_matrix_gpu.copy()
    rotation_gpu = cp.asarray(rotation, dtype=cp.complex128)
    if in_left:
        matrix_gpu[start:stop, :] = cp.matmul(rotation_gpu, band_gpu)
    else:
        matrix_gpu[:, start:stop] = cp.matmul(band_gpu, rotation_gpu)
    del rotation_gpu
    matrix = _seal_from_device(matrix_gpu, "matrix")
    return matrix, matrix_gpu


def _gpu_selector_moment_chain_device(
    u_gpu: Any,
    e_gpu: Any,
    n_max: int,
    *,
    state_gpu: Any | None = None,
    first_order: int = 0,
) -> tuple[Any, Any]:
    """Compute ``E.H @ U**n @ E`` for ``first_order .. n_max`` and final state on GPU."""

    import cupy as cp  # noqa: PLC0415

    rank = int(e_gpu.shape[1])
    result_gpu = cp.empty((n_max + 1 - first_order, rank, rank), dtype=cp.complex128)
    running_gpu = e_gpu.copy() if state_gpu is None else state_gpu
    adjoint_gpu = cp.ascontiguousarray(e_gpu.conj().T)
    for order in range(first_order, n_max + 1):
        result_gpu[order - first_order] = cp.matmul(adjoint_gpu, running_gpu)
        if order < n_max:
            running_gpu = cp.matmul(u_gpu, running_gpu)
    del adjoint_gpu
    return result_gpu, running_gpu


def gpu_selector_moment_tail(
    matrix: ComplexArray,
    selector: ComplexArray,
    state: ComplexArray,
    first_order: int,
    n_max: int,
    *,
    gpu_matrix: Any | None = None,
    gpu_state: Any | None = None,
) -> ComplexArray:
    """Continue ``E.H @ U**n @ E`` from ``matrix @ state`` on GPU."""

    import cupy as cp  # noqa: PLC0415

    u_gpu = gpu_matrix if gpu_matrix is not None else cp.asarray(matrix, dtype=cp.complex128)
    e_gpu = cp.asarray(selector, dtype=cp.complex128)
    prev_gpu = gpu_state if gpu_state is not None else cp.asarray(state, dtype=cp.complex128)
    start_gpu = cp.matmul(u_gpu, prev_gpu)
    tail_gpu, end_gpu = _gpu_selector_moment_chain_device(
        u_gpu,
        e_gpu,
        n_max,
        state_gpu=start_gpu,
        first_order=first_order,
    )
    tail = cp.asnumpy(tail_gpu)
    del e_gpu, start_gpu, tail_gpu, end_gpu
    if gpu_matrix is None:
        del u_gpu
    if gpu_state is None:
        del prev_gpu
    return tail


def gpu_congruence_transform(
    factor: ComplexArray,
    values: ComplexArray,
) -> ComplexArray:
    """Compute ``factor @ values[k] @ factor.H`` on GPU."""

    import cupy as cp  # noqa: PLC0415

    factor_gpu = cp.asarray(factor, dtype=cp.complex128)
    values_gpu = cp.asarray(values, dtype=cp.complex128)
    transformed_gpu = cp.matmul(cp.matmul(factor_gpu, values_gpu), factor_gpu.conj().T)
    result = cp.asnumpy(transformed_gpu)
    del factor_gpu, values_gpu, transformed_gpu
    return result


def gpu_conserved_fields(
    *,
    factor: ComplexArray,
    normalized_values: ComplexArray,
    source_values: ComplexArray,
    matrix: ComplexArray,
    selector: ComplexArray,
    n_max: int,
    gpu_matrix: Any | None = None,
    gpu_selector: Any | None = None,
) -> tuple[
    ComplexArray,
    ComplexArray,
    ComplexArray,
    ComplexArray,
    FloatArray,
    FloatArray,
    Any,
    Any,
]:
    """Compute coupling, reconstructed moments, residuals, and device handles on GPU."""

    import cupy as cp  # noqa: PLC0415

    u_gpu = gpu_matrix if gpu_matrix is not None else cp.asarray(matrix, dtype=cp.complex128)
    e_gpu = gpu_selector if gpu_selector is not None else cp.asarray(selector, dtype=cp.complex128)
    factor_gpu = cp.asarray(factor, dtype=cp.complex128)
    factor_h_gpu = cp.ascontiguousarray(factor_gpu.conj().T)

    coupling_gpu = cp.matmul(factor_gpu, e_gpu.conj().T)
    coupling = _seal_from_device(coupling_gpu, "coupling")
    del coupling_gpu

    norm_recon_gpu, selector_state_gpu = _gpu_selector_moment_chain_device(u_gpu, e_gpu, n_max)
    recon_gpu = cp.matmul(cp.matmul(factor_gpu, norm_recon_gpu), factor_h_gpu)

    norm_target_gpu = cp.asarray(normalized_values, dtype=cp.complex128)
    normalized_residuals = np.asarray(
        cp.asnumpy(cp.linalg.norm(norm_recon_gpu - norm_target_gpu, axis=(1, 2))),
        dtype=np.float64,
    )
    target_gpu = cp.asarray(source_values, dtype=cp.complex128)
    residuals = _check.readonly_real(
        cp.asnumpy(cp.linalg.norm(recon_gpu - target_gpu, axis=(1, 2))),
        "moment_residuals",
    )

    normalized_reconstructed = _seal_from_device(
        norm_recon_gpu, "normalized reconstructed moments"
    )
    reconstructed = _seal_from_device(recon_gpu, "reconstructed moments")
    selector_state = _seal_from_device(selector_state_gpu, "selector state")

    del factor_gpu, factor_h_gpu, norm_recon_gpu, recon_gpu, norm_target_gpu, target_gpu
    if gpu_selector is None:
        del e_gpu

    return (
        coupling,
        normalized_reconstructed,
        reconstructed,
        selector_state,
        normalized_residuals,
        residuals,
        u_gpu,
        selector_state_gpu,
    )


def _gpu_atomic_matrix_moments_device(
    nodes_gpu: Any,
    couplings_gpu: Any,
    n_max: int,
) -> Any:
    """Return device array of atomic moments ``sum_l u_l**n w_l w_l.H`` through ``n_max``."""

    import cupy as cp  # noqa: PLC0415

    nphysical = int(couplings_gpu.shape[0])
    result_gpu = cp.empty((n_max + 1, nphysical, nphysical), dtype=cp.complex128)
    couplings_h_gpu = cp.ascontiguousarray(couplings_gpu.conj().T)
    powers_gpu = cp.ones(nodes_gpu.shape, dtype=cp.complex128)
    for order in range(n_max + 1):
        result_gpu[order] = cp.matmul(couplings_gpu * powers_gpu[None, :], couplings_h_gpu)
        if order < n_max:
            powers_gpu = powers_gpu * nodes_gpu
    del couplings_h_gpu, powers_gpu
    return result_gpu


def gpu_atomic_matrix_moments(
    nodes: ComplexArray,
    couplings: ComplexArray,
    n_max: int,
) -> ComplexArray:
    """Return atomic matrix moments ``sum_l u_l**n w_l w_l.H`` computed on GPU."""

    import cupy as cp  # noqa: PLC0415

    nodes_gpu = cp.asarray(nodes, dtype=cp.complex128)
    couplings_gpu = cp.asarray(couplings, dtype=cp.complex128)
    result_gpu = _gpu_atomic_matrix_moments_device(nodes_gpu, couplings_gpu, n_max)
    result = _seal_from_device(result_gpu, "atomic matrix moments")
    del nodes_gpu, couplings_gpu, result_gpu
    return result


def _gpu_eigendecomposition_device(
    u_gpu: Any,
    residual_threshold: float,
) -> tuple[Any, Any, Any, float, bool]:
    """Run Hermitian-part eigendecomposition and cluster Schur repair on GPU."""

    import cupy as cp  # noqa: PLC0415

    dimension = int(u_gpu.shape[0])
    hermitian_gpu = 0.5 * (u_gpu + u_gpu.conj().T)
    _, vectors_gpu = cp.linalg.eigh(hermitian_gpu)
    del hermitian_gpu
    product_gpu = cp.matmul(u_gpu, vectors_gpu)
    diagonal_gpu = cp.sum(vectors_gpu.conj() * product_gpu, axis=0)
    residual = float(
        cp.linalg.norm(product_gpu - vectors_gpu * diagonal_gpu[None, :], ord="fro")
    )
    if residual <= residual_threshold:
        return diagonal_gpu, vectors_gpu, product_gpu, residual, True

    # Mirrored atoms share a cos(theta) and mix; repair each cluster on its block.
    diagonal_host = cp.asnumpy(diagonal_gpu)
    values = np.real(diagonal_host)
    order = np.argsort(values, kind="stable")
    values = values[order]
    epsilon = float(np.finfo(np.float64).eps)
    gap_threshold = min(0.5, max(8.0 * epsilon, epsilon / max(residual_threshold, epsilon)))
    boundaries = np.flatnonzero(np.diff(values) > gap_threshold) + 1
    clusters = np.split(np.arange(dimension), boundaries)
    largest = max((c.size for c in clusters), default=0)
    if 1 < largest < dimension:
        for cluster in clusters:
            if cluster.size < 2:
                continue
            orig_idx = cp.asarray(order[cluster])
            cols_gpu = vectors_gpu[:, orig_idx]
            prod_cols_gpu = product_gpu[:, orig_idx]
            block = cp.asnumpy(cp.matmul(cols_gpu.conj().T, prod_cols_gpu))
            _, rotation = schur(block, output="complex")
            rot_gpu = cp.asarray(rotation, dtype=cp.complex128)
            vectors_gpu[:, orig_idx] = cp.matmul(cols_gpu, rot_gpu)
            product_gpu[:, orig_idx] = cp.matmul(prod_cols_gpu, rot_gpu)
            del orig_idx, cols_gpu, prod_cols_gpu, rot_gpu
        diagonal_gpu = cp.sum(vectors_gpu.conj() * product_gpu, axis=0)
        residual = float(
            cp.linalg.norm(product_gpu - vectors_gpu * diagonal_gpu[None, :], ord="fro")
        )
        if residual <= residual_threshold:
            return diagonal_gpu, vectors_gpu, product_gpu, residual, True

    return diagonal_gpu, vectors_gpu, product_gpu, residual, False


def gpu_unitary_eigendecomposition(
    matrix: ComplexArray,
    residual_threshold: float,
) -> tuple[ComplexArray, ComplexArray, ComplexArray, float] | None:
    """Diagonalize a unitary matrix on GPU, returning ``None`` if Schur fallback is needed."""

    import cupy as cp  # noqa: PLC0415

    u_gpu = cp.asarray(matrix, dtype=cp.complex128)
    diagonal_gpu, vectors_gpu, product_gpu, residual, converged = _gpu_eigendecomposition_device(
        u_gpu, residual_threshold
    )
    del u_gpu
    if not converged:
        del diagonal_gpu, vectors_gpu, product_gpu
        return None
    diagonal = cp.asnumpy(diagonal_gpu)
    vectors = cp.asnumpy(vectors_gpu)
    product = cp.asnumpy(product_gpu)
    del diagonal_gpu, vectors_gpu, product_gpu
    return diagonal, vectors, product, residual


def gpu_unit_circle_atoms(
    matrix: ComplexArray,
    coupling: ComplexArray,
    conserved_order: int,
    target: ComplexArray,
    thresholds: FloatArray,
    *,
    gpu_matrix: Any | None = None,
) -> dict[str, Any] | None:
    """Extract and validate unit-circle atoms on GPU without downloading ``D x D`` arrays."""

    import cupy as cp  # noqa: PLC0415

    dimension = int(matrix.shape[0])
    matrix_scale = max(1.0, math.sqrt(dimension))
    schur_threshold = limits.ROUNDOFF_TOLERANCE * matrix_scale

    u_gpu = gpu_matrix if gpu_matrix is not None else cp.asarray(matrix, dtype=cp.complex128)
    diagonal_gpu, vectors_gpu, product_gpu, schur_residual, converged = (
        _gpu_eigendecomposition_device(u_gpu, schur_threshold)
    )
    if gpu_matrix is None:
        del u_gpu
    if not converged:
        del diagonal_gpu, vectors_gpu, product_gpu
        return None

    raw_nodes = cp.asnumpy(diagonal_gpu)
    del diagonal_gpu
    if schur_residual > schur_threshold:
        del vectors_gpu, product_gpu
        raise RefusalError(
            "unitary block-CMV matrix has a material Schur off-diagonal "
            f"residual: residual={schur_residual:.3e}, "
            f"threshold={schur_threshold:.3e}",
            kind="sector",
        )
    radial = np.abs(np.abs(raw_nodes) - 1.0)
    maximum_radial = float(np.max(radial))
    radial_threshold = limits.ROUNDOFF_TOLERANCE * matrix_scale
    if maximum_radial > radial_threshold:
        del vectors_gpu, product_gpu
        raise RefusalError(
            "block-CMV Schur nodes are materially off the unit circle: "
            f"residual={maximum_radial:.3e}, threshold={radial_threshold:.3e}",
            kind="sector",
        )

    nodes_unordered = raw_nodes / np.abs(raw_nodes)
    nodes_unordered_gpu = cp.asarray(nodes_unordered, dtype=cp.complex128)
    eigendecomposition_residual = float(
        cp.linalg.norm(product_gpu - vectors_gpu * nodes_unordered_gpu[None, :], ord="fro")
    )
    del product_gpu, nodes_unordered_gpu
    eigendecomposition_threshold = 4.0 * limits.ROUNDOFF_TOLERANCE * matrix_scale
    if eigendecomposition_residual > eigendecomposition_threshold:
        del vectors_gpu
        raise RefusalError(
            "projected block-CMV eigendecomposition is not accurate enough: "
            f"residual={eigendecomposition_residual:.3e}, "
            f"threshold={eigendecomposition_threshold:.3e}",
            kind="sector",
        )

    order = np.argsort(np.mod(np.angle(nodes_unordered), 2.0 * np.pi), kind="stable")
    nodes = np.ascontiguousarray(nodes_unordered[order])
    order_gpu = cp.asarray(order)
    nodes_gpu = cp.asarray(nodes, dtype=cp.complex128)
    coupling_gpu = cp.asarray(coupling, dtype=cp.complex128)
    couplings_gpu = cp.matmul(coupling_gpu, vectors_gpu)[:, order_gpu]
    del coupling_gpu, vectors_gpu, order_gpu

    trace_weights_gpu = cp.sum(couplings_gpu.real**2 + couplings_gpu.imag**2, axis=0)
    reconstructed_gpu = _gpu_atomic_matrix_moments_device(
        nodes_gpu, couplings_gpu, conserved_order
    )
    target_gpu = cp.asarray(target, dtype=cp.complex128)
    moment_residuals = np.asarray(
        cp.asnumpy(cp.linalg.norm(reconstructed_gpu - target_gpu, axis=(1, 2))),
        dtype=np.float64,
    )
    couplings = _seal_from_device(couplings_gpu, "couplings")
    trace_weights = _check.readonly_real(cp.asnumpy(trace_weights_gpu), "trace_weights")
    nodes = _check.readonly_complex(nodes, "nodes")
    moment_residuals = _check.readonly_real(moment_residuals, "moment_residuals")
    del nodes_gpu, couplings_gpu, trace_weights_gpu, reconstructed_gpu, target_gpu

    failed = np.flatnonzero(moment_residuals > thresholds)
    if failed.size:
        failed_order = int(failed[0])
        raise RefusalError(
            "spectral block-CMV decomposition does not conserve a supplied "
            f"moment: order={failed_order}, "
            f"residual={moment_residuals[failed_order]:.3e}, "
            f"threshold={thresholds[failed_order]:.3e}, "
            f"breached={failed.size}, highest={int(failed[-1])}. Increase "
            "N_q, or lower n_conserved.",
            kind="sector",
        )
    return dict(
        nodes=nodes,
        couplings=couplings,
        trace_weights=trace_weights,
        moment_residuals=moment_residuals,
    )
