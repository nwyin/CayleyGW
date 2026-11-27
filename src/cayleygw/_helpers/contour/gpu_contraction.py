"""Optional CuPy GPU contour node solves and moment contractions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .. import tolerances as limits
from ..gpu import Precision, resolve_precision
from ..screening.resolvent import _raise_node_error
from ..types import Sector
from ..validate import ComplexArray, IntArray
from .quadrature import _hermitian_zeroth, _raise_lowest_node_failure

if TYPE_CHECKING:
    from ...screening import ProjectedRPAResolvent
    from ...tools.logger import Stages
    from ..cayley import CayleyMap


def _check_nodes_cpu(resolvent: ProjectedRPAResolvent, nodes: ComplexArray) -> None:
    """Run the exact pole-distance guard on every representative node before GPU solves."""

    power = resolvent.screening.spectral_parameter_power
    diagonal = resolvent._diagonal
    max_diag = float(np.max(diagonal))
    lower_squared = resolvent.spectral_lower_bound**power
    upper_squared = resolvent.spectral_upper_bound**power
    label = "RPA" if resolvent.screening.name == "RPA" else "TDA"
    for node in nodes:
        squared = complex(node) ** power
        free_distance = float(np.min(np.abs(squared - diagonal)))
        if squared.real < lower_squared:
            rpa_distance = abs(squared - lower_squared)
        elif squared.real > upper_squared:
            rpa_distance = abs(squared - upper_squared)
        else:
            rpa_distance = abs(squared.imag)
        threshold = limits.ABSOLUTE_TOLERANCE + limits.RELATIVE_TOLERANCE * max(
            abs(squared), max_diag, upper_squared
        )
        if free_distance <= threshold:
            _raise_node_error(
                "free particle-hole pole", complex(node), free_distance, rpa_distance, threshold
            )
        if rpa_distance <= threshold:
            _raise_node_error(
                f"interacting {label} pole", complex(node), free_distance, rpa_distance, threshold
            )


def _gpu_weighted_gram(
    v_gpu: Any,
    weights_gpu: Any,
    *,
    mixed: bool,
    row_block: int = 32768,
) -> Any:
    """Compute ``V.T @ diag(w) @ V`` on GPU using two real products."""

    import cupy as cp  # noqa: PLC0415

    rows, naux = v_gpu.shape
    real_acc = cp.zeros((naux, naux), dtype=cp.float64)
    imag_acc = cp.zeros((naux, naux), dtype=cp.float64)
    w_dtype = cp.float32 if mixed else cp.float64
    for start in range(0, rows, row_block):
        stop = min(start + row_block, rows)
        blk = v_gpu[start:stop]
        wr = weights_gpu.real[start:stop].astype(w_dtype, copy=False)
        wi = weights_gpu.imag[start:stop].astype(w_dtype, copy=False)
        pr = cp.matmul(blk.T, wr[:, None] * blk)
        pi = cp.matmul(blk.T, wi[:, None] * blk)
        real_acc += pr.astype(cp.float64, copy=False) if mixed else pr
        imag_acc += pi.astype(cp.float64, copy=False) if mixed else pi
    return real_acc + 1j * imag_acc


def _gpu_contract_external(
    factors_gpu: Any,
    auxiliary_gpu: Any,
    *,
    mixed: bool,
) -> Any:
    """Return ``C_k = B A_k B.T`` on GPU for every order ``k``."""

    import cupy as cp  # noqa: PLC0415

    orders, naux, _ = auxiliary_gpu.shape
    if mixed:
        b_f32 = factors_gpu.astype(cp.float32, copy=False)
        a_r = auxiliary_gpu.real.astype(cp.float32, copy=False)
        a_i = auxiliary_gpu.imag.astype(cp.float32, copy=False)
        real_part = cp.matmul(cp.matmul(b_f32, a_r), b_f32.T).astype(cp.float64)
        imag_part = cp.matmul(cp.matmul(b_f32, a_i), b_f32.T).astype(cp.float64)
        return real_part + 1j * imag_part
    interleaved = auxiliary_gpu.view(cp.float64).reshape(orders, naux, 2 * naux)
    half = cp.matmul(factors_gpu, interleaved).view(cp.complex128)
    real_part = cp.matmul(cp.ascontiguousarray(half.real), factors_gpu.T)
    imag_part = cp.matmul(cp.ascontiguousarray(half.imag), factors_gpu.T)
    return real_part + 1j * imag_part


def gpu_contour_moments(
    resolvent: ProjectedRPAResolvent,
    mapping: CayleyMap,
    internal: dict[Sector, IntArray],
    nodes: ComplexArray,
    weights: ComplexArray,
    order: int,
    block_size: int,
    stages: Stages,
    n_points: int,
    *,
    precision: Precision = "fp64",
) -> dict[Sector, ComplexArray]:
    """Run contour node Woodbury solves and orbital moment contractions on GPU.

    Keeps ``(N_q/2, n_aux, n_aux)`` in VRAM when it fits safely and spills to host
    RAM with chunked GPU streaming otherwise so large molecules do not OOM.
    """

    import cupy as cp  # noqa: PLC0415

    mixed = resolve_precision(precision) == "mixed"
    node_count = nodes.size
    local_node_count = node_count // 2
    rep_nodes = nodes[:local_node_count]
    _check_nodes_cpu(resolvent, rep_nodes)

    naux = int(resolvent.factors.shape[0])
    reference = resolvent.reference
    nmo = int(reference.nmo)
    order_count = order + 1
    power = resolvent.screening.spectral_parameter_power
    multiplier = float(resolvent.screening.kernel_multiplier)

    v_dtype = cp.float32 if mixed else cp.float64
    v_gpu = cp.asarray(resolvent.v_matrix, dtype=v_dtype)
    diag_gpu = cp.asarray(resolvent._diagonal, dtype=cp.float64)

    free_bytes, _ = cp.cuda.runtime.memGetInfo()
    proj_bytes = local_node_count * naux * naux * 16
    keep_on_gpu = proj_bytes < int(0.55 * free_bytes)

    if keep_on_gpu:
        projected_store: Any = cp.empty((local_node_count, naux, naux), dtype=cp.complex128)
    else:
        projected_store = np.empty((local_node_count, naux, naux), dtype=np.complex128)

    solve_bytes_per_node = max(1, 3 * naux * naux * 16)
    node_batch = max(1, min(local_node_count, (512 * 1024 * 1024) // solve_bytes_per_node, 16))
    eye_gpu = cp.eye(naux, dtype=cp.complex128)

    with stages.stage(
        "contour node solves",
        nodes=n_points,
        solved=local_node_count,
        n_aux=naux,
    ):
        for start in range(0, local_node_count, node_batch):
            stop = min(start + node_batch, local_node_count)
            bsz = stop - start
            q_batch = cp.empty((bsz, naux, naux), dtype=cp.complex128)
            for idx in range(bsz):
                squared = complex(rep_nodes[start + idx]) ** power
                inv_free = 1.0 / (squared - diag_gpu)
                q_batch[idx] = _gpu_weighted_gram(v_gpu, inv_free, mixed=mixed)
            coeff_batch = eye_gpu[None, :, :] - multiplier * q_batch
            try:
                s_batch = cp.linalg.solve(coeff_batch, q_batch)
            except Exception as exc:
                _raise_lowest_node_failure([(start, exc)], nodes)
            s_batch = 0.5 * (s_batch + cp.swapaxes(s_batch, -1, -2))
            if keep_on_gpu:
                projected_store[start:stop] = s_batch
            else:
                projected_store[start:stop] = cp.asnumpy(s_batch)
            del q_batch, coeff_batch, s_batch
            stages.progress("contour node solves", stop, local_node_count)

    del v_gpu, diag_gpu, eye_gpu
    cp.get_default_memory_pool().free_all_blocks()

    aux_bytes_per_orb = max(1, 2 * order_count * naux * naux * 16)
    free_after, _ = cp.cuda.runtime.memGetInfo()
    max_gpu_block = max(1, min(32, int(0.25 * free_after) // aux_bytes_per_orb))
    eff_block = min(max(block_size, min(8, max_gpu_block)), max_gpu_block)

    quadrature_weights = float(power) * (0.5 * weights)
    nodes_gpu = cp.asarray(nodes, dtype=cp.complex128)
    qweights_gpu = cp.asarray(quadrature_weights, dtype=cp.complex128)
    upper_gpu = slice(0, local_node_count)
    lower_idx_gpu = cp.arange(node_count - 1, node_count - 1 - local_node_count, -1)

    if keep_on_gpu:
        projected_mat_gpu = projected_store.reshape(local_node_count, naux * naux)
        stream_nodes = 0
    else:
        projected_mat_gpu = None
        stream_nodes = max(1, min(local_node_count, (256 * 1024 * 1024) // max(1, naux * naux * 16)))

    totals_by_sector: dict[Sector, ComplexArray] = {}
    with stages.stage(
        "quadrature and moment contraction",
        n_max=order,
        n_orbitals=sum(internal[sector].size for sector in Sector),
    ):
        for sector in Sector:
            sector_internal = internal[sector]
            sign = -1.0 if sector is Sector.HOLE else 1.0
            total_gpu = cp.zeros((order_count, nmo, nmo), dtype=cp.complex128)
            for start in range(0, sector_internal.size, eff_block):
                stop = min(start + eff_block, sector_internal.size)
                orb_block = sector_internal[start:stop]
                bsz = orb_block.size
                e_gpu = cp.asarray(reference.mo_energy[orb_block], dtype=cp.float64)
                freqs = e_gpu[:, None] + sign * nodes_gpu[None, :]
                offsets = freqs - mapping.center
                cayley = (offsets + 1j * mapping.scale) / (offsets - 1j * mapping.scale)
                powers = cp.empty((bsz, order_count, node_count), dtype=cp.complex128)
                powers[:, 0, :] = 1.0
                for m_ord in range(order):
                    powers[:, m_ord + 1, :] = powers[:, m_ord, :] * cayley
                power_rows = bsz * order_count
                upper_p = (powers[:, :, upper_gpu] * qweights_gpu[None, None, upper_gpu]).reshape(
                    power_rows, local_node_count
                )
                lower_p = (
                    powers[:, :, lower_idx_gpu] * qweights_gpu[None, None, lower_idx_gpu]
                ).reshape(power_rows, local_node_count).conj()
                stacked_p = cp.concatenate((upper_p, lower_p), axis=0)
                if keep_on_gpu:
                    stacked_flat = cp.matmul(stacked_p, projected_mat_gpu)
                else:
                    stacked_flat = cp.zeros((2 * power_rows, naux * naux), dtype=cp.complex128)
                    for n0 in range(0, local_node_count, stream_nodes):
                        n1 = min(n0 + stream_nodes, local_node_count)
                        chunk_gpu = cp.asarray(
                            projected_store[n0:n1].reshape(n1 - n0, naux * naux)
                        )
                        stacked_flat += cp.matmul(stacked_p[:, n0:n1], chunk_gpu)
                        del chunk_gpu
                aux_flat = stacked_flat[:power_rows] + stacked_flat[power_rows:].conj()
                aux_block = aux_flat.reshape(bsz, order_count, naux, naux)
                del powers, upper_p, lower_p, stacked_p, stacked_flat, aux_flat

                for loc_i, orb in enumerate(orb_block):
                    ext_gpu = cp.asarray(
                        np.ascontiguousarray(resolvent.factors[:, :, orb].T),
                        dtype=cp.float64,
                    )
                    contrib_gpu = _gpu_contract_external(
                        ext_gpu,
                        aux_block[loc_i],
                        mixed=mixed,
                    )
                    total_gpu += contrib_gpu
                    del ext_gpu, contrib_gpu
                del aux_block
            total_host = cp.asnumpy(total_gpu)
            if mixed:
                # FP32 contractions have ~1e-7 roundoff asymmetry on C_0; enforce exact Hermiticity.
                c0 = total_host[0]
                asym = float(np.linalg.norm(c0 - c0.conj().T, ord="fro"))
                scale = max(1.0, float(np.linalg.norm(c0, ord="fro")))
                if asym > 1.0e-5 * scale:
                    _hermitian_zeroth(total_host, 0, f"gpu {sector.name.lower()} physical-space")
                total_host[0] = 0.5 * (c0 + c0.conj().T)
            else:
                _hermitian_zeroth(total_host, 0, f"gpu {sector.name.lower()} physical-space")
            totals_by_sector[sector] = total_host
            del total_gpu

    del projected_store, projected_mat_gpu, nodes_gpu, qweights_gpu
    cp.get_default_memory_pool().free_all_blocks()
    return totals_by_sector
