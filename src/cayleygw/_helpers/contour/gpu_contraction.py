"""Optional CuPy GPU contour node solves and moment contractions."""

from __future__ import annotations

import contextlib
import os
import tempfile
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .. import tolerances as limits
from ..errors import ValidationError
from ..gpu import Precision, resolve_precision
from ..screening.resolvent import _raise_node_error
from ..types import Sector
from ..validate import ComplexArray, IntArray
from .quadrature import _hermitian_zeroth, _raise_lowest_node_failure

if TYPE_CHECKING:
    from ...screening import ProjectedRPAResolvent
    from ...tools.logger import Stages
    from ..cayley import CayleyMap

StorageTier = Literal["vram", "host_ram", "memmap"]


def _available_host_ram_bytes() -> int:
    """Return a conservative estimate of available host RAM in bytes."""

    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil  # noqa: PLC0415

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        if hasattr(os, "sysconf_names"):
            if "SC_AVPHYS_PAGES" in os.sysconf_names:
                return int(os.sysconf("SC_AVPHYS_PAGES")) * page_size
            if "SC_PHYS_PAGES" in os.sysconf_names:
                return (int(os.sysconf("SC_PHYS_PAGES")) * page_size) // 2
    except (OSError, ValueError):
        pass
    return 4 * 1024 * 1024 * 1024


def _select_storage_tier(
    tri_bytes: int,
    free_vram: int,
    avail_host_ram: int,
    *,
    vram_fraction: float = 0.55,
    host_fraction: float = 0.50,
) -> StorageTier:
    """Select VRAM, host RAM, or temporary disk memmap for packed resolvents."""

    if tri_bytes < int(vram_fraction * free_vram):
        return "vram"
    if tri_bytes < int(host_fraction * avail_host_ram):
        return "host_ram"
    return "memmap"


def _allocate_projected_tri(
    local_node_count: int,
    n_tri: int,
    tier: StorageTier,
    stack: contextlib.ExitStack,
) -> Any:
    """Allocate ``(local_node_count, n_tri)`` packed storage on the selected tier."""

    shape = (local_node_count, n_tri)
    if tier == "vram":
        import cupy as cp  # noqa: PLC0415

        return cp.empty(shape, dtype=cp.complex128)
    if tier == "host_ram":
        return np.empty(shape, dtype=np.complex128)
    if tier == "memmap":
        tmpdir = stack.enter_context(tempfile.TemporaryDirectory(prefix="cayleygw_tri_"))
        path = os.path.join(tmpdir, "projected_tri.dat")
        return np.memmap(path, dtype=np.complex128, mode="w+", shape=shape)
    raise ValidationError(f"unsupported GPU storage tier: {tier!r}")


def _pack_symmetrized_upper(s_batch: Any, tri_r: Any, tri_c: Any) -> Any:
    """Symmetrize a batch of square matrices and return their packed upper triangles."""

    s_tri = s_batch[:, tri_r, tri_c]
    s_tri += s_batch[:, tri_c, tri_r]
    s_tri *= 0.5
    return s_tri


def _unpack_upper_triangle(tri_slice: Any, tri_r: Any, tri_c: Any, out: Any) -> None:
    """Scatter packed upper-triangle stacks ``(orders, n_tri)`` into ``(orders, n, n)``."""

    out[:, tri_r, tri_c] = tri_slice
    out[:, tri_c, tri_r] = tri_slice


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
    row_block: int | None = None,
    out: Any | None = None,
) -> Any:
    """Compute ``V.T @ diag(w) @ V`` on GPU using two real products."""

    import cupy as cp  # noqa: PLC0415

    rows, naux = v_gpu.shape
    if rows == 0:
        if out is None:
            return cp.zeros((naux, naux), dtype=cp.complex128)
        out.fill(0)
        return out

    w_dtype = cp.float32 if mixed else cp.float64
    v_dtype = w_dtype
    if row_block is None:
        elem_bytes = 4 if mixed else 8
        row_block = min(32768, max(2048, (128 * 1024 * 1024) // max(1, naux * elem_bytes)))

    real_acc = (
        cp.zeros((naux, naux), dtype=cp.float64)
        if mixed
        else cp.empty((naux, naux), dtype=cp.float64)
    )
    imag_acc = (
        cp.zeros((naux, naux), dtype=cp.float64)
        if mixed
        else cp.empty((naux, naux), dtype=cp.float64)
    )
    buf_rows = min(row_block, rows)
    work = cp.empty((buf_rows, naux), dtype=v_dtype)
    prod = cp.empty((naux, naux), dtype=v_dtype) if (mixed or rows > row_block) else None
    wr_all = cp.asarray(weights_gpu.real, dtype=w_dtype)
    wi_all = cp.asarray(weights_gpu.imag, dtype=w_dtype)
    need_copy = isinstance(v_gpu, np.ndarray) or v_gpu.dtype != v_dtype

    for start in range(0, rows, row_block):
        stop = min(start + row_block, rows)
        cur_rows = stop - start
        blk = cp.asarray(v_gpu[start:stop], dtype=v_dtype) if need_copy else v_gpu[start:stop]
        w_buf = work[:cur_rows]
        cp.multiply(blk, wr_all[start:stop, None], out=w_buf)
        if not mixed and start == 0:
            cp.matmul(blk.T, w_buf, out=real_acc)
        else:
            cp.matmul(blk.T, w_buf, out=prod)
            real_acc += prod
        cp.multiply(blk, wi_all[start:stop, None], out=w_buf)
        if not mixed and start == 0:
            cp.matmul(blk.T, w_buf, out=imag_acc)
        else:
            cp.matmul(blk.T, w_buf, out=prod)
            imag_acc += prod
        if need_copy:
            del blk

    if out is None:
        out = cp.empty((naux, naux), dtype=cp.complex128)
    out.real = real_acc
    out.imag = imag_acc
    return out


def _gpu_contract_external(
    factors_gpu: Any,
    auxiliary_gpu: Any,
    *,
    mixed: bool,
    out: Any | None = None,
) -> Any:
    """Return ``C_k = B A_k B.T`` on GPU for every order ``k``."""

    import cupy as cp  # noqa: PLC0415

    orders, naux, _ = auxiliary_gpu.shape
    nmo = int(factors_gpu.shape[0])
    if out is None:
        out = cp.empty((orders, nmo, nmo), dtype=cp.complex128)
    if mixed:
        b_f32 = factors_gpu.astype(cp.float32, copy=False)
        a_r = auxiliary_gpu.real.astype(cp.float32, copy=False)
        a_i = auxiliary_gpu.imag.astype(cp.float32, copy=False)
        out.real = cp.matmul(cp.matmul(b_f32, a_r), b_f32.T)
        out.imag = cp.matmul(cp.matmul(b_f32, a_i), b_f32.T)
        return out
    interleaved = auxiliary_gpu.view(cp.float64).reshape(orders, naux, 2 * naux)
    half = cp.matmul(factors_gpu, interleaved).view(cp.complex128)
    out.real = cp.matmul(cp.ascontiguousarray(half.real), factors_gpu.T)
    out.imag = cp.matmul(cp.ascontiguousarray(half.imag), factors_gpu.T)
    return out


def _stage_factors_on_gpu(factors_host: Any, naux: int, nmo: int) -> Any:
    """Copy ``(naux, nmo, nmo)`` DF factors to ``(nmo, nmo, naux)`` in bounded chunks."""

    import cupy as cp  # noqa: PLC0415

    factors_orb_gpu = cp.empty((nmo, nmo, naux), dtype=cp.float64)
    chunk_p = max(1, min(naux, (64 * 1024 * 1024) // max(1, nmo * nmo * 8)))
    for p0 in range(0, naux, chunk_p):
        p1 = min(p0 + chunk_p, naux)
        chunk_gpu = cp.asarray(factors_host[p0:p1], dtype=cp.float64)
        factors_orb_gpu[:, :, p0:p1] = chunk_gpu.transpose(2, 1, 0)
        del chunk_gpu
    return factors_orb_gpu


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
    storage_tier: StorageTier | None = None,
    factors_on_gpu: bool | None = None,
) -> dict[Sector, ComplexArray]:
    """Run contour node Woodbury solves and orbital moment contractions on GPU.

    Stores only the packed upper triangle ``(N_q/2, n_tri)`` of each symmetric
    projected resolvent across three adaptive tiers (GPU VRAM -> host RAM ->
    temporary ``np.memmap``) so large molecules never OOM.
    """

    import cupy as cp  # noqa: PLC0415

    mixed = resolve_precision(precision) == "mixed"
    node_count = nodes.size
    local_node_count = node_count // 2
    rep_nodes = nodes[:local_node_count]
    _check_nodes_cpu(resolvent, rep_nodes)

    naux = int(resolvent.factors.shape[0])
    n_tri = naux * (naux + 1) // 2
    reference = resolvent.reference
    nmo = int(reference.nmo)
    order_count = order + 1
    power = resolvent.screening.spectral_parameter_power
    multiplier = float(resolvent.screening.kernel_multiplier)

    cp.get_default_memory_pool().free_all_blocks()
    tri_r_cpu, tri_c_cpu = np.triu_indices(naux)
    tri_r = cp.asarray(tri_r_cpu, dtype=cp.int32)
    tri_c = cp.asarray(tri_c_cpu, dtype=cp.int32)
    del tri_r_cpu, tri_c_cpu

    v_dtype = cp.float32 if mixed else cp.float64
    v_elem_bytes = 4 if mixed else 8
    v_bytes = int(resolvent.v_matrix.shape[0]) * int(resolvent.v_matrix.shape[1]) * v_elem_bytes
    free_vram_v, _ = cp.cuda.runtime.memGetInfo()
    keep_v_on_gpu = v_bytes < int(0.35 * free_vram_v)
    v_source: Any = (
        cp.asarray(resolvent.v_matrix, dtype=v_dtype)
        if keep_v_on_gpu
        else resolvent.v_matrix
    )
    diag_gpu = cp.asarray(resolvent._diagonal, dtype=cp.float64)

    free_vram, _ = cp.cuda.runtime.memGetInfo()
    tri_bytes = local_node_count * n_tri * 16
    avail_host_ram = _available_host_ram_bytes()
    tier = (
        _select_storage_tier(tri_bytes, free_vram, avail_host_ram)
        if storage_tier is None
        else storage_tier
    )
    if tier not in ("vram", "host_ram", "memmap"):
        raise ValidationError(f"unsupported GPU storage tier: {tier!r}")

    with contextlib.ExitStack() as stack:
        projected_tri = _allocate_projected_tri(local_node_count, n_tri, tier, stack)
        try:
            free_for_solve, _ = cp.cuda.runtime.memGetInfo()
            solve_bytes_per_node = max(1, 5 * naux * naux * 16)
            solve_budget = max(
                solve_bytes_per_node,
                min(1024 * 1024 * 1024, int(0.50 * free_for_solve)),
            )
            node_batch = max(
                1, min(local_node_count, solve_budget // solve_bytes_per_node, 16)
            )

            with stages.stage(
                "contour node solves",
                nodes=n_points,
                solved=local_node_count,
                n_aux=naux,
                storage=tier,
            ):
                for start in range(0, local_node_count, node_batch):
                    stop = min(start + node_batch, local_node_count)
                    bsz = stop - start
                    q_batch = cp.empty((bsz, naux, naux), dtype=cp.complex128)
                    for idx in range(bsz):
                        squared = complex(rep_nodes[start + idx]) ** power
                        inv_free = 1.0 / (squared - diag_gpu)
                        _gpu_weighted_gram(
                            v_source, inv_free, mixed=mixed, out=q_batch[idx]
                        )
                    coeff_batch = cp.empty_like(q_batch)
                    cp.multiply(q_batch, -multiplier, out=coeff_batch)
                    coeff_batch.reshape(bsz, naux * naux)[:, :: naux + 1] += 1.0
                    try:
                        s_batch = cp.linalg.solve(coeff_batch, q_batch)
                    except Exception as exc:
                        _raise_lowest_node_failure([(start, exc)], nodes)
                    del q_batch, coeff_batch
                    s_tri = _pack_symmetrized_upper(s_batch, tri_r, tri_c)
                    del s_batch
                    if tier == "vram":
                        projected_tri[start:stop] = s_tri
                    else:
                        projected_tri[start:stop] = cp.asnumpy(s_tri)
                    del s_tri
                    stages.progress("contour node solves", stop, local_node_count)
                if isinstance(projected_tri, np.memmap):
                    projected_tri.flush()

            del v_source, diag_gpu
            cp.get_default_memory_pool().free_all_blocks()

            free_after, _ = cp.cuda.runtime.memGetInfo()
            tri_node_bytes = max(1, n_tri * 16)
            if tier == "vram":
                stream_nodes = 0
                stream_chunk_bytes = 0
            else:
                stream_budget = min(
                    256 * 1024 * 1024, max(tri_node_bytes, int(0.15 * free_after))
                )
                stream_nodes = max(1, min(local_node_count, stream_budget // tri_node_bytes))
                stream_chunk_bytes = stream_nodes * tri_node_bytes

            tri_mult = 2 if tier == "vram" else 3
            aux_tri_bytes_per_orb = max(1, tri_mult * order_count * tri_node_bytes)
            reserved_bytes = (
                order_count * (naux * naux + 2 * nmo * nmo + 2 * nmo * naux) * 16
                + stream_chunk_bytes
            )
            factors_bytes = naux * nmo * nmo * 8
            keep_factors_on_gpu = (
                factors_bytes < int(0.35 * max(0, free_after - reserved_bytes))
                if factors_on_gpu is None
                else bool(factors_on_gpu)
            )
            factors_orb_gpu: Any = None
            try:
                if keep_factors_on_gpu:
                    factors_orb_gpu = _stage_factors_on_gpu(resolvent.factors, naux, nmo)
                    reserved_bytes += factors_bytes
                avail_for_block = max(
                    aux_tri_bytes_per_orb,
                    int(0.40 * max(0, free_after - reserved_bytes)),
                )
                max_gpu_block = max(1, min(32, avail_for_block // aux_tri_bytes_per_orb))
                eff_block = min(max(block_size, min(8, max_gpu_block)), max_gpu_block)

                quadrature_weights = float(power) * (0.5 * weights)
                nodes_gpu = cp.asarray(nodes, dtype=cp.complex128)
                qweights_gpu = cp.asarray(quadrature_weights, dtype=cp.complex128)
                upper_gpu = slice(0, local_node_count)
                lower_idx_gpu = cp.arange(node_count - 1, node_count - 1 - local_node_count, -1)

                aux_orb = cp.empty((order_count, naux, naux), dtype=cp.complex128)
                contrib_buf = cp.empty((order_count, nmo, nmo), dtype=cp.complex128)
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
                            cayley = (offsets + 1j * mapping.scale) / (
                                offsets - 1j * mapping.scale
                            )
                            powers = cp.empty(
                                (bsz, order_count, node_count), dtype=cp.complex128
                            )
                            powers[:, 0, :] = 1.0
                            for m_ord in range(order):
                                powers[:, m_ord + 1, :] = powers[:, m_ord, :] * cayley
                            power_rows = bsz * order_count
                            upper_p = (
                                powers[:, :, upper_gpu] * qweights_gpu[None, None, upper_gpu]
                            ).reshape(power_rows, local_node_count)
                            lower_p = (
                                powers[:, :, lower_idx_gpu]
                                * qweights_gpu[None, None, lower_idx_gpu]
                            ).reshape(power_rows, local_node_count).conj()
                            stacked_p = cp.concatenate((upper_p, lower_p), axis=0)
                            del e_gpu, freqs, offsets, cayley, powers, upper_p, lower_p
                            if tier == "vram":
                                stacked_flat_tri = cp.matmul(stacked_p, projected_tri)
                            else:
                                stacked_flat_tri = cp.zeros(
                                    (2 * power_rows, n_tri),
                                    dtype=cp.complex128,
                                )
                                for n0 in range(0, local_node_count, stream_nodes):
                                    n1 = min(n0 + stream_nodes, local_node_count)
                                    chunk_gpu = cp.asarray(projected_tri[n0:n1])
                                    stacked_flat_tri += cp.matmul(stacked_p[:, n0:n1], chunk_gpu)
                                    del chunk_gpu
                            del stacked_p
                            aux_tri_flat = stacked_flat_tri[:power_rows]
                            partner_tri_flat = stacked_flat_tri[power_rows:]
                            cp.conjugate(partner_tri_flat, out=partner_tri_flat)
                            aux_tri_flat += partner_tri_flat
                            del partner_tri_flat
                            aux_tri = aux_tri_flat.reshape(bsz, order_count, n_tri)

                            if factors_orb_gpu is None:
                                ext_block_host = np.ascontiguousarray(
                                    resolvent.factors[:, :, orb_block].transpose(2, 1, 0)
                                )
                                ext_block_gpu = cp.asarray(ext_block_host, dtype=cp.float64)
                                del ext_block_host
                            else:
                                ext_block_gpu = None

                            for loc_i, orb in enumerate(orb_block):
                                _unpack_upper_triangle(aux_tri[loc_i], tri_r, tri_c, aux_orb)
                                ext_gpu = (
                                    factors_orb_gpu[int(orb)]
                                    if factors_orb_gpu is not None
                                    else ext_block_gpu[loc_i]
                                )
                                _gpu_contract_external(
                                    ext_gpu,
                                    aux_orb,
                                    mixed=mixed,
                                    out=contrib_buf,
                                )
                                total_gpu += contrib_buf
                            if ext_block_gpu is not None:
                                del ext_block_gpu
                            del stacked_flat_tri, aux_tri_flat, aux_tri
                        total_host = cp.asnumpy(total_gpu)
                        if mixed:
                            # FP32 contractions have ~1e-7 asymmetry on C_0; keep Hermitian.
                            c0 = total_host[0]
                            asym = float(np.linalg.norm(c0 - c0.conj().T, ord="fro"))
                            scale = max(1.0, float(np.linalg.norm(c0, ord="fro")))
                            if asym > 1.0e-5 * scale:
                                _hermitian_zeroth(
                                    total_host, 0, f"gpu {sector.name.lower()} physical-space"
                                )
                            total_host[0] = 0.5 * (c0 + c0.conj().T)
                        else:
                            _hermitian_zeroth(
                                total_host, 0, f"gpu {sector.name.lower()} physical-space"
                            )
                        totals_by_sector[sector] = total_host
                        del total_gpu

                del aux_orb, contrib_buf, nodes_gpu, qweights_gpu
            finally:
                if factors_orb_gpu is not None:
                    del factors_orb_gpu
        finally:
            if isinstance(projected_tri, np.memmap):
                mmap_obj = getattr(projected_tri, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()
            del projected_tri
            cp.get_default_memory_pool().free_all_blocks()

    del tri_r, tri_c
    cp.get_default_memory_pool().free_all_blocks()
    return totals_by_sector
