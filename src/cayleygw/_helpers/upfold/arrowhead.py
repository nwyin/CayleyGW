"""Matrix-free Schur-complement shift-invert eigensolver for frontier IP/EA states."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as spla

from ...tools.records.spectrum import IPEAResult
from ..errors import ValidationError
from ..gpu import Backend, gpu_eigh, resolve_backend
from ..tools.spectrum import _chemical_potential_from_problem
from ..validate import ComplexArray, FloatArray, _check

if TYPE_CHECKING:
    from ...tools.logger import Stages
    from ...upfold import UpfoldedDysonHamiltonian

_DENSE_CUTOFF = 256
_MAX_DENSE_FALLBACK = 4096
_MAX_KRYLOV_STATES = 192
_POLE_GUARD = 1.0e-8
_BOUNDARY_MARGIN = 1.0e-8
_RESIDUAL_TOL = 1.0e-8
_SCHUR_BLOCK = 2048
_NUDGE_OFFSETS = (
    1.0e-6,
    -1.0e-6,
    1.0e-5,
    -1.0e-5,
    1.0e-4,
    -1.0e-4,
    1.0e-3,
    -1.0e-3,
    1.0e-2,
    -1.0e-2,
)


def _select_shift(
    mu: float,
    poles: FloatArray,
    *,
    force_nudge: bool = False,
) -> float | None:
    """Return a shift near ``mu`` avoiding bath poles within ``_POLE_GUARD``."""

    if poles.size == 0:
        return mu if not force_nudge else mu + 1.0e-5
    if not force_nudge and float(np.min(np.abs(poles - mu))) >= _POLE_GUARD:
        return mu
    for offset in _NUDGE_OFFSETS:
        candidate = mu + offset
        if float(np.min(np.abs(poles - candidate))) >= 1.0e-7:
            return candidate
    return None


def _ldl_inertia(matrix: ComplexArray) -> tuple[int, int, int]:
    """Return ``(neg, zero, pos)`` eigenvalue counts of a Hermitian matrix via LDL^H."""

    _, d_blk, _ = la.ldl(matrix, hermitian=True)
    n = matrix.shape[0]
    neg = 0
    zero = 0
    pos = 0
    idx = 0
    while idx < n:
        if idx + 1 < n and (d_blk[idx + 1, idx] != 0 or d_blk[idx, idx + 1] != 0):
            block_evals = np.linalg.eigvalsh(d_blk[idx : idx + 2, idx : idx + 2])
            neg += int(np.count_nonzero(block_evals < 0.0))
            zero += int(np.count_nonzero(block_evals == 0.0))
            pos += int(np.count_nonzero(block_evals > 0.0))
            idx += 2
        else:
            diag_val = float(np.real(d_blk[idx, idx]))
            if diag_val < 0.0:
                neg += 1
            elif diag_val > 0.0:
                pos += 1
            else:
                zero += 1
            idx += 1
    return neg, zero, pos


def _build_schur_cpu(
    f_mat: ComplexArray,
    w_hole: ComplexArray,
    w_part: ComplexArray,
    d_hole: FloatArray,
    d_part: FloatArray,
    sigma: float,
) -> tuple[ComplexArray, FloatArray, FloatArray]:
    """Form ``S(sigma) = (F - sigma*I) - W (D_bath - sigma)^-1 W^H`` in chunks."""

    m_dim = f_mat.shape[0]
    inv_dh = 1.0 / (d_hole - sigma)
    inv_dp = 1.0 / (d_part - sigma)
    schur = np.array(f_mat, dtype=np.complex128, copy=True)
    schur[np.diag_indices(m_dim)] -= sigma
    for w_blk, inv_d in ((w_hole, inv_dh), (w_part, inv_dp)):
        k_blk = w_blk.shape[1]
        for start in range(0, k_blk, _SCHUR_BLOCK):
            sl = slice(start, min(start + _SCHUR_BLOCK, k_blk))
            chunk = w_blk[:, sl]
            schur -= (chunk * inv_d[sl]) @ chunk.conj().T
    schur = 0.5 * (schur + schur.conj().T)
    return schur, inv_dh, inv_dp


def _dense_frontier(
    problem: UpfoldedDysonHamiltonian,
    *,
    mu: float,
    ip_count: int,
    ea_count: int,
    threshold: float,
    selected_backend: str,
    threads: int | None,
    limited_threads_ctx: Any,
) -> IPEAResult:
    """Compute exact frontier IP/EA states via full dense diagonalization."""

    if selected_backend == "gpu":
        energies, eigenvectors = gpu_eigh(problem.matrix)
    else:
        with nullcontext() if threads is None else limited_threads_ctx(threads):
            energies, eigenvectors = np.linalg.eigh(problem.matrix)
    energies = np.ascontiguousarray(energies, dtype=np.float64)
    physical_weights = np.sum(np.abs(eigenvectors[problem.physical_slice]) ** 2, axis=0)
    physical_weights = np.ascontiguousarray(physical_weights, dtype=np.float64)

    occupied = energies < mu
    unoccupied = energies > mu
    n_occupied = int(np.count_nonzero(occupied))
    n_unoccupied = int(np.count_nonzero(unoccupied))
    n_boundary = int(energies.size) - n_occupied - n_unoccupied

    eligible = physical_weights >= threshold
    removal = np.flatnonzero(occupied & eligible)
    addition = np.flatnonzero(unoccupied & eligible)
    removal = removal[np.argsort(mu - energies[removal], kind="stable")][:ip_count]
    addition = addition[np.argsort(energies[addition] - mu, kind="stable")][:ea_count]
    removal_energies = energies[removal]
    addition_energies = energies[addition]
    return IPEAResult(
        chemical_potential=mu,
        minimum_weight=threshold,
        n_occupied_poles=n_occupied,
        n_unoccupied_poles=n_unoccupied,
        n_boundary_poles=n_boundary,
        ip_eigenvalue_indices=removal,
        ionization_potentials=-removal_energies,
        removal_pole_energies=removal_energies,
        ip_physical_weights=physical_weights[removal],
        ea_eigenvalue_indices=addition,
        electron_affinities=-addition_energies,
        addition_pole_energies=addition_energies,
        ea_physical_weights=physical_weights[addition],
    )


def _gpu_thick_restart_lanczos(
    op_inv_gpu: Any,
    apply_a_block_gpu: Any,
    dim: int,
    k: int,
    tol: float = 1.0e-12,
    max_restarts: int = 35,
    seed: int = 0,
) -> tuple[FloatArray, ComplexArray, FloatArray]:
    """Run Hermitian thick-restart Lanczos on ``op_inv_gpu`` entirely on GPU."""

    import cupy as cp  # noqa: PLC0415

    m_steps = min(dim, max(2 * k + 16, 48))
    p_keep = min(m_steps - 4, k + max(6, k // 2))
    rng = cp.random.default_rng(seed)
    q_basis = cp.zeros((dim, m_steps + 1), dtype=cp.complex128)
    q0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    q0 /= cp.linalg.norm(q0)
    q_basis[:, 0] = q0

    t_mat = cp.zeros((m_steps, m_steps), dtype=cp.complex128)
    start = 0
    beta_tail = 0.0
    theta = cp.zeros(m_steps, dtype=cp.float64)
    z_mat = cp.eye(m_steps, dtype=cp.complex128)

    for _ in range(max_restarts):
        for j in range(start, m_steps):
            w_vec = op_inv_gpu(q_basis[:, j])
            if j > 0:
                if start > 0 and j == start:
                    w_vec -= q_basis[:, :start] @ t_mat[:start, j]
                else:
                    w_vec -= t_mat[j - 1, j] * q_basis[:, j - 1]
            alpha = float(cp.vdot(q_basis[:, j], w_vec).real.item())
            t_mat[j, j] = alpha
            w_vec -= alpha * q_basis[:, j]
            q_view = q_basis[:, : j + 1]
            w_vec -= q_view @ (q_view.conj().T @ w_vec)
            w_vec -= q_view @ (q_view.conj().T @ w_vec)
            beta = float(cp.linalg.norm(w_vec).item())
            if j + 1 < m_steps:
                if beta < 1.0e-14:
                    w_vec = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
                    w_vec -= q_view @ (q_view.conj().T @ w_vec)
                    w_vec -= q_view @ (q_view.conj().T @ w_vec)
                    beta = float(cp.linalg.norm(w_vec).item())
                q_basis[:, j + 1] = w_vec / beta
                t_mat[j, j + 1] = beta
                t_mat[j + 1, j] = beta
            else:
                beta_tail = beta
                if beta > 0.0:
                    q_basis[:, m_steps] = w_vec / beta

        theta, z_mat = cp.linalg.eigh(t_mat)
        order = cp.argsort(cp.abs(theta))[::-1]
        theta = theta[order]
        z_mat = z_mat[:, order]
        rel_res = cp.abs(beta_tail * z_mat[-1, :k]) / cp.maximum(cp.abs(theta[:k]), 1.0e-30)
        if float(cp.max(rel_res).item()) < tol:
            break

        q_basis[:, :p_keep] = q_basis[:, :m_steps] @ z_mat[:, :p_keep]
        q_basis[:, p_keep] = q_basis[:, m_steps]
        t_mat.fill(0.0)
        diag_idx = cp.arange(p_keep)
        t_mat[diag_idx, diag_idx] = theta[:p_keep]
        couplings = beta_tail * z_mat[-1, :p_keep]
        t_mat[:p_keep, p_keep] = couplings.conj()
        t_mat[p_keep, :p_keep] = couplings
        start = p_keep

    v_gpu = q_basis[:, :m_steps] @ z_mat[:, :k]
    v_gpu, _ = cp.linalg.qr(v_gpu, mode="reduced")
    av_gpu = apply_a_block_gpu(v_gpu)
    h_proj = v_gpu.conj().T @ av_gpu
    h_proj = 0.5 * (h_proj + h_proj.conj().T)
    evals_gpu, u_gpu = cp.linalg.eigh(h_proj)
    evecs_gpu = v_gpu @ u_gpu
    residuals_gpu = cp.linalg.norm(
        av_gpu @ u_gpu - evecs_gpu * evals_gpu[None, :],
        axis=0,
    )
    evals = cp.asnumpy(evals_gpu).astype(np.float64)
    evecs = cp.asnumpy(evecs_gpu)
    residuals = cp.asnumpy(residuals_gpu).astype(np.float64)
    del q_basis, t_mat, z_mat, v_gpu, av_gpu, h_proj, evals_gpu, u_gpu, evecs_gpu, residuals_gpu
    return evals, evecs, residuals


def _solve_cpu_krylov(
    f_mat: ComplexArray,
    w_hole: ComplexArray,
    w_part: ComplexArray,
    d_hole: FloatArray,
    d_part: FloatArray,
    sigma: float,
) -> tuple[Any, tuple[int, int, int]] | None:
    """Build Schur factor on CPU and return a Krylov runner plus inertia."""

    m_dim = f_mat.shape[0]
    k_h = d_hole.size
    k_p = d_part.size
    dim = m_dim + k_h + k_p

    schur, inv_dh, inv_dp = _build_schur_cpu(f_mat, w_hole, w_part, d_hole, d_part, sigma)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", la.LinAlgWarning)
        lu, piv = la.lu_factor(schur)
    diag_min = float(np.min(np.abs(np.diag(lu))))
    scale = max(1.0, float(np.linalg.norm(schur, ord=np.inf)))
    if diag_min < 1.0e-12 * scale:
        return None

    s_neg, s_zero, s_pos = _ldl_inertia(schur)
    n_below = s_neg + int(np.count_nonzero(d_hole < sigma)) + int(np.count_nonzero(d_part < sigma))
    n_above = s_pos + int(np.count_nonzero(d_hole > sigma)) + int(np.count_nonzero(d_part > sigma))
    inertia = (n_below, s_zero, n_above)

    def op_inv(vec: ComplexArray) -> ComplexArray:
        v = np.asarray(vec, dtype=np.complex128)
        u = v[:m_dim]
        bh = v[m_dim : m_dim + k_h]
        bp = v[m_dim + k_h :]
        rhs = np.array(u, dtype=np.complex128, copy=True)
        if k_h:
            rhs -= w_hole @ (inv_dh * bh)
        if k_p:
            rhs -= w_part @ (inv_dp * bp)
        x = la.lu_solve((lu, piv), rhs)
        parts = [x]
        if k_h:
            parts.append(inv_dh * (bh - (x.conj() @ w_hole).conj()))
        if k_p:
            parts.append(inv_dp * (bp - (x.conj() @ w_part).conj()))
        return np.concatenate(parts)

    def op_a(vec: ComplexArray) -> ComplexArray:
        v = np.asarray(vec, dtype=np.complex128)
        x = v[:m_dim]
        yh = v[m_dim : m_dim + k_h]
        yp = v[m_dim + k_h :]
        top = f_mat @ x
        if k_h:
            top = top + w_hole @ yh
        if k_p:
            top = top + w_part @ yp
        parts = [top]
        if k_h:
            parts.append((x.conj() @ w_hole).conj() + d_hole * yh)
        if k_p:
            parts.append((x.conj() @ w_part).conj() + d_part * yp)
        return np.concatenate(parts)

    def apply_a_block(vecs: ComplexArray) -> ComplexArray:
        x_blk = vecs[:m_dim, :]
        yh_blk = vecs[m_dim : m_dim + k_h, :]
        yp_blk = vecs[m_dim + k_h :, :]
        top = f_mat @ x_blk
        if k_h:
            top = top + w_hole @ yh_blk
        if k_p:
            top = top + w_part @ yp_blk
        rows = [top]
        if k_h:
            rows.append((x_blk.conj().T @ w_hole).conj().T + d_hole[:, None] * yh_blk)
        if k_p:
            rows.append((x_blk.conj().T @ w_part).conj().T + d_part[:, None] * yp_blk)
        return np.vstack(rows)

    a_op = spla.LinearOperator((dim, dim), matvec=op_a, dtype=np.complex128)
    opinv_op = spla.LinearOperator((dim, dim), matvec=op_inv, dtype=np.complex128)

    def run_eigsh(k_req: int) -> tuple[FloatArray, ComplexArray, FloatArray]:
        try:
            _, raw_evecs = spla.eigsh(a_op, k=k_req, sigma=sigma, OPinv=opinv_op, which="LM")
        except spla.ArpackNoConvergence as err:
            if err.eigenvectors.shape[1] == 0:
                raise
            raw_evecs = err.eigenvectors
        q_orth, _ = np.linalg.qr(raw_evecs, mode="reduced")
        aq_orth = apply_a_block(q_orth)
        h_proj = q_orth.conj().T @ aq_orth
        h_proj = 0.5 * (h_proj + h_proj.conj().T)
        evals, u_mat = np.linalg.eigh(h_proj)
        evecs = q_orth @ u_mat
        residuals = np.linalg.norm(aq_orth @ u_mat - evecs * evals[None, :], axis=0)
        return evals.astype(np.float64), evecs, residuals.astype(np.float64)

    return run_eigsh, inertia


def _solve_gpu_krylov(
    f_mat: ComplexArray,
    w_hole: ComplexArray,
    w_part: ComplexArray,
    d_hole: FloatArray,
    d_part: FloatArray,
    sigma: float,
) -> tuple[Any, tuple[int, int, int]] | None:
    """Build Schur factor on GPU and return a Krylov runner plus inertia."""

    import cupy as cp  # noqa: PLC0415
    import cupyx.scipy.linalg as cpx_la  # noqa: PLC0415

    m_dim = f_mat.shape[0]
    k_h = d_hole.size
    k_p = d_part.size
    dim = m_dim + k_h + k_p

    f_gpu = cp.asarray(f_mat, dtype=cp.complex128)
    wh_gpu = cp.asarray(w_hole, dtype=cp.complex128)
    wp_gpu = cp.asarray(w_part, dtype=cp.complex128)
    dh_gpu = cp.asarray(d_hole, dtype=cp.float64)
    dp_gpu = cp.asarray(d_part, dtype=cp.float64)
    inv_dh_gpu = 1.0 / (dh_gpu - sigma)
    inv_dp_gpu = 1.0 / (dp_gpu - sigma)

    schur_gpu = f_gpu.copy()
    schur_gpu[cp.diag_indices(m_dim)] -= sigma
    for w_blk, inv_d in ((wh_gpu, inv_dh_gpu), (wp_gpu, inv_dp_gpu)):
        k_blk = int(w_blk.shape[1])
        for start in range(0, k_blk, _SCHUR_BLOCK):
            sl = slice(start, min(start + _SCHUR_BLOCK, k_blk))
            chunk = w_blk[:, sl]
            schur_gpu -= (chunk * inv_d[sl]) @ chunk.conj().T
    schur_gpu = 0.5 * (schur_gpu + schur_gpu.conj().T)

    s_evals = cp.linalg.eigvalsh(schur_gpu)
    scale = max(1.0, float(cp.max(cp.abs(s_evals)).item()))
    if float(cp.min(cp.abs(s_evals)).item()) < 1.0e-12 * scale:
        del f_gpu, wh_gpu, wp_gpu, dh_gpu, dp_gpu, inv_dh_gpu, inv_dp_gpu, schur_gpu, s_evals
        return None

    s_neg = int(cp.count_nonzero(s_evals < 0.0).item())
    s_zero = int(cp.count_nonzero(s_evals == 0.0).item())
    s_pos = m_dim - s_neg - s_zero
    n_below = s_neg + int(np.count_nonzero(d_hole < sigma)) + int(np.count_nonzero(d_part < sigma))
    n_above = s_pos + int(np.count_nonzero(d_hole > sigma)) + int(np.count_nonzero(d_part > sigma))
    inertia = (n_below, s_zero, n_above)
    del s_evals

    lu_gpu, piv_gpu = cpx_la.lu_factor(schur_gpu)
    del schur_gpu

    def op_inv_gpu(vec_gpu: Any) -> Any:
        u = vec_gpu[:m_dim]
        bh = vec_gpu[m_dim : m_dim + k_h]
        bp = vec_gpu[m_dim + k_h :]
        rhs = u.copy()
        if k_h:
            rhs -= wh_gpu @ (inv_dh_gpu * bh)
        if k_p:
            rhs -= wp_gpu @ (inv_dp_gpu * bp)
        x = cpx_la.lu_solve((lu_gpu, piv_gpu), rhs)
        parts = [x]
        if k_h:
            parts.append(inv_dh_gpu * (bh - (x.conj() @ wh_gpu).conj()))
        if k_p:
            parts.append(inv_dp_gpu * (bp - (x.conj() @ wp_gpu).conj()))
        return cp.concatenate(parts)

    def apply_a_block_gpu(vecs_gpu: Any) -> Any:
        x_blk = vecs_gpu[:m_dim, :]
        yh_blk = vecs_gpu[m_dim : m_dim + k_h, :]
        yp_blk = vecs_gpu[m_dim + k_h :, :]
        top = f_gpu @ x_blk
        if k_h:
            top = top + wh_gpu @ yh_blk
        if k_p:
            top = top + wp_gpu @ yp_blk
        rows = [top]
        if k_h:
            rows.append((x_blk.conj().T @ wh_gpu).conj().T + dh_gpu[:, None] * yh_blk)
        if k_p:
            rows.append((x_blk.conj().T @ wp_gpu).conj().T + dp_gpu[:, None] * yp_blk)
        return cp.vstack(rows)

    def run_gpu_lanczos(k_req: int) -> tuple[FloatArray, ComplexArray, FloatArray]:
        return _gpu_thick_restart_lanczos(op_inv_gpu, apply_a_block_gpu, dim, k_req)

    return run_gpu_lanczos, inertia


def _extract_from_krylov(
    *,
    conv_evals: FloatArray,
    conv_weights: FloatArray,
    mu: float,
    sigma: float,
    ip_count: int,
    ea_count: int,
    threshold: float,
    inertia: tuple[int, int, int],
) -> tuple[bool, IPEAResult]:
    """Check frontier completeness and assemble ``IPEAResult`` from converged pairs."""

    n_below_sigma, n_at_sigma, n_above_sigma = inertia
    if sigma == mu:
        n_occupied = n_below_sigma
        n_boundary = n_at_sigma
        n_unoccupied = n_above_sigma
    elif sigma < mu:
        between = int(np.count_nonzero((conv_evals > sigma) & (conv_evals < mu)))
        at_mu = int(np.count_nonzero(conv_evals == mu))
        n_occupied = n_below_sigma + n_at_sigma + between
        n_boundary = at_mu
        n_unoccupied = n_above_sigma - between - at_mu
    else:
        between = int(np.count_nonzero((conv_evals > mu) & (conv_evals < sigma)))
        at_mu = int(np.count_nonzero(conv_evals == mu))
        n_occupied = n_below_sigma - between - at_mu
        n_boundary = at_mu
        n_unoccupied = n_above_sigma + n_at_sigma + between

    occ_all = np.flatnonzero(conv_evals < mu)
    occ_all = occ_all[np.argsort(mu - conv_evals[occ_all], kind="stable")]
    unocc_all = np.flatnonzero(conv_evals > mu)
    unocc_all = unocc_all[np.argsort(conv_evals[unocc_all] - mu, kind="stable")]

    occ_eligible_pos = np.flatnonzero(conv_weights[occ_all] >= threshold)
    unocc_eligible_pos = np.flatnonzero(conv_weights[unocc_all] >= threshold)

    dmax = float(np.max(np.abs(conv_evals - sigma))) if conv_evals.size else 0.0
    occ_ok = ip_count == 0
    if not occ_ok and occ_eligible_pos.size >= ip_count:
        outer_ip_energy = float(conv_evals[occ_all[occ_eligible_pos[ip_count - 1]]])
        occ_ok = (
            outer_ip_energy > sigma - dmax + _BOUNDARY_MARGIN
            and sigma + dmax > mu + _BOUNDARY_MARGIN
        )
    unocc_ok = ea_count == 0
    if not unocc_ok and unocc_eligible_pos.size >= ea_count:
        outer_ea_energy = float(conv_evals[unocc_all[unocc_eligible_pos[ea_count - 1]]])
        unocc_ok = (
            outer_ea_energy < sigma + dmax - _BOUNDARY_MARGIN
            and sigma - dmax < mu - _BOUNDARY_MARGIN
        )

    sel_occ_pos = occ_eligible_pos[:ip_count]
    sel_unocc_pos = unocc_eligible_pos[:ea_count]
    sel_occ_idx = occ_all[sel_occ_pos]
    sel_unocc_idx = unocc_all[sel_unocc_pos]
    removal_energies = np.ascontiguousarray(conv_evals[sel_occ_idx], dtype=np.float64)
    addition_energies = np.ascontiguousarray(conv_evals[sel_unocc_idx], dtype=np.float64)
    ip_global_indices = np.ascontiguousarray(n_occupied - 1 - sel_occ_pos, dtype=np.int64)
    ea_global_indices = np.ascontiguousarray(
        n_occupied + n_boundary + sel_unocc_pos,
        dtype=np.int64,
    )
    result = IPEAResult(
        chemical_potential=mu,
        minimum_weight=threshold,
        n_occupied_poles=n_occupied,
        n_unoccupied_poles=n_unoccupied,
        n_boundary_poles=n_boundary,
        ip_eigenvalue_indices=ip_global_indices,
        ionization_potentials=-removal_energies,
        removal_pole_energies=removal_energies,
        ip_physical_weights=np.ascontiguousarray(conv_weights[sel_occ_idx], dtype=np.float64),
        ea_eigenvalue_indices=ea_global_indices,
        electron_affinities=-addition_energies,
        addition_pole_energies=addition_energies,
        ea_physical_weights=np.ascontiguousarray(conv_weights[sel_unocc_idx], dtype=np.float64),
    )
    return occ_ok and unocc_ok, result


def _frontier_ip_ea(
    problem: UpfoldedDysonHamiltonian,
    *,
    n_ip: int = 3,
    n_ea: int = 3,
    chemical_potential: float | None = None,
    minimum_weight: float = 1.0e-1,
    backend: Backend = "cpu",
    stages: Stages,
    threads: int | None,
    limited_threads_ctx: Any,
) -> IPEAResult:
    """Compute frontier IP/EA poles without materializing the dense matrix."""

    ip_count = _check.nonnegative_integer(n_ip, "n_ip")
    ea_count = _check.nonnegative_integer(n_ea, "n_ea")
    threshold = _check.nonnegative_real(minimum_weight, "minimum_weight")
    selected_backend = resolve_backend(backend)
    mu = (
        _chemical_potential_from_problem(problem)
        if chemical_potential is None
        else _check.finite_real(chemical_potential, "chemical_potential")
    )

    dim = problem.dimension
    k_init = min(dim - 2, max(2 * (ip_count + ea_count) + 12, 20))
    if dim <= _DENSE_CUTOFF or k_init >= dim - 2:
        with stages.stage("upfolded diagonalization", dimension=dim):
            return _dense_frontier(
                problem,
                mu=mu,
                ip_count=ip_count,
                ea_count=ea_count,
                threshold=threshold,
                selected_backend=selected_backend,
                threads=threads,
                limited_threads_ctx=limited_threads_ctx,
            )

    f_mat = np.asarray(problem.physical_matrix, dtype=np.complex128)
    w_hole = np.asarray(problem.hole.couplings, dtype=np.complex128)
    w_part = np.asarray(problem.particle.couplings, dtype=np.complex128)
    d_hole = np.asarray(problem.hole.poles, dtype=np.float64)
    d_part = np.asarray(problem.particle.poles, dtype=np.float64)
    poles = np.concatenate([d_hole, d_part])
    m_dim = problem.nphysical

    with stages.stage("arrowhead diagonalization", dimension=dim):
        ctx = (
            nullcontext()
            if (selected_backend == "gpu" or threads is None)
            else limited_threads_ctx(threads)
        )
        with ctx:
            sigma = _select_shift(mu, poles, force_nudge=False)
            built = None
            if sigma is not None:
                built = (
                    _solve_gpu_krylov(f_mat, w_hole, w_part, d_hole, d_part, sigma)
                    if selected_backend == "gpu"
                    else _solve_cpu_krylov(f_mat, w_hole, w_part, d_hole, d_part, sigma)
                )
            if built is None:
                sigma = _select_shift(mu, poles, force_nudge=True)
                if sigma is not None:
                    built = (
                        _solve_gpu_krylov(f_mat, w_hole, w_part, d_hole, d_part, sigma)
                        if selected_backend == "gpu"
                        else _solve_cpu_krylov(f_mat, w_hole, w_part, d_hole, d_part, sigma)
                    )
            if built is None or sigma is None:
                if dim <= _MAX_DENSE_FALLBACK:
                    return _dense_frontier(
                        problem,
                        mu=mu,
                        ip_count=ip_count,
                        ea_count=ea_count,
                        threshold=threshold,
                        selected_backend=selected_backend,
                        threads=threads,
                        limited_threads_ctx=limited_threads_ctx,
                    )
                raise ValidationError(
                    "could not find a nonsingular shift near chemical_potential"
                )

            run_krylov, inertia = built
            k_cap = min(dim - 2, _MAX_KRYLOV_STATES)
            k_cur = min(k_cap, k_init)
            result: IPEAResult | None = None
            while True:
                evals, evecs, residuals = run_krylov(k_cur)
                scales = np.maximum(1.0, np.abs(evals))
                converged = residuals <= _RESIDUAL_TOL * scales
                conv_evals = evals[converged]
                conv_weights = np.sum(np.abs(evecs[:m_dim, converged]) ** 2, axis=0)
                ok, result = _extract_from_krylov(
                    conv_evals=conv_evals,
                    conv_weights=conv_weights,
                    mu=mu,
                    sigma=sigma,
                    ip_count=ip_count,
                    ea_count=ea_count,
                    threshold=threshold,
                    inertia=inertia,
                )
                if ok:
                    return result
                if k_cur >= k_cap:
                    if dim <= _MAX_DENSE_FALLBACK:
                        return _dense_frontier(
                            problem,
                            mu=mu,
                            ip_count=ip_count,
                            ea_count=ea_count,
                            threshold=threshold,
                            selected_backend=selected_backend,
                            threads=threads,
                            limited_threads_ctx=limited_threads_ctx,
                        )
                    return result
                k_cur = min(k_cap, 2 * k_cur)
