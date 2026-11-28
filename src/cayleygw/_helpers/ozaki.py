"""Ozaki INT8 Tensor-Core FP64 emulation, 2x SYRK, and LU-IR GPU linear algebra.

All ``cupy`` imports are deferred so CPU-only environments incur zero startup
or dependency overhead.
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Any

import numpy as np

_OZAKI_SLICES = 8
_OZAKI_BITS = 7
_OZAKI_K_BLOCK = 2048
_CUDA_R_32I = 10
_NATIVE_FP64_CAPS = frozenset({(6, 0), (7, 0), (8, 0), (9, 0), (10, 0)})
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_KERNEL_CACHE: dict[str, Any] = {}

_CUDA_SOURCE = r"""
extern "C" __global__
void ozaki_slice_i8(
    const double* __restrict__ x,
    const int* __restrict__ exp_x,
    signed char* __restrict__ out,
    int rows,
    int cols,
    int rows_pad,
    int cols_pad
) {
    size_t plane_stride = (size_t)rows_pad * (size_t)cols_pad;
    for (int r = blockIdx.y * blockDim.y + threadIdx.y;
         r < rows_pad;
         r += blockDim.y * gridDim.y) {
        int exp_r = (r < rows) ? exp_x[r] : 0;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x;
             c < cols_pad;
             c += blockDim.x * gridDim.x) {
            size_t out_idx = (size_t)r * (size_t)cols_pad + (size_t)c;
            if (r >= rows || c >= cols) {
                for (int s = 0; s < 8; ++s) {
                    out[(size_t)s * plane_stride + out_idx] = 0;
                }
                continue;
            }
            double val = ldexp(x[(size_t)r * (size_t)cols + (size_t)c], -exp_r);
            for (int s = 0; s < 8; ++s) {
                double scaled = val * 128.0;
                double qd = rint(scaled);
                if (qd > 127.0) qd = 127.0;
                if (qd < -127.0) qd = -127.0;
                out[(size_t)s * plane_stride + out_idx] = (signed char)((int)qd);
                val = (val - qd * 0.0078125) * 128.0;
            }
        }
    }
}

extern "C" __global__
void ozaki_accum_diag(
    const int* __restrict__ diag_i32,
    double* __restrict__ acc,
    int rows,
    int cols,
    int cols_pad,
    double scale
) {
    for (int r = blockIdx.y * blockDim.y + threadIdx.y;
         r < rows;
         r += blockDim.y * gridDim.y) {
        for (int c = blockIdx.x * blockDim.x + threadIdx.x;
             c < cols;
             c += blockDim.x * gridDim.x) {
            acc[(size_t)r * (size_t)cols + (size_t)c] +=
                (double)diag_i32[(size_t)r * (size_t)cols_pad + (size_t)c] * scale;
        }
    }
}

extern "C" __global__
void ozaki_accum_sym_diag(
    const int* __restrict__ off_i32,
    const int* __restrict__ diag_i32,
    double* __restrict__ acc,
    int dim,
    int dim_pad,
    double scale,
    int has_diag
) {
    for (int r = blockIdx.y * blockDim.y + threadIdx.y;
         r < dim;
         r += blockDim.y * gridDim.y) {
        for (int c = blockIdx.x * blockDim.x + threadIdx.x;
             c < dim;
             c += blockDim.x * gridDim.x) {
            size_t idx_rc = (size_t)r * (size_t)dim_pad + (size_t)c;
            size_t idx_cr = (size_t)c * (size_t)dim_pad + (size_t)r;
            long long sum_val = (long long)off_i32[idx_rc] + (long long)off_i32[idx_cr];
            if (has_diag) {
                sum_val += (long long)diag_i32[idx_rc];
            }
            acc[(size_t)r * (size_t)dim + (size_t)c] += (double)sum_val * scale;
        }
    }
}

extern "C" __global__
void ozaki_rescale_add(
    const double* __restrict__ blk,
    const int* __restrict__ exp_a,
    const int* __restrict__ exp_b,
    double* __restrict__ out,
    int rows,
    int cols,
    double alpha
) {
    for (int r = blockIdx.y * blockDim.y + threadIdx.y;
         r < rows;
         r += blockDim.y * gridDim.y) {
        int ea = exp_a[r];
        for (int c = blockIdx.x * blockDim.x + threadIdx.x;
             c < cols;
             c += blockDim.x * gridDim.x) {
            size_t idx = (size_t)r * (size_t)cols + (size_t)c;
            out[idx] += alpha * ldexp(blk[idx], ea + exp_b[c]);
        }
    }
}

extern "C" __global__
void mirror_lower_to_upper(
    double* __restrict__ mat,
    int dim
) {
    for (int r = blockIdx.y * blockDim.y + threadIdx.y;
         r < dim;
         r += blockDim.y * gridDim.y) {
        for (int c = blockIdx.x * blockDim.x + threadIdx.x;
             c < dim;
             c += blockDim.x * gridDim.x) {
            if (r < c) {
                mat[(size_t)r * (size_t)dim + (size_t)c] =
                    mat[(size_t)c * (size_t)dim + (size_t)r];
            }
        }
    }
}
"""


def _kernel_grid(cols: int, rows: int) -> tuple[int, int]:
    """Return a CUDA 2D grid within the hardware ``gridDim.y <= 65535`` limit."""

    return (max(1, min(65535, (cols + 31) // 32)), max(1, min(65535, (rows + 7) // 8)))


def _get_kernel(name: str) -> Any:
    """Return a cached compiled CuPy RawKernel by name."""

    if name not in _KERNEL_CACHE:
        import cupy as cp  # noqa: PLC0415

        mod = cp.RawModule(code=_CUDA_SOURCE)
        for fn in (
            "ozaki_slice_i8",
            "ozaki_accum_diag",
            "ozaki_accum_sym_diag",
            "ozaki_rescale_add",
            "mirror_lower_to_upper",
        ):
            _KERNEL_CACHE[fn] = mod.get_function(fn)
    return _KERNEL_CACHE[name]


def _device_capability() -> tuple[int, int]:
    """Return ``(major, minor)`` compute capability for the active CUDA device."""

    import cupy as cp  # noqa: PLC0415

    dev_id = int(cp.cuda.runtime.getDevice())
    cached = _DEVICE_CAP_CACHE.get(dev_id)
    if cached is not None:
        return cached
    props = cp.cuda.runtime.getDeviceProperties(dev_id)
    cap = (int(props["major"]), int(props["minor"]))
    _DEVICE_CAP_CACHE[dev_id] = cap
    return cap


def ozaki_enabled() -> bool:
    """Return whether Ozaki INT8 Tensor-Core FP64 emulation is active on this device."""

    env = os.environ.get("CAYLEYGW_GPU_OZAKI", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    major, minor = _device_capability()
    if (major, minor) in _NATIVE_FP64_CAPS:
        return False
    return (major == 7 and minor >= 5) or major >= 8


def _pad16(n: int) -> int:
    """Round ``n`` up to the nearest multiple of 16 for IMMA Tensor Core alignment."""

    return ((n + 15) // 16) * 16


def _row_exponents(mat: Any) -> Any:
    """Return per-row power-of-2 ceiling exponents ``floor(log2(max_row)) + 1``."""

    import cupy as cp  # noqa: PLC0415

    row_max = cp.max(cp.abs(mat), axis=1)
    _, exps = cp.frexp(row_max)
    return cp.where(row_max > 0.0, exps, 0).astype(cp.int32)


def _slice_rows_i8(mat: Any, exp_r: Any) -> tuple[Any, int, int]:
    """Split contiguous FP64 ``mat(rows, cols)`` into ``(8, rows_pad, cols_pad)`` int8."""

    import cupy as cp  # noqa: PLC0415

    rows, cols = int(mat.shape[0]), int(mat.shape[1])
    rows_pad = _pad16(rows)
    cols_pad = _pad16(cols)
    out = cp.empty((_OZAKI_SLICES, rows_pad, cols_pad), dtype=cp.int8)
    kernel = _get_kernel("ozaki_slice_i8")
    block = (32, 8)
    grid = _kernel_grid(cols_pad, rows_pad)
    kernel(
        grid,
        block,
        (
            cp.ascontiguousarray(mat, dtype=cp.float64),
            exp_r,
            out,
            np.int32(rows),
            np.int32(cols),
            np.int32(rows_pad),
            np.int32(cols_pad),
        ),
    )
    return out, rows_pad, cols_pad


def _int8_gemm_tn(
    a_i8: Any,
    b_t_i8: Any,
    c_i32: Any,
    m_pad: int,
    n_pad: int,
    k_pad: int,
    *,
    beta: int,
) -> None:
    """Compute ``c_i32(M, N) = beta * c_i32 + a_i8(M, K) @ b_t_i8(N, K).T`` via INT8 IMMA."""

    import cupy as cp  # noqa: PLC0415
    from cupy.cuda import cublas, runtime  # noqa: PLC0415

    handle = cp.cuda.device.get_cublas_handle()
    alpha_c = ctypes.c_int32(1)
    beta_c = ctypes.c_int32(beta)
    cublas.gemmEx(
        handle,
        cublas.CUBLAS_OP_T,
        cublas.CUBLAS_OP_N,
        n_pad,
        m_pad,
        k_pad,
        ctypes.addressof(alpha_c),
        b_t_i8.data.ptr,
        runtime.CUDA_R_8I,
        k_pad,
        a_i8.data.ptr,
        runtime.CUDA_R_8I,
        k_pad,
        ctypes.addressof(beta_c),
        c_i32.data.ptr,
        _CUDA_R_32I,
        n_pad,
        cublas.CUBLAS_COMPUTE_32I,
        cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )


def gpu_dgemm(
    a_gpu: Any,
    b_gpu: Any,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    out: Any | None = None,
    trans_b: bool = False,
) -> Any:
    """Compute FP64 ``out = beta * out + alpha * (a_gpu @ op(b_gpu))`` on GPU."""

    import cupy as cp  # noqa: PLC0415

    m, k = int(a_gpu.shape[0]), int(a_gpu.shape[1])
    n = int(b_gpu.shape[0]) if trans_b else int(b_gpu.shape[1])
    if out is None:
        out = cp.zeros((m, n), dtype=cp.float64)
    elif beta == 0.0:
        out.fill(0.0)
    elif beta != 1.0:
        out *= beta

    if m == 0 or n == 0 or k == 0 or alpha == 0.0:
        return out

    if not (ozaki_enabled() and min(m, n) >= 64 and k >= 512 and m * n * k >= 128**3):
        b_op = b_gpu.T if trans_b else b_gpu
        if alpha == 1.0 and beta == 0.0:
            cp.matmul(a_gpu, b_op, out=out)
        else:
            out += alpha * cp.matmul(a_gpu, b_op)
        return out

    m_pad = _pad16(m)
    n_pad = _pad16(n)
    blk_acc = cp.empty((m, n), dtype=cp.float64)
    diag_i32 = cp.empty((m_pad, n_pad), dtype=cp.int32)
    acc_kernel = _get_kernel("ozaki_accum_diag")
    res_kernel = _get_kernel("ozaki_rescale_add")
    block = (32, 8)
    grid = _kernel_grid(n, m)

    for k0 in range(0, k, _OZAKI_K_BLOCK):
        k1 = min(k0 + _OZAKI_K_BLOCK, k)
        a_blk = cp.ascontiguousarray(a_gpu[:, k0:k1], dtype=cp.float64)
        b_t_blk = (
            cp.ascontiguousarray(b_gpu[:, k0:k1], dtype=cp.float64)
            if trans_b
            else cp.ascontiguousarray(b_gpu[k0:k1, :].T, dtype=cp.float64)
        )
        exp_a = _row_exponents(a_blk)
        exp_b = _row_exponents(b_t_blk)
        a_slices, _, k_pad = _slice_rows_i8(a_blk, exp_a)
        b_slices, _, _ = _slice_rows_i8(b_t_blk, exp_b)
        del a_blk, b_t_blk

        blk_acc.fill(0.0)
        for s in range(_OZAKI_SLICES - 1, -1, -1):
            for i in range(s + 1):
                j = s - i
                _int8_gemm_tn(
                    a_slices[i],
                    b_slices[j],
                    diag_i32,
                    m_pad,
                    n_pad,
                    k_pad,
                    beta=0 if i == 0 else 1,
                )
            scale = math.ldexp(1.0, -(s + 2) * _OZAKI_BITS)
            acc_kernel(
                grid,
                block,
                (
                    diag_i32,
                    blk_acc,
                    np.int32(m),
                    np.int32(n),
                    np.int32(n_pad),
                    np.float64(scale),
                ),
            )
        res_kernel(
            grid,
            block,
            (
                blk_acc,
                exp_a,
                exp_b,
                out,
                np.int32(m),
                np.int32(n),
                np.float64(alpha),
            ),
        )
        del a_slices, b_slices, exp_a, exp_b

    del blk_acc, diag_i32
    return out


def gpu_dsyrk(
    x_gpu: Any,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    out: Any | None = None,
) -> Any:
    """Compute symmetric ``out = beta * out + alpha * (x_gpu.T @ x_gpu)`` on GPU."""

    import cupy as cp  # noqa: PLC0415
    from cupy.cuda import cublas  # noqa: PLC0415

    rows, dim = int(x_gpu.shape[0]), int(x_gpu.shape[1])
    if out is None:
        out = cp.zeros((dim, dim), dtype=cp.float64)
    elif beta == 0.0:
        out.fill(0.0)
    elif beta != 1.0:
        out *= beta

    if rows == 0 or dim == 0 or alpha == 0.0:
        return out

    if not (ozaki_enabled() and rows >= 64 and dim >= 64):
        x_c = cp.ascontiguousarray(x_gpu, dtype=cp.float64)
        handle = cp.cuda.device.get_cublas_handle()
        alpha_c = ctypes.c_double(alpha)
        beta_c = ctypes.c_double(1.0 if beta != 0.0 else 0.0)
        cublas.dsyrk(
            handle,
            cublas.CUBLAS_FILL_MODE_UPPER,
            cublas.CUBLAS_OP_N,
            dim,
            rows,
            ctypes.addressof(alpha_c),
            x_c.data.ptr,
            dim,
            ctypes.addressof(beta_c),
            out.data.ptr,
            dim,
        )
        mirror = _get_kernel("mirror_lower_to_upper")
        block = (32, 8)
        grid = _kernel_grid(dim, dim)
        mirror(grid, block, (out, np.int32(dim)))
        return out

    dim_pad = _pad16(dim)
    blk_acc = cp.empty((dim, dim), dtype=cp.float64)
    off_i32 = cp.empty((dim_pad, dim_pad), dtype=cp.int32)
    diag_i32 = cp.empty((dim_pad, dim_pad), dtype=cp.int32)
    sym_kernel = _get_kernel("ozaki_accum_sym_diag")
    res_kernel = _get_kernel("ozaki_rescale_add")
    block = (32, 8)
    grid = _kernel_grid(dim, dim)

    for k0 in range(0, rows, _OZAKI_K_BLOCK):
        k1 = min(k0 + _OZAKI_K_BLOCK, rows)
        x_t_blk = cp.ascontiguousarray(x_gpu[k0:k1, :].T, dtype=cp.float64)
        exp_x = _row_exponents(x_t_blk)
        slices, _, k_pad = _slice_rows_i8(x_t_blk, exp_x)
        del x_t_blk

        blk_acc.fill(0.0)
        for s in range(_OZAKI_SLICES - 1, -1, -1):
            off_count = 0
            half_s = s // 2
            for i in range(half_s + 1):
                j = s - i
                if i < j:
                    _int8_gemm_tn(
                        slices[i],
                        slices[j],
                        off_i32,
                        dim_pad,
                        dim_pad,
                        k_pad,
                        beta=0 if off_count == 0 else 1,
                    )
                    off_count += 1
            if off_count == 0:
                off_i32.fill(0)
            has_diag = 1 if (s % 2 == 0) else 0
            if has_diag:
                _int8_gemm_tn(
                    slices[half_s],
                    slices[half_s],
                    diag_i32,
                    dim_pad,
                    dim_pad,
                    k_pad,
                    beta=0,
                )
            scale = math.ldexp(1.0, -(s + 2) * _OZAKI_BITS)
            sym_kernel(
                grid,
                block,
                (
                    off_i32,
                    diag_i32,
                    blk_acc,
                    np.int32(dim),
                    np.int32(dim_pad),
                    np.float64(scale),
                    np.int32(has_diag),
                ),
            )
        res_kernel(
            grid,
            block,
            (
                blk_acc,
                exp_x,
                exp_x,
                out,
                np.int32(dim),
                np.int32(dim),
                np.float64(alpha),
            ),
        )
        del slices, exp_x

    del blk_acc, off_i32, diag_i32
    return out


def _prep_complex_parts(
    mat: Any,
    *,
    trans: bool,
    conj: bool,
) -> tuple[Any, Any]:
    """Return contiguous real/imag float64 parts of ``op(mat)``."""

    import cupy as cp  # noqa: PLC0415

    view = mat.T if trans else mat
    re = cp.ascontiguousarray(view.real, dtype=cp.float64)
    im = cp.ascontiguousarray(-view.imag if conj else view.imag, dtype=cp.float64)
    return re, im


def gpu_zgemm(
    a_gpu: Any,
    b_gpu: Any,
    *,
    out: Any | None = None,
    trans_a: bool = False,
    conj_a: bool = False,
    trans_b: bool = False,
    conj_b: bool = False,
) -> Any:
    """Compute complex128 ``op(a_gpu) @ op(b_gpu)`` using Ozaki INT8 on FP64-throttled GPUs."""

    import cupy as cp  # noqa: PLC0415

    m = int(a_gpu.shape[1] if trans_a else a_gpu.shape[0])
    k = int(a_gpu.shape[0] if trans_a else a_gpu.shape[1])
    n = int(b_gpu.shape[0] if trans_b else b_gpu.shape[1])
    if not (ozaki_enabled() and min(m, n) >= 64 and k >= 512 and m * n * k >= 128**3):
        a_op = a_gpu.T if trans_a else a_gpu
        if conj_a:
            a_op = a_op.conj()
        b_op = b_gpu.T if trans_b else b_gpu
        if conj_b:
            b_op = b_op.conj()
        if out is None:
            return cp.matmul(a_op, b_op)
        cp.matmul(a_op, b_op, out=out)
        return out

    ar, ai = _prep_complex_parts(a_gpu, trans=trans_a, conj=conj_a)
    br, bi = _prep_complex_parts(b_gpu, trans=trans_b, conj=conj_b)
    if out is None:
        out = cp.empty((m, n), dtype=cp.complex128)

    # Check dynamic balance before enabling 3M Karatsuba to preserve 1e-15 accuracy.
    ar_n = float(cp.linalg.norm(ar))
    ai_n = float(cp.linalg.norm(ai))
    br_n = float(cp.linalg.norm(br))
    bi_n = float(cp.linalg.norm(bi))
    ratio_a = ai_n / max(ar_n, 1.0e-300)
    ratio_b = bi_n / max(br_n, 1.0e-300)
    use_3m = 1.0e-3 <= ratio_a <= 1.0e3 and 1.0e-3 <= ratio_b <= 1.0e3

    if use_3m:
        p1 = gpu_dgemm(ar, br)
        p2 = gpu_dgemm(ai, bi)
        ap = ar + ai
        bp = br + bi
        p3 = gpu_dgemm(ap, bp)
        del ap, bp
        out.real = p1 - p2
        out.imag = p3 - p1 - p2
        del p1, p2, p3
    else:
        cr = gpu_dgemm(ar, br)
        gpu_dgemm(ai, bi, alpha=-1.0, beta=1.0, out=cr)
        ci = gpu_dgemm(ar, bi)
        gpu_dgemm(ai, br, alpha=1.0, beta=1.0, out=ci)
        out.real = cr
        out.imag = ci
        del cr, ci

    del ar, ai, br, bi
    return out


def gpu_zsolve_ir(coeff_batch: Any, rhs_batch: Any) -> Any:
    """Solve batched ``coeff_batch[k] @ X[k] = rhs_batch[k]`` via FP32 LU + FP64 IR."""

    import cupy as cp  # noqa: PLC0415
    from cupy.cuda import cublas, cusolver  # noqa: PLC0415

    bsz, dim, nrhs = int(rhs_batch.shape[0]), int(rhs_batch.shape[1]), int(rhs_batch.shape[2])
    if not (ozaki_enabled() and dim >= 128):
        return cp.linalg.solve(coeff_batch, rhs_batch)

    handle = cp.cuda.device.get_cusolver_handle()
    a_work = cp.ascontiguousarray(coeff_batch[0].astype(cp.complex64).T)
    lwork = int(cusolver.cgetrf_bufferSize(handle, dim, dim, a_work.data.ptr, dim))
    work = cp.empty(max(1, lwork), dtype=cp.complex64)
    ipiv = cp.empty(dim, dtype=cp.int32)
    info = cp.empty(1, dtype=cp.int32)
    b_work = cp.empty((nrhs, dim), dtype=cp.complex64)
    sol = cp.empty((bsz, dim, nrhs), dtype=cp.complex128)
    dx = cp.empty((dim, nrhs), dtype=cp.complex128)

    for idx in range(bsz):
        cp.copyto(a_work, coeff_batch[idx].astype(cp.complex64).T)
        cusolver.cgetrf(
            handle, dim, dim, a_work.data.ptr, dim, work.data.ptr, ipiv.data.ptr, info.data.ptr
        )
        if int(info[0]) != 0:
            del a_work, work, ipiv, info, b_work, sol, dx
            return cp.linalg.solve(coeff_batch, rhs_batch)

        cp.copyto(b_work, rhs_batch[idx].astype(cp.complex64).T)
        cusolver.cgetrs(
            handle,
            cublas.CUBLAS_OP_N,
            dim,
            nrhs,
            a_work.data.ptr,
            dim,
            ipiv.data.ptr,
            b_work.data.ptr,
            dim,
            info.data.ptr,
        )
        if int(info[0]) != 0:
            del a_work, work, ipiv, info, b_work, sol, dx
            return cp.linalg.solve(coeff_batch, rhs_batch)

        sol_k = sol[idx]
        sol_k[...] = b_work.T.astype(cp.complex128)
        for step in range(3):
            res_k = rhs_batch[idx] - gpu_zgemm(coeff_batch[idx], sol_k)
            cp.copyto(b_work, res_k.astype(cp.complex64).T)
            cusolver.cgetrs(
                handle,
                cublas.CUBLAS_OP_N,
                dim,
                nrhs,
                a_work.data.ptr,
                dim,
                ipiv.data.ptr,
                b_work.data.ptr,
                dim,
                info.data.ptr,
            )
            dx[...] = b_work.T.astype(cp.complex128)
            sol_k += dx
            if step >= 1:
                rel = float(cp.linalg.norm(dx)) / max(float(cp.linalg.norm(sol_k)), 1.0e-300)
                if rel <= 1.0e-12:
                    break
                if step == 2 and rel > 1.0e-10:
                    sol_k[...] = cp.linalg.solve(coeff_batch[idx], rhs_batch[idx])
            del res_k

    del a_work, work, ipiv, info, b_work, dx
    return sol
