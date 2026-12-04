"""Skinny (small-M) block-FP8 GEMM, split-K, deterministic two-pass reduce.

C[M, N] = sum_kb (A_q[:, kb] @ B_q[:, kb].T) * As[:, kb] * Bs[n // 128, kb]
A: [M, K] fp8 e4m3 (dynamic per-token-group-128), As: [M, K/128] fp32 (any strides)
B: [N, K] fp8 e4m3 (128x128 blocks), Bs: [ceil(N/128), K/128] fp32
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_fp8_block_kernel(
    A, B, C, P, As, Bs,
    M, N, KB,
    stride_am, stride_bn, stride_cm,
    stride_asm, stride_ask, stride_bsn, stride_bsk,
    KB_PER_SPLIT,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, SWAP: tl.constexpr, A_BF16: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    kb0 = pid_k * KB_PER_SPLIT
    kb1 = tl.minimum(kb0 + KB_PER_SPLIT, KB)
    a_ptrs = A + offs_m[:, None] * stride_am + (kb0 * BLOCK_K + offs_k)[None, :]
    b_ptrs = B + offs_n[:, None] * stride_bn + (kb0 * BLOCK_K + offs_k)[None, :]
    as_ptrs = As + offs_m * stride_asm + kb0 * stride_ask
    bs_ptrs = Bs + (offs_n // BLOCK_K) * stride_bsn + kb0 * stride_bsk
    if SWAP:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(kb0, kb1):
        if A_BF16:  # fused dynamic per-token-group-128 quant of the BF16 input
            x = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10)
            # bit-exact with vLLM's per_token_group_quant_8bit kernel:
            # scale = amax / 448 and q = x * (1 / scale), both IEEE-rounded
            a_s = tl.math.div_rn(amax, 448.0)
            a = tl.clamp(x * tl.math.div_rn(1.0, a_s)[:, None], -448.0, 448.0).to(tl.float8e4nv)
        else:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            a_s = tl.load(as_ptrs, mask=mask_m, other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
        b_s = tl.load(bs_ptrs, mask=mask_n, other=0.0)
        if SWAP:
            acc += tl.dot(b, tl.trans(a)) * a_s[None, :] * b_s[:, None]
        else:
            acc += tl.dot(a, tl.trans(b)) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
        as_ptrs += stride_ask
        bs_ptrs += stride_bsk
    if SWAP:
        acc = tl.trans(acc)
    mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :], acc.to(C.dtype.element_ty), mask=mask)
    else:
        tl.store(P + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc, mask=mask)


@triton.jit
def _splitk_reduce_kernel(P, C, M, N, stride_cm, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.load(P + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(P + s * M * N + offs, mask=mask, other=0.0)
    m = offs // N
    n = offs % N
    tl.store(C + m * stride_cm + n, acc.to(C.dtype.element_ty), mask=mask)


def skinny_fp8_block_mm(A, B, As, Bs, out_dtype=torch.bfloat16, block_n=32, split_k=1,
                        num_warps=4, num_stages=4, swap=False, workspace=None):
    """A fp8 with scales As, or A bf16 with As=None (quantized in the kernel)."""
    a_bf16 = As is None
    if a_bf16:
        As = A
    M, K = A.shape
    N = B.shape[0]
    assert K % 128 == 0 and M <= 32
    KB = K // 128
    kbs = triton.cdiv(KB, split_k)
    split_k = triton.cdiv(KB, kbs)
    C = torch.empty((M, N), dtype=out_dtype, device=A.device)
    P = C
    if split_k > 1:
        P = workspace if workspace is not None else torch.empty((split_k, M, N), dtype=torch.float32, device=A.device)
    grid = (triton.cdiv(N, block_n), split_k)
    _skinny_fp8_block_kernel[grid](
        A, B, C, P, As, Bs, M, N, KB,
        A.stride(0), B.stride(0), C.stride(0),
        As.stride(0), As.stride(1), Bs.stride(0), Bs.stride(1),
        kbs,
        BLOCK_M=16 if M <= 16 else 32, BLOCK_N=block_n, BLOCK_K=128, SPLIT_K=split_k, SWAP=swap, A_BF16=a_bf16,
        num_warps=num_warps, num_stages=num_stages,
    )
    if split_k > 1:
        BLOCK = 1024
        _splitk_reduce_kernel[(triton.cdiv(M * N, BLOCK),)](P, C, M, N, C.stride(0), SPLIT_K=split_k, BLOCK=BLOCK)
    return C
