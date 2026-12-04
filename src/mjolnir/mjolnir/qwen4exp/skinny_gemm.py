"""[skinny-gemm] QWEN4EXP_SKINNY_GEMM: decode-size kernels for the online 8-bit
HC and shared-expert GEMMs. Kernel choice only: the same FP8 weights and the
same FP8 activations, so the output equals the stock kernels' up to the fp32
accumulation order (bit-identical in the Thor checks, rare 1-ulp BF16 flips).

Off by default. ``QWEN4EXP_SKINNY_GEMM`` takes a comma list of kinds (``1`` =
``hc_down,hc_up``):

``hc_down``  the target's HC down(+inject) projections (fp8_per_block,
             N=272 x K=8192 on Qwen4-35B-A3B). vLLM's CUTLASS blockwise kernel
             tiles N by 128, so it runs 3 CTAs on Thor's 20 SMs at decode M
             (19.8 us vs a 9.4 us byte floor). For M <= 32 they run a Triton
             split-K kernel that also quantizes the BF16 input itself
             (bit-exact with vLLM's per_token_group_quant_8bit: scale =
             amax / 448, q = x * (1 / scale), both IEEE-rounded), which drops
             the separate quant launch. Larger M keeps CUTLASS.
``hc_up``    the target's HC up projections (mxfp8, N=8192 x K=256). For
             M <= 8 they run FlashInfer's CuTe-DSL low-latency block-scaled
             GEMM (tile 128x8, ``mm_mxfp8(backend="cutedsl_low_latency")``,
             gated to sm_100/103/107 upstream; validated on sm_110) with the
             pinned tactic below, bit-identical to the CUTLASS MXFP8 tactics.
             Larger M keeps FlashInferCutlassMxfp8LinearKernel (and
             MJOLNIR_MXFP8_TACTIC).
``shared``   the target's shared-expert gate_up / down (fp8_per_block), like
             ``hc_down``. They run on the aux stream next to the routed
             experts, so the step gain is smaller than their kernel time.

The kernels are swapped per layer after the model is built
(``install_skinny_gemms``, called from ``hc_fp8.log_hc_fp8``); weight loading
and processing are the stock kernels' (subclasses).
"""

import os
import re

import torch

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)  # under vLLM's handler, like vllm.mjolnir

ENV = "QWEN4EXP_SKINNY_GEMM"
KINDS = ("hc_down", "hc_up", "shared")
DEFAULT_KINDS = ("hc_down", "hc_up")

# Layer names per kind, relative to any root (the hook walks Qwen4ExpModel, so
# "layers.7.mlp.shared_expert.down_proj"); never the drafter ("mtp.").
_NOT_MTP = r"^(?!(.*\.)?mtp\.)(.*\.)?"
_KIND_RE = {
    "hc_down": re.compile(
        _NOT_MTP + r"(layers\.\d+\.(attn|mlp)_hyper_connection\.input_mix_weight_down_block_inject"
        r"|hyper_connection_mixer\.input_mix_weight_down)$"
    ),
    "hc_up": re.compile(
        _NOT_MTP + r"(layers\.\d+\.(attn|mlp)_hyper_connection|hyper_connection_mixer)\.input_mix_weight_up$"
    ),
    "shared": re.compile(_NOT_MTP + r"layers\.\d+\.mlp\.shared_expert\.(gate_up_proj|down_proj)$"),
}

# Split-K Triton block-FP8 kernel: per (N, K), ascending (max_m, block_n,
# split_k, num_stages, num_warps); M above the last max_m keeps CUTLASS.
# Tuned on Thor (sm_110, 20 SMs), weights streamed from DRAM.
SKINNY_MAX_M = 32
FP8_TABLE: dict[tuple[int, int], tuple[tuple[int, int, int, int, int], ...]] = {
    # HC down(+inject): 12.8 us (quant included) vs CUTLASS 19.4 + quant 2.9 at M=4..8
    (272, 8192): ((1, 64, 4, 3, 4), (32, 64, 8, 3, 4)),
    (256, 8192): ((1, 64, 4, 3, 4), (32, 64, 8, 3, 4)),  # final mixer down
    # shared expert gate_up / down
    (1024, 2048): ((1, 64, 1, 5, 4), (2, 32, 1, 3, 4), (8, 64, 2, 3, 4), (16, 64, 8, 3, 4), (32, 64, 2, 3, 4)),
    (2048, 512): ((2, 32, 1, 3, 4), (32, 64, 1, 3, 4)),
}

# CuTe-DSL low-latency MXFP8 tactic (cta_k, ab_stages, sfb_tmem_stages, split_k)
# per (N, K), for M <= LL_MAX_M (the kernel's tile width).
LL_MAX_M = 8
MXFP8_LL_TACTIC: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (8192, 256): (256, 1, 1, 1),  # HC up: 9.1 us vs CUTLASS tactic 8 12.0 us at M=2..8
}


def skinny_kinds() -> tuple[str, ...]:
    """The kinds QWEN4EXP_SKINNY_GEMM selects ("" / "0" = none, "1" = default)."""
    raw = os.environ.get(ENV, "").strip()
    if raw in ("", "0"):
        return ()
    if raw == "1":
        return DEFAULT_KINDS
    kinds = tuple(k.strip() for k in raw.split(",") if k.strip())
    unknown = sorted(set(kinds) - set(KINDS))
    if unknown:
        raise ValueError(f"{ENV} has unknown kinds {unknown}; valid: 1 or a comma list of {', '.join(KINDS)}")
    return kinds


def layer_kind(name: str, kinds: tuple[str, ...]) -> str | None:
    return next((k for k in kinds if _KIND_RE[k].match(name)), None)


def fp8_config(n: int, k: int, m: int) -> tuple[int, int, int, int] | None:
    """(block_n, split_k, num_stages, num_warps) for an M x K @ K x N call, or
    None to keep CUTLASS."""
    for max_m, block_n, split_k, num_stages, num_warps in FP8_TABLE.get((n, k), ()):
        if m <= max_m:
            return block_n, split_k, num_stages, num_warps
    return None


def split_k_blocks(k: int, split_k: int) -> tuple[int, int]:
    """(K blocks per split, effective split count) for 128-wide K blocks."""
    kb = k // 128
    per = -(-kb // split_k)
    return per, -(-kb // per)


# --------------------------------------------------------------------------
# GPU side (runs inside the vLLM image)
# --------------------------------------------------------------------------

from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (  # noqa: E402
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (  # noqa: E402
    CutlassFp8BlockScaledMMKernel,
)
from vllm.triton_utils import tl, triton  # noqa: E402


@triton.jit
def _skinny_fp8_block_kernel(
    X,  # [M, K] bf16, quantized here per 128-group
    W,  # [N, K] fp8 e4m3, 128x128 blocks
    WS,  # [ceil(N/128), K/128] fp32
    C,  # [M, N] out (split_k == 1)
    P,  # [split_k, M, N] fp32 partials (split_k > 1)
    M,
    N,
    KB,
    stride_xm,
    stride_wn,
    stride_cm,
    stride_wsn,
    stride_wsk,
    KB_PER_SPLIT,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    BLOCK_K: tl.constexpr = 128
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    kb0 = pid_k * KB_PER_SPLIT
    kb1 = tl.minimum(kb0 + KB_PER_SPLIT, KB)
    x_ptrs = X + offs_m[:, None] * stride_xm + (kb0 * BLOCK_K + offs_k)[None, :]
    w_ptrs = W + offs_n[:, None] * stride_wn + (kb0 * BLOCK_K + offs_k)[None, :]
    ws_ptrs = WS + (offs_n // BLOCK_K) * stride_wsn + kb0 * stride_wsk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(kb0, kb1):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        # Bit-exact with vLLM's per_token_group_quant_8bit (eps 1e-10, e4m3 max
        # 448): scale = amax / 448 and q = x * (1 / scale), IEEE-rounded.
        x_s = tl.math.div_rn(tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10), 448.0)
        xq = tl.clamp(x * tl.math.div_rn(1.0, x_s)[:, None], -448.0, 448.0).to(tl.float8e4nv)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        w_s = tl.load(ws_ptrs, mask=mask_n, other=0.0)
        acc += tl.dot(xq, tl.trans(w)) * x_s[:, None] * w_s[None, :]
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        ws_ptrs += stride_wsk
    mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(C + offs_m[:, None] * stride_cm + offs_n[None, :], acc.to(C.dtype.element_ty), mask=mask)
    else:
        tl.store(P + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc, mask=mask)


@triton.jit
def _split_k_sum_kernel(P, C, M, N, stride_cm, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    # Fixed summation order: deterministic, no atomics.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.load(P + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(P + s * M * N + offs, mask=mask, other=0.0)
    tl.store(C + (offs // N) * stride_cm + offs % N, acc.to(C.dtype.element_ty), mask=mask)


def skinny_fp8_block_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_n: int,
    split_k: int,
    num_stages: int,
    num_warps: int,
) -> torch.Tensor:
    """x [M <= 32, K] BF16 (quantized in the kernel) @ weight [N, K].T -> BF16."""
    m, k = x.shape
    n = weight.shape[0]
    per, split_k = split_k_blocks(k, split_k)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    partials = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device) if split_k > 1 else out
    _skinny_fp8_block_kernel[(triton.cdiv(n, block_n), split_k)](
        x,
        weight,
        weight_scale,
        out,
        partials,
        m,
        n,
        k // 128,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        weight_scale.stride(0),
        weight_scale.stride(1),
        per,
        BLOCK_M=16 if m <= 16 else 32,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_stages=num_stages,
        num_warps=num_warps,
    )
    if split_k > 1:
        _split_k_sum_kernel[(triton.cdiv(m * n, 1024),)](
            partials, out, m, n, out.stride(0), SPLIT_K=split_k, BLOCK=1024
        )
    return out


def _skinny_fp8_block_mm_fake(x, weight, weight_scale, block_n, split_k, num_stages, num_warps):
    return x.new_empty((x.shape[0], weight.shape[0]))


class SkinnyFp8BlockScaledMMKernel(CutlassFp8BlockScaledMMKernel):
    """CUTLASS blockwise FP8 with a split-K Triton kernel (fused input quant)
    for the decode M in FP8_TABLE."""

    def apply_weights(self, layer, x, bias=None, **kwargs):
        k = x.shape[-1]
        m = x.numel() // k
        params = self._get_layer_params(layer)
        cfg = fp8_config(params.weight.shape[0], k, m)
        if cfg is None or bias is not None or x.dtype != torch.bfloat16 or x.stride(-1) != 1:
            return super().apply_weights(layer, x, bias, **kwargs)
        out = torch.ops.vllm.mjolnir_skinny_fp8_block_mm(x.reshape(m, k), params.weight, params.block_scale, *cfg)
        return out.view(*x.shape[:-1], params.weight.shape[0])


_ll_runner = None


def _mxfp8_ll_mm(xq: torch.Tensor, weight: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """FlashInfer's CuTe-DSL low-latency MXFP8 GEMM (M <= 8) with the pinned
    tactic; weight [N, K] e4m3, both scales swizzled 128x4 e8m0."""
    global _ll_runner
    from flashinfer.gemm.gemm_base import (
        DEFAULT_WORKSPACE_SIZE,
        _cutedsl_low_latency_blockscaled_gemm_runner,
        _get_stream_cache_buf,
    )

    if _ll_runner is None:
        # sm_version only gates the tactic list (sm_100/103/107 upstream); the
        # kernel itself compiles for the running device.
        _ll_runner = _cutedsl_low_latency_blockscaled_gemm_runner(100, True)
    n, k = weight.shape
    out = torch.empty((xq.shape[0], n), dtype=torch.bfloat16, device=xq.device)
    workspace = _get_stream_cache_buf("mm_mxfp8_workspace", DEFAULT_WORKSPACE_SIZE, xq.device)
    _ll_runner.forward([xq, weight.t(), xs, ws, torch.bfloat16, out, workspace], tactic=MXFP8_LL_TACTIC[(n, k)])
    return out


def _mxfp8_ll_mm_fake(xq, weight, xs, ws):
    return torch.empty((xq.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=xq.device)


class SkinnyMxfp8LinearKernel(FlashInferCutlassMxfp8LinearKernel):
    """FlashInfer CUTLASS MXFP8 with the CuTe-DSL low-latency kernel for M <= 8."""

    def apply_weights(self, layer, x, bias=None):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

        weight = layer.weight
        n, k = weight.shape
        if (
            not isinstance(x, torch.Tensor)
            or bias is not None
            or x.numel() // k > LL_MAX_M
            or n != layer.output_size_per_partition
            or (n, k) not in MXFP8_LL_TACTIC
        ):
            return super().apply_weights(layer, x, bias)
        xq, xs = mxfp8_e4m3_quantize(x.reshape(-1, k), is_sf_swizzled_layout=True)
        out = torch.ops.vllm.mjolnir_mxfp8_ll_mm(xq, weight, xs, layer.weight_scale)
        return out.view(*x.shape[:-1], n)


_registered = False


def _register_ops() -> None:
    global _registered
    if _registered:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op("mjolnir_skinny_fp8_block_mm", skinny_fp8_block_mm, fake_impl=_skinny_fp8_block_mm_fake)
    direct_register_custom_op("mjolnir_mxfp8_ll_mm", _mxfp8_ll_mm, fake_impl=_mxfp8_ll_mm_fake)
    _registered = True


_SWAPS = (
    ("fp8_linear", CutlassFp8BlockScaledMMKernel, SkinnyFp8BlockScaledMMKernel),
    ("kernel", FlashInferCutlassMxfp8LinearKernel, SkinnyMxfp8LinearKernel),
)


def install_skinny_gemms(model: torch.nn.Module) -> dict[str, int]:
    """Swap the stock kernel of each selected layer for its skinny subclass
    (before weight loading; the weight processing is inherited). Returns the
    swapped count per kind and logs one line."""
    kinds = skinny_kinds()
    if not kinds:
        return {}
    _register_ops()
    counts: dict[str, int] = {}
    for name, module in model.named_modules():
        kind = layer_kind(name, kinds)
        quant_method = getattr(module, "quant_method", None)
        if kind is None or quant_method is None:
            continue
        for attr, stock, skinny in _SWAPS:
            kernel = getattr(quant_method, attr, None)
            if type(kernel) is stock:
                setattr(quant_method, attr, skinny(kernel.config))
                counts[kind] = counts.get(kind, 0) + 1
    logger.info(
        "[skinny-gemm] %s: %s (block-FP8 split-K Triton for M <= %d, MXFP8 CuTe-DSL low-latency for M <= %d)",
        ENV,
        ", ".join(f"{k} {counts.get(k, 0)}" for k in kinds),
        SKINNY_MAX_M,
        LL_MAX_M,
    )
    return counts
