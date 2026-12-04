"""Shared pieces of the Qwen4-35B-A3B-FP8 routed-expert A/B on Thor (sm_110).

Shapes are the checkpoint's: 256 experts, top-8, hidden 2048, moe_intermediate 512,
FP8 e4m3 weights with 128x128 block scales (`weight_scale_inv`), dynamic activations.
vLLM names: w13 = [E, 2*I, H] (gate rows then up rows), w2 = [E, H, I]; the tuned
config file key is E=256,N=512 (N = w2.shape[2]).

Timing is cold-L2 on purpose: every captured call reads a different weight copy
(COPIES copies, cycled) with its own random routing, as consecutive decoder layers
do in the served model. All runs are CUDA-graph replays (eager only as a fallback).
"""

import json
import os
import time

import torch

E, H, I, TOPK, BLK = 256, 2048, 512, 8, 128
FP8 = torch.float8_e4m3fn
DTYPE_STR = "fp8_w8a8"
BLOCK_SHAPE = [BLK, BLK]
PEAK_GBPS = 270.0
EXPERT_BYTES = 2 * I * H + H * I  # fp8 weight bytes per expert (w13 + w2)
SCALE_BYTES = 4 * ((2 * I // BLK) * (H // BLK) + (H // BLK) * (I // BLK))


def dev():
    return torch.device("cuda", torch.cuda.current_device())


def make_base_weights(seed: int = 0):
    """One random block-FP8 expert set in checkpoint layout (fp8 values, fp32 block scales)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.empty(E, 2 * I, H, dtype=FP8, device="cuda")
    w2 = torch.empty(E, H, I, dtype=FP8, device="cuda")
    for e0 in range(0, E, 32):  # chunked: bounded temporaries
        w13[e0:e0 + 32] = (torch.randn(32, 2 * I, H, generator=g, device="cuda") * 64).to(FP8)
        w2[e0:e0 + 32] = (torch.randn(32, H, I, generator=g, device="cuda") * 64).to(FP8)
    # Real checkpoints: scale ~ amax/448 of weights ~1e-2 -> ~1e-4..1e-3.
    s13 = torch.rand(E, 2 * I // BLK, H // BLK, generator=g, device="cuda") * 2e-4 + 1e-4
    s2 = torch.rand(E, H // BLK, I // BLK, generator=g, device="cuda") * 2e-4 + 1e-4
    return w13, s13, w2, s2


def make_routing(m: int, n: int, seed: int = 1):
    """n independent (topk_weights fp32 [m,8], topk_ids int32 [m,8]) draws, distinct experts per token."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for _ in range(n):
        ids = torch.rand(m, E, generator=g, device="cuda").topk(TOPK, dim=1).indices.to(torch.int32)
        w = torch.softmax(torch.randn(m, TOPK, generator=g, device="cuda"), dim=-1).float()
        out.append((w.contiguous(), ids.contiguous()))
    return out


def bytes_read(ids: torch.Tensor) -> int:
    n = int(ids.unique().numel())
    return n * (EXPERT_BYTES + SCALE_BYTES)


def dequant_block(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    return (w.float().view(n // BLK, BLK, k // BLK, BLK) * s[:, None, :, None]).view(n, k)


def reference(x, w13, s13, w2, s2, topk_w, topk_ids):
    """fp32 MoE (bf16 input, dequantized block-FP8 weights, SiLU-and-mul)."""
    out = torch.zeros(x.shape[0], H, device=x.device, dtype=torch.float32)
    xf = x.float()
    for t in range(x.shape[0]):
        for j in range(TOPK):
            e = int(topk_ids[t, j])
            h = dequant_block(w13[e], s13[e]) @ xf[t]
            a = torch.nn.functional.silu(h[:I]) * h[I:]
            out[t] += topk_w[t, j] * (dequant_block(w2[e], s2[e]) @ a)
    return out


def rel_err(y, ref) -> float:
    return float((y.float() - ref).norm() / ref.norm().clamp_min(1e-30))


def time_calls(calls, iters: int, warm: int = 2):
    """us per call: all `calls` captured back to back in one CUDA graph, replayed `iters` times.
    Falls back to eager timing (reported as such) if capture fails."""
    for c in calls:
        c()
    torch.cuda.synchronize()
    mode = "graph"
    try:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in calls:
                c()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for c in calls:
                c()
        run = graph.replay
    except Exception as e:  # noqa: BLE001
        print(f"    graph capture failed ({type(e).__name__}: {str(e)[:120]}); eager timing")
        torch.cuda.synchronize()
        mode = "eager"
        graph = None

        def run():
            for c in calls:
                c()

    for _ in range(warm):
        run()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        run()
    b.record()
    b.synchronize()
    us = a.elapsed_time(b) * 1000.0 / (iters * len(calls))
    del graph
    return us, mode


def thor_config_filename() -> str:
    """The exact name vLLM's get_moe_configs() looks up on this device."""
    from vllm.model_executor.layers.fused_moe.fused_moe import get_config_file_name

    return get_config_file_name(E, I, DTYPE_STR, BLOCK_SHAPE)


def load_config_table(path: str) -> dict[int, dict]:
    with open(path) as f:
        d = json.load(f)
    d.pop("triton_version", None)
    return {int(k): v for k, v in d.items()}


def closest(table: dict[int, dict], m: int) -> dict:
    return dict(table[min(table, key=lambda k: abs(k - m))])


def stamp() -> str:
    return time.strftime("%H:%M:%S")


def env_summary() -> str:
    import triton

    p = torch.cuda.get_device_properties(0)
    return (f"{torch.cuda.get_device_name(0)} cc{p.major}.{p.minor} SMs={p.multi_processor_count} "
            f"torch {torch.__version__} triton {triton.__version__} "
            f"VLLM_TUNED_CONFIG_FOLDER={os.environ.get('VLLM_TUNED_CONFIG_FOLDER')}")
