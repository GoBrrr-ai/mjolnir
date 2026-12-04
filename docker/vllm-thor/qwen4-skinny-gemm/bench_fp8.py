"""Block-FP8 skinny GEMM alternatives vs the CUTLASS blockwise kernel (Thor).

usage: python bench_fp8.py [--time] [--shapes hc_down,sh_gu,sh_down] [--ms 1,2,4,8,16]
Without --time: correctness only (small memory). With --time: CUDA-graph timing
over enough weight copies to stream from DRAM.
"""
import argparse
import itertools
import sys

import torch

sys.path.insert(0, "/k")
from skinny_kernel import skinny_fp8_block_mm  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.utils.fp8_utils import (  # noqa: E402
    per_token_group_quant_fp8,
    w8a8_triton_block_scaled_mm,
)

SHAPES = {  # name: (N, K, calls per step at c1)
    "hc_down": (272, 8192, 81),
    "mix_down": (256, 8192, 1),
    "sh_gu": (1024, 2048, 40),
    "sh_down": (2048, 512, 40),
    "gdn_out": (2048, 4096, 30),
}
FP8 = torch.float8_e4m3fn
BW = 236e9


def quant_w(w):
    N, K = w.shape
    nb, kb = -(-N // 128), K // 128
    wp = torch.zeros(nb * 128, K, dtype=torch.float32, device=w.device)
    wp[:N] = w.float()
    blk = wp.view(nb, 128, kb, 128)
    s = blk.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (blk / s[:, None, :, None]).to(FP8).view(nb * 128, K)[:N].contiguous()
    return q, s.contiguous()


def cutlass(xq, xs, wq, ws):
    return ops.cutlass_scaled_mm(xq, wq.T, out_dtype=torch.bfloat16, scale_a=xs, scale_b=ws.T)


def triton_vllm(cfg):
    import vllm.model_executor.layers.quantization.utils.fp8_utils as fu

    def f(xq, xs, wq, ws):
        fu.get_w8a8_block_fp8_configs.cache_clear()
        orig = fu.get_w8a8_block_fp8_configs
        fu.get_w8a8_block_fp8_configs = lambda *a: {1: cfg}
        try:
            return w8a8_triton_block_scaled_mm(xq, wq, xs, ws, [128, 128], torch.bfloat16)
        finally:
            fu.get_w8a8_block_fp8_configs = orig
    return f


def skinny(**kw):
    return lambda xq, xs, wq, ws: skinny_fp8_block_mm(xq, wq, xs, ws, **kw)


def skinny_fused(**kw):
    return lambda xq, xs, wq, ws, x=None: skinny_fp8_block_mm(X_BF16[0], wq, None, ws, **kw)


X_BF16 = [None]


def cutlass_q(xq, xs, wq, ws):
    q, sc = per_token_group_quant_fp8(X_BF16[0], 128, column_major_scales=True)
    return ops.cutlass_scaled_mm(q, wq.T, out_dtype=torch.bfloat16, scale_a=sc, scale_b=ws.T)


def candidates(N, K):
    c = {"cutlass": cutlass, "cutlass+quant": cutlass_q}
    for bn, st in itertools.product((16, 32), (4,)):
        c[f"tv_bn{bn}_s{st}"] = triton_vllm(dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=128,
                                                  GROUP_SIZE_M=1, num_warps=4, num_stages=st))
    for bn, sk, st, w in itertools.product((16, 32, 64), (1, 2, 4, 8, 16), (3, 5), (4,)):
        if sk <= K // 128:
            c[f"fq_bn{bn}_k{sk}_s{st}_w{w}"] = skinny_fused(block_n=bn, split_k=sk, num_stages=st, num_warps=w)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--shapes", default="hc_down,sh_gu,sh_down")
    ap.add_argument("--ms", default="1,2,4,8,16")
    ap.add_argument("--only", default="")
    ap.add_argument("--bytes", type=float, default=160e6, help="weight bytes streamed per timing pass")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    for name in args.shapes.split(","):
        N, K, calls = SHAPES[name]
        floor_us = (N * K + (-(-N // 128)) * (K // 128) * 4) / BW * 1e6
        copies = max(1, int(args.bytes // (N * K))) if args.time else 1
        ws_list = [quant_w(torch.randn(N, K, device=dev) * 0.02) for _ in range(copies)]
        cands = candidates(N, K)
        if args.only:
            cands = {k: v for k, v in cands.items() if k == "cutlass" or any(o in k for o in args.only.split(","))}
        for M in map(int, args.ms.split(",")):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            xq, xs = per_token_group_quant_fp8(x, 128, column_major_scales=True)
            X_BF16[0] = x
            ref = cutlass(xq, xs, *ws_list[0]).float()
            res = []
            for cname, f in cands.items():
                try:
                    out = f(xq, xs, *ws_list[0]).float()
                except Exception as e:  # noqa: BLE001
                    print(f"{name} M={M} {cname}: FAIL {type(e).__name__}: {str(e)[:120]}")
                    continue
                d = (out - ref).abs()
                eq = (out == ref).float().mean().item()
                rel = (d.max() / ref.abs().max()).item()
                t = float("nan")
                if args.time:
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    s = torch.cuda.Stream()
                    with torch.cuda.stream(s):
                        for wq, wsc in ws_list:
                            f(xq, xs, wq, wsc)
                        torch.cuda.synchronize()
                        with torch.cuda.graph(g, stream=s):
                            for wq, wsc in ws_list:
                                f(xq, xs, wq, wsc)
                    for _ in range(3):
                        g.replay()
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    reps = 10
                    e0.record()
                    for _ in range(reps):
                        g.replay()
                    e1.record()
                    torch.cuda.synchronize()
                    t = e0.elapsed_time(e1) * 1000 / reps / len(ws_list)
                    del g
                res.append((t, cname, eq, rel))
            res.sort(key=lambda r: (r[0] if r[0] == r[0] else 0, r[1]))
            cut = next((r[0] for r in res if r[1] == "cutlass"), float("nan"))
            print(f"== {name} N={N} K={K} M={M} floor {floor_us:.1f} us  cutlass {cut:.1f} us  copies {len(ws_list)}")
            for t, cname, eq, rel in res[: (12 if args.time else len(res))]:
                print(f"   {cname:24s} {t:7.2f} us  bitwise-eq {eq*100:6.2f}%  max|d|/max|ref| {rel:.2e}")
            if not args.time:
                worst = max(res, key=lambda r: r[3])
                print(f"   worst rel diff {worst[1]} {worst[3]:.2e}; min bitwise {min(r[2] for r in res)*100:.1f}%")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
