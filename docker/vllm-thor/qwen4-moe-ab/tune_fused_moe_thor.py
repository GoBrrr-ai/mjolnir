"""Tune vLLM's Triton fused_moe for Qwen4-35B-A3B-FP8 routed experts on Thor.

Writes the file vLLM's get_moe_configs() loads on this device,
  E=256,N=512,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json
(one table for both GEMMs: TritonExperts uses the same config for w13 and w2;
the optional `_down.json` is read only by the Hopper sorted-A TMA path).

Why not benchmarks/kernels/benchmark_moe.py: it needs ray and a model config it
knows (Qwen4MoeForConditionalGeneration is not in its list); its search space lets
BLOCK_SIZE_K=256 through for 128x128 blocks, but the kernel loads ONE block scale
per K tile (fused_moe.py: offs_ks = k_start // group_k), so K tiles wider than the
quant block are numerically wrong. Here BLOCK_SIZE_K is limited to {64, 128}, every
winner is checked against vLLM's default config output, and the timing is cold-L2
(rotating weight copies + routing), which is how decode reads the experts.

Run inside the Mjolnir qwen4 image with the GPU (see run_moe_ab.sh):
  python3 tune_fused_moe_thor.py --out /out/tuned [--batch-sizes 1 2 4 8 16 32 64] [--prefill] [--quick]
"""

import argparse
import itertools
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_ab_common import (  # noqa: E402
    BLOCK_SHAPE, DTYPE_STR, E, FP8, H, I, PEAK_GBPS, TOPK, bytes_read, env_summary,
    make_base_weights, make_routing, rel_err, stamp, thor_config_filename, time_calls,
)

DECODE = [1, 2, 4, 8, 16, 32, 64]
PREFILL = [128, 256, 512, 1024, 2048, 4096, 8192]


def search_space(m: int, quick: bool) -> list[dict]:
    if m <= 16:
        r = dict(BM=[16], GM=[1], BN=[32, 64, 128, 256], BK=[64, 128], W=[2, 4, 8], S=[2, 3, 4, 5, 6])
        if quick:
            r = dict(BM=[16], GM=[1], BN=[64, 128], BK=[128], W=[4], S=[3, 4, 5])
    elif m <= 64:
        r = dict(BM=[16, 32, 64], GM=[1, 16], BN=[32, 64, 128], BK=[64, 128], W=[4, 8], S=[2, 3, 4, 5])
        if quick:
            r = dict(BM=[16, 32], GM=[1], BN=[64, 128], BK=[128], W=[4], S=[3, 4])
    else:
        r = dict(BM=[32, 64, 128], GM=[1, 16, 32], BN=[64, 128, 256], BK=[64, 128], W=[4, 8], S=[2, 3, 4])
        if quick:
            r = dict(BM=[64, 128], GM=[16], BN=[128], BK=[128], W=[4, 8], S=[3])
    out = []
    for bm, gm, bn, bk, w, s in itertools.product(r["BM"], r["GM"], r["BN"], r["BK"], r["W"], r["S"]):
        out.append({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": gm, "num_warps": w, "num_stages": s})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output dir (NOT the live kernels-cache)")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    ap.add_argument("--prefill", action="store_true", help=f"also tune {PREFILL}")
    ap.add_argument("--quick", action="store_true", help="small search space (minutes)")
    ap.add_argument("--copies", type=int, default=4, help="weight copies cycled (cold L2)")
    ap.add_argument("--calls", type=int, default=8, help="captured calls per graph")
    ap.add_argument("--screen-iters", type=int, default=5)
    ap.add_argument("--final-iters", type=int, default=30)
    ap.add_argument("--top", type=int, default=5, help="configs re-measured with --final-iters")
    ap.add_argument("--max-err", type=float, default=2e-3,
                    help="max rel. diff of a winner's output vs the default config's")
    args = ap.parse_args()

    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, get_default_config
    from vllm.triton_utils import triton

    sizes = args.batch_sizes or (DECODE + (PREFILL if args.prefill else []))
    os.makedirs(args.out, exist_ok=True)
    fname = thor_config_filename()
    path = os.path.join(args.out, fname)
    print(f"[{stamp()}] {env_summary()}")
    print(f"[{stamp()}] target file: {fname}  sizes={sizes}")
    if "NVIDIA_Thor" not in fname:
        print(f"WARNING: device name is not NVIDIA_Thor ({fname}); the file will not match Thor")

    base = make_base_weights()
    w13, s13, w2, s2 = base
    copies = [(w13, s13, w2, s2)] + [tuple(t.clone() for t in base) for _ in range(args.copies - 1)]
    qcs = [FusedMoEQuantConfig.make(quant_dtype=FP8, w1_scale=c[1], w2_scale=c[3],
                                    block_shape=BLOCK_SHAPE) for c in copies]

    results: dict[int, dict] = {}
    log = open(os.path.join(args.out, "tune_log.jsonl"), "a")
    for m in sizes:
        x = (torch.randn(m, H, device="cuda") * 0.5).to(torch.bfloat16)
        routing = make_routing(m, args.calls, seed=100 + m)

        def calls_for(cfg):
            cs = []
            for i, (tw, ti) in enumerate(routing):
                c, q = copies[i % len(copies)], qcs[i % len(copies)]

                def call(tw=tw, ti=ti, c=c, q=q, cfg=cfg):
                    with override_config(cfg):
                        return fused_experts(x, c[0], c[2], tw, ti, quant_config=q)
                cs.append(call)
            return cs

        def measure(cfg, iters):
            return time_calls(calls_for(cfg), iters)[0]

        default = get_default_config(m, E, I, H, TOPK, DTYPE_STR, BLOCK_SHAPE)
        with override_config(default):
            ref_out = fused_experts(x, w13, w2, routing[0][0], routing[0][1], quant_config=qcs[0]).float()
        t_def = measure(default, args.final_iters)
        space = search_space(m, args.quick)
        print(f"[{stamp()}] M={m}: default {t_def:.1f} us; screening {len(space)} configs")
        scored = []
        for n, cfg in enumerate(space):
            try:
                t = measure(cfg, args.screen_iters)
            except Exception as e:  # noqa: BLE001  (OutOfResources, compile errors)
                if not isinstance(e, triton.runtime.autotuner.OutOfResources):
                    print(f"    skip {cfg}: {type(e).__name__}: {str(e)[:100]}")
                continue
            scored.append((t, cfg))
            if (n + 1) % 25 == 0:
                best = min(scored, key=lambda s: s[0]) if scored else None
                print(f"    [{stamp()}] {n + 1}/{len(space)} best so far {best[0]:.1f} us {best[1]}")
        scored.sort(key=lambda s: s[0])
        final = []
        for _, cfg in scored[: args.top]:
            with override_config(cfg):
                out = fused_experts(x, w13, w2, routing[0][0], routing[0][1], quant_config=qcs[0])
            err = rel_err(out, ref_out)
            if err > args.max_err:
                print(f"    reject {cfg}: rel diff vs default {err:.2e}")
                continue
            final.append((measure(cfg, args.final_iters), cfg, err))
        final.sort(key=lambda s: s[0])
        if not final or final[0][0] >= t_def:
            best_t, best_cfg, best_err = t_def, {k: v for k, v in default.items() if k != "SPLIT_K"}, 0.0
            note = "default kept"
        else:
            best_t, best_cfg, best_err = final[0]
            note = f"{t_def / best_t:.2f}x vs default"
        gbps = sum(bytes_read(ti) for _, ti in routing) / len(routing) / (best_t * 1e3)
        print(f"[{stamp()}] M={m}: best {best_t:.1f} us ({gbps:.0f} GB/s, {100 * gbps / PEAK_GBPS:.0f}% of "
              f"{PEAK_GBPS:.0f}) {note}  {best_cfg}  err {best_err:.1e}")
        results[m] = best_cfg
        log.write(json.dumps({"M": m, "default_us": t_def, "best_us": best_t, "gbps": gbps,
                              "config": best_cfg, "default": default, "err_vs_default": best_err}) + "\n")
        log.flush()
        # progressive write: an interrupted run keeps the sizes already tuned
        with open(path, "w") as f:
            json.dump({"triton_version": triton.__version__,
                       **{str(k): results[k] for k in sorted(results)}}, f, indent=4)
            f.write("\n")
        torch.cuda.empty_cache()
    print(f"[{stamp()}] wrote {path}")


if __name__ == "__main__":
    main()
