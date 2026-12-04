"""Microbench: Qwen4-35B-A3B-FP8 routed experts on Thor, per MoE-layer call, by backend.

Each arm builds real vLLM MoE layers (FusedMoEFactory + Fp8Config(weight_block_size
[128,128], dynamic activations), the checkpoint's quant method) with the backend
forced through kernel_config.moe_backend -- the same oracle path `--moe-backend X`
takes when serving -- runs process_weights_after_loading (Marlin / Humming repack),
then times quant_method.apply() under CUDA graphs, cold-L2 (COPIES layers cycled,
fresh routing per call). Reports us/call, achieved GB/s vs 270 GB/s, rel. error vs
an fp32 reference.

Arms (default all):
  triton_default   vLLM Triton fused_moe, get_default_config() (today's serve path)
  triton_tuned     Triton with the tuned Thor table (--tuned FILE)
  triton_gb10      Triton with vLLM's shipped GB10 table (same shape, other unified-memory chip)
  triton_tuned_swapab  as triton_tuned, SWAP_AB forced on (vLLM enables it on cc 9.0
                   only; bench-only monkeypatch -- a win here would need a patch)
  marlin           MarlinExperts, FP8 W8A16 (block 128x128 -> group-128 scales); sm_80 PTX JIT on sm_110
  humming          Humming FP8 W8A16 (bf16 activations), JIT-compiled for sm_110

  python3 bench_moe_backends.py [--tuned /out/tuned/E=...json] [--arms ...] [--m 1 2 4 8]
"""

import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_ab_common import (  # noqa: E402
    BLOCK_SHAPE, DTYPE_STR, E, H, I, PEAK_GBPS, TOPK, bytes_read, closest, env_summary,
    load_config_table, make_base_weights, make_routing, reference, rel_err, stamp, time_calls,
)

ALL_ARMS = ["triton_default", "triton_tuned", "triton_gb10", "triton_tuned_swapab", "marlin", "humming"]
BACKEND_OF = {"marlin": "marlin", "humming": "humming"}  # others: "triton"


def init_vllm_runtime():
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    init_file = tempfile.mktemp(prefix="moeab_dist_")
    init_distributed_environment(world_size=1, rank=0, distributed_init_method=f"file://{init_file}",
                                 local_rank=0, backend="nccl")
    initialize_model_parallel(1, 1)
    init_workspace_manager(torch.device("cuda", 0))


def build_layers(backend: str, n: int, base, tag: str):
    """n independent vLLM MoE layers on `backend`, loaded with the same block-FP8 weights."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    vc = VllmConfig()
    vc.kernel_config.moe_backend = backend
    w13, s13, w2, s2 = base
    layers = []
    with set_current_vllm_config(vc):
        for i in range(n):
            with torch.device("cuda"):
                runner = FusedMoEFactory(
                    num_experts=E, top_k=TOPK, hidden_size=H, intermediate_size=I,
                    params_dtype=torch.bfloat16,
                    quant_config=Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic",
                                           weight_block_size=list(BLOCK_SHAPE)),
                    tp_size=1, dp_size=1, pcp_size=1, prefix=f"moeab.{tag}.{i}.experts",
                )
            layer = runner.routed_experts
            layer.w13_weight.data.copy_(w13)
            layer.w2_weight.data.copy_(w2)
            layer.w13_weight_scale_inv.data.copy_(s13)
            layer.w2_weight_scale_inv.data.copy_(s2)
            qm = layer.quant_method
            qm.process_weights_after_loading(layer)
            layers.append((runner, layer, qm))
    print(f"  [{stamp()}] {tag}: {n} layers on backend={backend} -> {type(layers[0][2]).__name__} "
          f"fp8_backend={getattr(layers[0][2], 'fp8_backend', '?')} "
          f"experts={getattr(getattr(layers[0][2], 'experts_cls', None), '__name__', '?')}")
    return vc, layers


def apply_fn(vc, layer, qm, x, tw, ti, cfg, swap_ab: bool):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import override_config
    import vllm.model_executor.layers.fused_moe.fused_moe as fm

    def call():
        with set_current_vllm_config(vc), override_config(cfg):
            orig = fm.enable_swap_ab
            if swap_ab:
                fm.enable_swap_ab = lambda bm, bn: bm < 64 and bn >= 64
            try:
                out = qm.apply(layer, x, tw, ti, None, None)
            finally:
                fm.enable_swap_ab = orig
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"apply returned {type(out).__name__}")
        return out
    return call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    ap.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--tuned", default=None, help="tuned Thor JSON (triton_tuned* arms)")
    ap.add_argument("--copies", type=int, default=4)
    ap.add_argument("--calls", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--jsonl", default=None)
    args = ap.parse_args()

    from vllm.model_executor.layers.fused_moe import fused_moe as fm_mod
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

    print(f"[{stamp()}] {env_summary()}")
    tuned = load_config_table(args.tuned) if args.tuned and os.path.exists(args.tuned) else None
    gb10_path = os.path.join(os.path.dirname(fm_mod.__file__), "configs",
                             f"E={E},N={I},device_name=NVIDIA_GB10,dtype={DTYPE_STR},block_shape=[128,128].json")
    gb10 = load_config_table(gb10_path) if os.path.exists(gb10_path) else None
    arms = [a for a in args.arms
            if not (a.startswith("triton_tuned") and tuned is None) and not (a == "triton_gb10" and gb10 is None)]
    skipped = sorted(set(args.arms) - set(arms))
    if skipped:
        print(f"  skipping {skipped} (no tuned file / GB10 table)")

    init_vllm_runtime()
    base = make_base_weights()
    xs = {m: (torch.randn(m, H, device="cuda") * 0.5).to(torch.bfloat16) for m in args.m}
    routings = {m: make_routing(m, args.calls, seed=200 + m) for m in args.m}
    refs = {m: reference(xs[m], *base, *routings[m][0]) for m in args.m if m <= 8}
    floor = {m: sum(bytes_read(ti) for _, ti in routings[m]) / len(routings[m]) for m in args.m}

    rows = []
    jl = open(args.jsonl, "a") if args.jsonl else None
    built: dict[str, tuple] = {}
    for arm in arms:
        backend = BACKEND_OF.get(arm, "triton")
        try:
            if backend not in built:
                for k in list(built):  # free the previous backend's layers
                    del built[k]
                torch.cuda.empty_cache()
                built[backend] = build_layers(backend, args.copies, base, backend)
            vc, layers = built[backend]
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"  {arm}: BUILD FAILED {type(e).__name__}: {str(e)[:300]}")
            rows.append({"arm": arm, "error": f"build: {type(e).__name__}: {str(e)[:300]}"})
            continue
        for m in args.m:
            if arm == "triton_default":
                cfg = get_default_config(m, E, I, H, TOPK, DTYPE_STR, BLOCK_SHAPE)
            elif arm.startswith("triton_tuned"):
                cfg = closest(tuned, m)
            elif arm == "triton_gb10":
                cfg = closest(gb10, m)
            else:
                cfg = None
            swap = arm.endswith("swapab")
            rec = {"arm": arm, "M": m, "config": cfg}
            try:
                calls = []
                for i, (tw, ti) in enumerate(routings[m]):
                    _, layer, qm = layers[i % len(layers)]
                    calls.append(apply_fn(vc, layer, qm, xs[m], tw, ti, cfg, swap))
                if m in refs:
                    rec["rel_err"] = rel_err(calls[0](), refs[m])
                us, mode = time_calls(calls, args.iters)
                gbps = floor[m] / (us * 1e3)
                rec.update(us=us, mode=mode, gbps=gbps, pct_peak=100 * gbps / PEAK_GBPS,
                           floor_us=floor[m] / (PEAK_GBPS * 1e3))
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print(f"  [{stamp()}] {json.dumps(rec)}", flush=True)
            rows.append(rec)
            if jl:
                jl.write(json.dumps(rec) + "\n")
                jl.flush()

    print("\nus per MoE-layer call (GB/s, % of 270 GB/s) [rel err vs fp32 ref]; floor = expert bytes / 270 GB/s")
    head = "arm".ljust(22) + "".join(f"M={m}".rjust(26) for m in args.m)
    print(head)
    print("floor".ljust(22) + "".join(f"{floor[m] / (PEAK_GBPS * 1e3):.0f} us".rjust(26) for m in args.m))
    for arm in arms:
        line = arm.ljust(22)
        for m in args.m:
            r = next((r for r in rows if r.get("arm") == arm and r.get("M") == m), None)
            if r is None or "us" not in r:
                cell = "FAIL" if r is None or "error" in r else "-"
            else:
                err = f" [{r['rel_err']:.1e}]" if "rel_err" in r else ""
                cell = f"{r['us']:.0f} ({r['gbps']:.0f}, {r['pct_peak']:.0f}%){err}"
            line += cell.rjust(26)
        print(line)


if __name__ == "__main__":
    main()
