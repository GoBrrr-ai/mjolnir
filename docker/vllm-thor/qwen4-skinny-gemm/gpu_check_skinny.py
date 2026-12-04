"""GPU check of mjolnir.qwen4exp.skinny_gemm's kernel classes against the stock
kernels they subclass, on stand-in layers with the processed weight layout.
usage: python gpu_check_skinny.py /path/to/skinny_gemm.py [--time]"""
import importlib.util
import os
import sys

import torch

os.environ.setdefault("QWEN4EXP_SKINNY_GEMM", "hc_down,hc_up,shared")
spec = importlib.util.spec_from_file_location("skinny_gemm", sys.argv[1])
sg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sg)
sg._register_ops()

from vllm.model_executor.kernels.linear import init_fp8_linear_kernel, init_mxfp8_linear_kernel  # noqa: E402
from vllm.utils.deep_gemm import per_block_cast_to_fp8  # noqa: E402
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize  # noqa: E402
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    GroupShape,
    create_fp8_quant_key,
    kFp8Dynamic128Sym,
)

from vllm.config import VllmConfig, set_current_vllm_config  # noqa: E402

TIME = "--time" in sys.argv
torch.manual_seed(0)
dev = "cuda"
ok = True


def layer_for(w_bf16, fmt, kernel):
    layer = torch.nn.Module()
    n, k = w_bf16.shape
    layer.output_size_per_partition, layer.input_size_per_partition = n, k
    layer.params_dtype = torch.bfloat16
    if fmt == "fp8":
        q, s = per_block_cast_to_fp8(w_bf16, block_size=[128, 128], use_ue8m0=False)
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
    else:
        q, s = mxfp8_e4m3_quantize(w_bf16.contiguous())
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    layer.input_scale = None
    kernel.process_weights_after_loading(layer)
    return layer


def bench(fn, layers, x):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for ly in layers:
            fn(ly, x)
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for ly in layers:
                fn(ly, x)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / 20 / len(layers)


def main():
    ok = True
    wkey = create_fp8_quant_key(static=True, group_shape=GroupShape(128, 128))
    for name, n, k, fmt in (
        ("hc_down", 272, 8192, "fp8"),
        ("mixer_down", 256, 8192, "fp8"),
        ("sh_gate_up", 1024, 2048, "fp8"),
        ("sh_down", 2048, 512, "fp8"),
        ("hc_up", 8192, 256, "mxfp8"),
    ):
        if fmt == "fp8":
            stock = init_fp8_linear_kernel(kFp8Dynamic128Sym, wkey, torch.bfloat16, torch.bfloat16, (n, k))
            skinny = sg.SkinnyFp8BlockScaledMMKernel(stock.config)
        else:
            stock = init_mxfp8_linear_kernel(weight_shape=(n, k))
            skinny = sg.SkinnyMxfp8LinearKernel(stock.config)
        copies = max(1, int(160e6 // (n * k))) if TIME else 1
        layers = [layer_for(torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02, fmt, stock) for _ in range(copies)]
        for m in (1, 2, 3, 4, 8, 12, 16, 24, 32, 48):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16) * (3.0 if fmt == "fp8" else 1.0)
            a = stock.apply_weights(layers[0], x).float()
            b = skinny.apply_weights(layers[0], x).float()
            eq = (a == b).float().mean().item()
            rel = ((a - b).abs().max() / a.abs().max()).item()
            bad = rel > 1e-2 or eq < 0.99
            ok &= not bad
            line = f"{name:10s} {type(stock).__name__:36s} N={n} K={k} M={m:2d} bitwise {eq*100:6.2f}% rel {rel:.1e}"
            if TIME:
                t0 = bench(stock.apply_weights, layers, x)
                t1 = bench(skinny.apply_weights, layers, x)
                line += f"  stock {t0:6.2f} us  skinny {t1:6.2f} us  ({t0 - t1:+.2f})"
            print(line + ("  <-- MISMATCH" if bad else ""), flush=True)
    return ok


from vllm.config import CompilationConfig  # noqa: E402

# the server runs custom_ops ["+quant_fp8", "all"]: the CUDA per-token-group quant
with set_current_vllm_config(VllmConfig(compilation_config=CompilationConfig(custom_ops=["+quant_fp8", "all"]))):
    good = main()
print("OK" if good else "FAILED")
sys.exit(0 if good else 1)
