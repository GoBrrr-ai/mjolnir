<p align="center">
  <img src="../../../assets/hero-spark.webp" alt="Mjolnir on DGX Spark" width="100%">
</p>

# <img src="../../../assets/emoji/mjolni_spark_emoji.png" alt="" width="28" align="absmiddle"> DGX Spark

> **research** platform · `sm_121` · host requirements: DGX OS + CUDA 13 · [all platforms](../README.md)


Research platform (GB10, DGX OS + CUDA 13). No Mjolnir kernel targets
`sm_121` yet — the kernel registry ships `sm_110` and `sm_87` — so serving
here runs the stock backends and the platform's data is official-image
baselines only; the stock vLLM image stays the default until a kernel lands.



## Serving on DGX Spark

The Qwen4-35B-A3B NVFP4 recipe is **verified serving** on GB10 (E3,
2026-12-26) through the retargeted config
[`NVFP4_SFP8_DFLASH2_FG_SM121A`](../../../configs/Qwen/Qwen4-35B-A3B/NVFP4_SFP8_DFLASH2_FG_SM121A/README.md):
`mjolnir serve up --model Qwen/Qwen4-35B-A3B --config NVFP4_SFP8_DFLASH2_FG_SM121A`.
The serve path pins the sm_12x arch family for `platform == "spark"`
(`CUTE_DSL_ARCH=sm_121a`, `TORCH_CUDA_ARCH_LIST=12.1a`,
`FLASHINFER_CUDA_ARCH_LIST=12.1a`; dockerctl `build_run_args`), and the
config's `.env` keeps the same pins plus one limitation: **the FP8
side/hyperconnection online quant must stay off on sm_121**
(`QWEN4EXP_SIDE_FP8=0`, `QWEN4EXP_HC_FP8=0`) — its CUTLASS w8a8
block-scaled kernel returns "Invalid status" on this arch, so those layers
run BF16. With that, the boot is healthy in ~2 min and DFlash2 speculative
decoding works (mean acceptance length 5.08). A kernel for `sm_121` is still
future work; this path serves the stock backends under the retargeted pins.

## Measured Models

One row per model in `configs/` — the config the platform's overlays serve
by default (the model page's quickstart rule) and the pair's measured
speeds. Per-config availability lives on each [model page](../../../configs/).

<table width="100%">
  <thead>
    <tr><th align="left" width="250">model</th><th align="center" width="250">default config</th><th align="center" width="250">decode</th><th align="center" width="250">prefill</th></tr>
  </thead>
  <tbody>
    <tr><td align="left"><a href="../../../configs/Qwen/Qwen3.8-27B/README.md"><code>Qwen/Qwen3.8-27B</code></a></td><td align="center"><a href="../../../configs/Qwen/Qwen3.8-27B/NVFP4/README.md"><code>NVFP4</code></a></td><td align="center">✅</td><td align="center">✅</td></tr>
    <tr><td align="left"><a href="../../../configs/Qwen/Qwen4-35B-A3B/README.md"><code>Qwen/Qwen4-35B-A3B</code></a></td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="../../../configs/nvidia/Qwen3.6-35B-A3B/README.md"><code>nvidia/Qwen3.6-35B-A3B</code></a></td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="../../../configs/nvidia/Qwen3.8-Flash-Next/README.md"><code>nvidia/Qwen3.8-Flash-Next</code></a></td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="../../../configs/thinkingmachines/Inkling-2-Mini/README.md"><code>thinkingmachines/Inkling-2-Mini</code></a></td><td align="center">—</td><td align="center">—</td><td align="center">—</td></tr>
  </tbody>
</table>

> <sub>✅ at least one of the model's configs serves natively on the platform · — no config targets it. Speeds (when shown): decode tokens/s at 1 request / 0 context and prefill tokens/s at 1 request / 8K context — the fastest-by-decode serving config's latest merged run, its name in the cells' hover title · from [benchmarks/history.jsonl](../../../benchmarks/history.jsonl).</sub>

Explore every number in [the interactive charts](https://GoBrrr-ai.github.io/mjolnir/#platform=spark).
