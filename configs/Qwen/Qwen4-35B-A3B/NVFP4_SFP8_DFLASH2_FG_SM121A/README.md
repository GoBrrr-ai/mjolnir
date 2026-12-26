# Qwen/Qwen4-35B-A3B

> **Spark variant** of `NVFP4_SFP8_DFLASH2_FG` for DGX Spark (GB10, `sm_121`).
> `config.yaml` is byte-identical to the Thor base; the whole delta lives in
> `.env`: arch pins retargeted (`CUTE_DSL_ARCH=sm_121a`,
> `TORCH_CUDA_ARCH_LIST=12.1a`, `FLASHINFER_CUDA_ARCH_LIST=12.1a`) and the FP8
> side/hyperconnection online quant switched OFF (`QWEN4EXP_SIDE_FP8=0`,
> `QWEN4EXP_HC_FP8=0`).

`NVFP4_SFP8_DFLASH2_FG` — NVFP4_SFP8_DFLASH2_FG · serving profile. Flags live in
[config.yaml](config.yaml), Mjolnir env switches in `.env`; every number on
this page derives from the committed raw data ([history](../../../../benchmarks/history.jsonl), [raw](../../../../benchmarks/raw/)). The model's [README](../README.md).

## Serving profile

| parameter | Thor |
|---|---|
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| Format | NVFP4_SFP8_DFLASH2_FG |
| Max context | 256K |
| Max concurrency | 4 |
| Prefill chunk | 8K |
| KV cache | fp8_e4m3 |
| Spec decode | DFLASH ×7 |
| GPU memory util | 0.80 |
| Parsing | qwen4 / qwen4 |

## Serve

**Jetson AGX Thor**
```bash
mjolnir serve up --config NVFP4_SFP8_DFLASH2_FG
```
Availability: ✅ The Mjolnir kernel reads e4m3 KV natively on thor as its default dtype.

**DGX Spark (GB10, sm_121) — E3-verified 2026-12-26**
```bash
mjolnir serve up --model Qwen/Qwen4-35B-A3B --config NVFP4_SFP8_DFLASH2_FG_SM121A
```
This config. Verified by live boot + full smoke on GB10 (arch retarget above;
spec decode DFlash2 active, mean acceptance length 5.08). Not a Thor config:
the side layers must stay BF16 on sm_121 — the CUTLASS w8a8 block-scaled kernel
the FP8 side/hyperconnection path uses returns "Invalid status" on this arch.

Explore the numbers in [the interactive charts](https://GoBrrr-ai.github.io/mjolnir/#config=NVFP4_SFP8_DFLASH2_FG).

## Benchmarks
### End to end (NVFP4_SFP8_DFLASH2_FG, 1 request · 32K context)


| metric | `NVFP4_SFP8_DFLASH2_FG` |
|---|--:|
| decode (t/s) | 83.6 |
| prefill (t/s) | 5,808 |
| TTFT (ms) | 6,065 |
| ITL (ms) | 12.1 |

<details>
<summary>Model quality (per suite)</summary>

| suite | score |
|---|--:|
| Tool calls | 92.0 |
| Hard Mode | 80.4 |

<details>
<summary>How the % and × here are calculated</summary>

- **Score** = points ÷ maximum points × 100, each scenario 2 (pass), 1 (partial) or 0 (fail); GSM8K / MMLU = accuracy in %; IFEval = prompt-level accuracy in %.
- **(±)** = this row's score − the baseline row's score, in percentage **points**, not a relative change: 86.5 vs 88.0 is −1.5 points (a relative change would be −1.7%).
- **n** = runs averaged (`--trials`); **completion** = the share of scenarios the endpoint answered — compare rows only at equal completion.

</details><br />
</details>

The per-stage kernel numbers — findings, charts and raw provenance — live in the [Jetson AGX Thor kernel case study](../../../../docs/platforms/thor/README.md#-kernel), one chapter per verify stage.
