# thinkingmachines/Inkling-2-Mini

`NVFP4_FP8KV_DFLASH2_FP8D` — NVFP4_FP8KV_DFLASH2_FP8D · serving profile. Flags live in
[config.yaml](config.yaml), Mjolnir env switches in `.env`; every number on
this page derives from the committed raw data ([history](../../../../benchmarks/history.jsonl), [raw](../../../../benchmarks/raw/)). The model's [README](../README.md).

## Serving profile

| parameter | Thor |
|---|---|
| Checkpoint | `thinkingmachines/Inkling-2-Mini` |
| Format | NVFP4_FP8KV_DFLASH2_FP8D |
| Max context | 384K |
| Max concurrency | 8 |
| Prefill chunk | 8K |
| KV cache | fp8_e4m3 |
| Spec decode | DFLASH ×7 |
| GPU memory util | 0.95 |
| Parsing | inkling / inkling |

## Serve

**Jetson AGX Thor**
```bash
mjolnir serve up --config NVFP4_FP8KV_DFLASH2_FP8D
```
Availability: ✅ The Mjolnir kernel reads e4m3 KV natively on thor as its default dtype.

Explore the numbers in [the interactive charts](https://GoBrrr-ai.github.io/mjolnir/#config=NVFP4_FP8KV_DFLASH2_FP8D).

## Benchmarks
### End to end (NVFP4_FP8KV_DFLASH2_FP8D, 1 request · 32K context)


| metric | `NVFP4_FP8KV_DFLASH2_FP8D` |
|---|--:|
| decode (t/s) | 85.0 |
| prefill (t/s) | 3,240 |
| TTFT (ms) | 10,852 |
| ITL (ms) | 11.9 |

<details>
<summary>Model quality (per suite)</summary>

| suite | score |
|---|--:|
| Tool calls | 88.4 |
| Hard Mode | 73.2 |

<details>
<summary>How the % and × here are calculated</summary>

- **Score** = points ÷ maximum points × 100, each scenario 2 (pass), 1 (partial) or 0 (fail); GSM8K / MMLU = accuracy in %; IFEval = prompt-level accuracy in %.
- **(±)** = this row's score − the baseline row's score, in percentage **points**, not a relative change: 86.5 vs 88.0 is −1.5 points (a relative change would be −1.7%).
- **n** = runs averaged (`--trials`); **completion** = the share of scenarios the endpoint answered — compare rows only at equal completion.

</details><br />
</details>

The per-stage kernel numbers — findings, charts and raw provenance — live in the [Jetson AGX Thor kernel case study](../../../../docs/platforms/thor/README.md#-kernel), one chapter per verify stage.
