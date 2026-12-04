# Qwen/Qwen4-35B-A3B

`FP8_SFP8_DFLASH2_FG` — FP8_SFP8_DFLASH2_FG · serving profile. Flags live in
[config.yaml](config.yaml), Mjolnir env switches in `.env`; every number on
this page derives from the committed raw data ([history](../../../../benchmarks/history.jsonl), [raw](../../../../benchmarks/raw/)). The model's [README](../README.md).

## Serving profile

| parameter | Thor |
|---|---|
| Checkpoint | `Qwen/Qwen4-35B-A3B-FP8` |
| Format | FP8_SFP8_DFLASH2_FG |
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
mjolnir serve up --config FP8_SFP8_DFLASH2_FG
```
Availability: ✅ The Mjolnir kernel reads e4m3 KV natively on thor as its default dtype.

Explore the numbers in [the interactive charts](https://GoBrrr-ai.github.io/mjolnir/#config=FP8_SFP8_DFLASH2_FG).

## Benchmarks
### End to end (FP8_SFP8_DFLASH2_FG, 1 request · 32K context)


| metric | `FP8_SFP8_DFLASH2_FG` |
|---|--:|
| decode (t/s) | 69.5 |
| prefill (t/s) | 4,893 |
| TTFT (ms) | 7,190 |
| ITL (ms) | 14.4 |

<details>
<summary>Model quality (per suite)</summary>

| suite | score |
|---|--:|
| Tool calls | 92.8 |
| Hard Mode | 82.1 |

<details>
<summary>How the % and × here are calculated</summary>

- **Score** = points ÷ maximum points × 100, each scenario 2 (pass), 1 (partial) or 0 (fail); GSM8K / MMLU = accuracy in %; IFEval = prompt-level accuracy in %.
- **(±)** = this row's score − the baseline row's score, in percentage **points**, not a relative change: 86.5 vs 88.0 is −1.5 points (a relative change would be −1.7%).
- **n** = runs averaged (`--trials`); **completion** = the share of scenarios the endpoint answered — compare rows only at equal completion.

</details><br />
</details>

The per-stage kernel numbers — findings, charts and raw provenance — live in the [Jetson AGX Thor kernel case study](../../../../docs/platforms/thor/README.md#-kernel), one chapter per verify stage.
