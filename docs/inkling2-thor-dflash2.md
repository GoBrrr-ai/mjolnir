# Inkling-2-Mini on Jetson Thor (sm_110) — the DFlash2 decode stack (round 2)

**Base** `narandill/mjolnir-vllm:v0.35.0rc0.dev` (upstream `3d9c0f1`, nightly `647a768`) ·
2026-11-29 · follows [`inkling2-thor-run.md`](inkling2-thor-run.md), which parked at ~40 tok/s c1
with the checkpoint's own DSpark drafter.

The round's question: the same checkpoint on a DGX Spark (GB10, the same ~270 GB/s) decodes at
61 tok/s with DSpark and 88 with DFlash2 on stock vLLM, so what costs Thor the difference? The
answer, from profiles and microbenchmarks: a drafter that was broken under CUDA graphs on this
image, host-side work between graph replays, a full-vocab head read in the draft step, and the
bytes of the BF16 dense weights. The step is bandwidth-bound almost everywhere else. Every
number below is one Thor, 0.80 GPU memory, temperature 0, unless stated.

## The stack that ships

| config | what it is |
|---|---|
| [`NVFP4_FP8KV_DFLASH2`](../configs/thinkingmachines/Inkling-2-Mini/NVFP4_FP8KV_DFLASH2/config.yaml) | `NVFP4_FP8KV` with the DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`, K=7, probabilistic, draft KV bf16 on FlashInfer) and the decode stack below, all in its `.env`. Lossless vs `NVFP4_FP8KV` (every change is exact or speculative). |
| [`NVFP4_FP8KV_DFLASH2_FP8D`](../configs/thinkingmachines/Inkling-2-Mini/NVFP4_FP8KV_DFLASH2_FP8D/config.yaml) | the same + FP8 weight-only dense projections (`MJOLNIR_INKLING2_FP8_DENSE=1`). **Experimental: fails `bench accuracy` (Hard Mode 73.2 vs 91.1).** |

### The `.env` stack (each switch is a patch or a `mjolnir` module; all inert when unset)

| switch | patch / module | what it does | effect (c1 unless stated) |
|---|---|---|---|
| — (config) | `thor-inkling2-dflash2.patch` | DFlash2 for Inkling targets: the drafter's `selector_softcap_mode: after_correction`, the target's `embed_norm` on draft inputs (`attach_target`), Inkling's visit-indexed `target_layer_ids` (no +1 shift). Without it the drafter loads and drafts with low acceptance, no error. | DSpark 54.4 → 61.8 tok/s; 2.55 → 3.50 tokens/step |
| — (always on) | `thor-fused-draft-decode-fi-native-update.patch` (amended) | the in-graph draft-metadata grant now excludes non-causal drafters: their FlashInfer *prefill*-wrapper plan is not advanced in-graph, and the speculator skipped its rebuild, so every FULL replay read the capture-time plan | c2 15.3 → 52.2 tok/s/stream (acceptance 0.008 → 0.32); unblocks the next row |
| `VLLM_THOR_DRAFT_CG_MIN_BATCH=1` | (existing gate) | the DFlash2 draft in its FULL graph at one request too | 61.8 → 69.7 |
| `MJOLNIR_DFLASH2_CANDIDATE_HEAD=fp8` | `mjolnir/dflash2_head.py` | the draft's top-16 candidate pass: an e4m3 copy of the head picks the top 32, their bf16 rows are rescored exactly in fp32 — same top-16 as stock (overlap 1.000 on the real head), target head untouched | 3.82 → 2.02 ms/pass; 69.7 → 72.2 |
| `MJOLNIR_SKIP_TARGET_DRAFT_METADATA=1` | `thor-dflash-skip-target-draft-metadata.patch` | the target step builds no attention metadata for the drafter's layers (never read; it held a blocking `seq_lens.cpu()`) — upstream's `no_attn_metadata_layer_names` | draft→verify gap 1.42 → 0.06 ms; 69.5 → 71.3 (with the next row) |
| `MJOLNIR_SCONV_SHARED_SEQ_META=1` | `thor-inkling-sconv-shared-seq-meta.patch` | six identical sconv seq-metadata builds → one | ~0.19 ms host/step (visible at c2/c4 only) |
| `MJOLNIR_ADAPTIVE_VERIFY=1` | `thor-inkling2-adaptive-verify.patch` (port, NOTICE §8) | verify rows past each request's live count L marked as padding (no expert reads), sampling clamped to L; L from the DFlash2 walk's survival ≥ θ (0.3 at T=0, 0.1 sampled) — exact | 68.3 → 72.8 / 57.7 → 59.3 / 51.1 → 54.3 (c1/c2/c4, A/B on the full stack) |
| `MJOLNIR_INKLING2_PREFILL_CUTEDSL=1` | `thor-inkling2-prefill-cutedsl.patch` | NVFP4 experts (layers 0–19) on FlashInfer's CuTe-DSL MoE for eager batches ≥ 1024 tokens, W4A16 (bf16 activations, `_MODE=w4a4` opt-in); decode and graphs stay on Humming; +10.7 GiB second weight pack | layer 3: 1.34× / 1.50× / 1.60× at 1K / 2K / 8K tokens; 0.39 % error vs fp32 (Humming 0.46 %) |
| `MJOLNIR_LM_HEAD=` (empty) | `mjolnir/lmhead.py` (`_patch_logits_processor_fp8_head`) | the image still bakes `MJOLNIR_LM_HEAD=fp8`; it is now compatible with DFlash2 (the base `LogitsProcessor` gets the self-gating fp8 branch) but off: a trade (c1 69.7 → 68.4 with acceptance 3.50 → 3.30, c2 52.2 → 55.4) | — |
| `MJOLNIR_INKLING2_NO_LL110_TABLE=1` | `thor-inkling2-ll110tune.patch` | the swept sm_110 launch table for the #69168 low-M kernels is **off**: with it on, acceptance fell 3.50 → 3.30 and c1 was 9 % slower end to end (68.3 vs 74.3), although the kernels are bitwise identical to stock in isolation and in a captured graph (root cause open) | — |
| `MJOLNIR_INKLING2_FP8_DENSE=1` (variant only) | `thor-inkling2-fp8dense.patch` | qkvr, wo_ud, loop controllers, sconv taps → e4m3 + per-row scale (W8A16, in-register dequant in the low-M kernels; 641 MiB freed) | 78.7 → 82.5 / 58.8 → 67.4 / 54.2 → 66.7 (c1/c2/c4); acceptance c1 3.26 → 2.99 |

### The ladder (`quick_decode`: 4 prompts × 512 tokens, T=0)

| step | c1 | c2 /stream | c4 /stream (aggregate) | tokens/step c1 |
|---|---|---|---|---|
| DSpark `NVFP4_FP8KV` (this image) | 54.4 | | | 2.55 |
| + DFlash2 | 61.8 | 15.3 (broken) | | 3.50 |
| + the graph fix | 69.7 | 52.2 | 49.0 (~196) | 3.50 |
| + the rest of the stack (`NVFP4_FP8KV_DFLASH2`) | **78.7** | **58.8** | **54.2 (~217)** | 3.26 |
| + FP8 dense (`…_FP8D`) | **82.5** | **67.4** | **66.7 (~267)** | 2.99 |

GB10, same checkpoint (tonyd2wild / runtimenotes, T=0): c1 61 DSpark, 88 DFlash2 (stock vLLM),
101 tuned; c4 aggregate 125 / 180 / 196. Live agentic traffic (Cline, ~12–20K-token prompts,
84 % prefix hits): ~87 tok/s decode on `…_FP8D`, ~70 on `NVFP4_FP8KV_DFLASH2`, acceptance
3.6–4.7 tokens/step.

`bench perf` (pp2048/tg128, 6 runs, 0–32K, c1/c2/c4) on the final image, against upstream
`NVFP4` (b12, DSpark, bf16 KV):

- `NVFP4_FP8KV_DFLASH2`: decode +42…+67 % in all 15 cells (c1 62.9 @ 0, 74.5 @ 32K vs 40.9 /
  44.5). Prefill −2…+5 % to 8K deep, −7…−17 % at 16–32K, because of fp8 KV plus the drafter's
  5-layer context precompute versus DSpark's 3.
- `…_FP8D`: decode +45…+105 % (c1 70.7 @ 0, 85.0 @ 32K), prefill −2…−19 %.

Benchy's random-ish prompts run at 3.17 tokens/step (FP8D 3.21), versus about 4.2 on chat
and agentic text, so its absolute c1 numbers sit below quick_decode's.

`bench accuracy` (`tool-eval-bench --hardmode --seed 42`) against upstream `NVFP4` (87.0 /
85.7):

- `NVFP4_FP8KV_DFLASH2` scores Tool calls 89.1, Hard Mode 91.1, with 1 scenario lower and
  5 higher. Lossless, as designed.
- `…_FP8D` scores 88.4 / 73.2, with 8 scenarios lower and 4 higher, and 4 safety warnings
  versus 2. **FP8 dense is a no-go as a recommended config.** The 2.5–3 % per-projection error
  compounds over the 48 layer visits.

## What the step is made of (c1, ~50 ms before FP8 dense)

- **Experts** (Humming W4A16): ~26 ms, ~85 % of the weight-read floor for real routing
  (~30 distinct experts per visit × 48 visits).
- **Dense projections + the two vocab heads**: ~22 ms at 87–96 % of their ~20 ms floor
  (qkvr alone is read 48× per step, 1.9 GB) — hence FP8 dense, not kernel tuning.
- **Host**: real GPU idle ~2.6 ms/step after the metadata skip (the profiler's 14 % is mostly
  CUPTI inflating graph launches). The ~1.2 ms draft-plan on the host after verify is inherent
  to the FlashInfer prefill wrapper's host-side plan (removing it needs a GPU-side plan update).

## The closed fronts

| front | verdict |
|---|---|
| CuTe-DSL NVFP4 MoE (W4A4) for decode | **no**: 0.45–0.84× Humming at 1–64 tokens (decode is weight-read bound; Humming is at the floor) |
| GB10's own expert path (`moe_sm120`, Triton `tl.dot_scaled`) on sm_110 | **no**: `tcgen05.mma … kind::mxf4nvf4.block_scale` only at 128×128 tiles; the 32×64 decode tiles fall back to `mma.sync` bf16 (software FP4 decode) — 10–25× slower |
| DFlash2 K = 5 / 3 | **no**: 55.0 / 50.7 vs 69.7 at K=7 (the step is ~45 ms fixed + 1.7 ms/row) |
| `--async-scheduling-depth 4` | wash (69.9 vs 69.7): the idle is inside the step |
| the drafter on `TRITON_ATTN` | does not compile on sm_110 (`PassManager::run failed`) |
| 0.95 GPU memory beside other workloads | RM-lock stall + kcompactd during startup; 0.80 is the shared-box setting |

## Sources and inspiration

| piece | origin |
|---|---|
| The DFlash2 drafter | `incoai/Inkling-2-Mini-DFlash2` ([z-lab/dflash](https://github.com/z-lab/dflash)); vLLM's DFlash2 support [#52816](https://github.com/vllm-project/vllm/pull/52816) |
| `thor-inkling2-dflash2.patch` | re-anchored from [tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark) `dflash2/patches` @ `2fe0eb57` (Apache-2.0, NOTICE §7), without its pre-SM90 fallbacks |
| `thor-inkling2-adaptive-verify.patch` | ported from [runtimenoteslabs/home-ai-lab](https://github.com/runtimenoteslabs/home-ai-lab) `vllm/overlay/make_b_policy_runner.py` @ `47feb78` (MIT, NOTICE §8), whose idea comes from [knapcio's SGLang recipe](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) |
| `mjolnir/dflash2_head.py` | inspired by the draft-only INT8 copies of the runtimenotes GB10 recipe (after [sxuff/inkling-2-mini-spark](https://github.com/sxuff/inkling-2-mini-spark)); built on `mjolnir.lmhead`'s fp8 rows and VocabTrim; the shortlist + exact rescore is new |
| `thor-inkling2-fp8dense.patch` | inspired by `capyctl/Inkling-2-Mini-NVFP4-FP8` (this FAQ's community-quant table, open item 3), done vLLM-shape on load |
| `thor-inkling2-prefill-cutedsl.patch` | FlashInfer's CuTe-DSL NVFP4 MoE kernels, enabled on sm_110 by PR #79; the weight layout follows vLLM's CuteDSL preparation (`flashinfer_fp4_moe.py`) |
| `thor-inkling2-ll110tune.patch` | tunes vLLM [#69168](https://github.com/vllm-project/vllm/pull/69168)'s low-M kernels (`inkling2-thor-run.md` loose end 3) |
| `thor-dflash-skip-target-draft-metadata.patch` | reuses upstream's `no_attn_metadata_layer_names` (the `prefill_context_kv_only` path) |
| the graph fix (amended `thor-fused-draft-decode-fi-native-update.patch`), `thor-inkling-sconv-shared-seq-meta.patch`, the lmhead `LogitsProcessor` branch | found and written here (the lmhead branch extends the existing `_patch_dspark_fp8_head`) |
| GB10 reference numbers | tonyd2wild's README and [runtimenotes: 101 tok/s from Inkling 2 Mini on one GB10](https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/) |

## Open

1. FP8 dense without the accuracy loss: per-group instead of per-row scales, or keeping qkvr
   (the most-read projection, and the likeliest error source) in BF16.
2. The ll110 table's acceptance drop (bitwise-identical kernels in isolation): find the shape
   outside the probe before re-enabling it.
3. The prefill deficit at depth: `NVFP4_FP8KV_DFLASH2` with bf16 KV separates the fp8-KV cost
   from the drafter's context precompute; the CuTe-DSL experts recover part of it.
4. A GPU-side plan update for the non-causal draft (the remaining ~1.2 ms/step host gap).
5. Longer context: the model is 1M-native; 204800 is the config cap, and the KV pool at 0.80
   (~757K tokens with fp8 KV) holds 256K+ at c1.
