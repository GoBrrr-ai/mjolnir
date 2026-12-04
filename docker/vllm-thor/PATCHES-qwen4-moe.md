# Qwen4 MoE (Qwen/Qwen4-35B-A3B) on the qwen4_exp stack (2026-12-04)

The deep-dive part of [PATCHES.md](PATCHES.md) for `thor-qwen4moe-alias.patch`
and the Qwen4 config (`configs/Qwen/Qwen4-35B-A3B/FP8_SFP8_DFLASH2_FG`). The
byte budgets below were written before the first GPU run, as estimates from the
checkpoint configs; the measured numbers are the config's benchmark records.

## Why an alias patch, not a base bump

vLLM adds Qwen4 MoE ([#71659](https://github.com/vllm-project/vllm/pull/71659),
open) as an **alias of the qwen4_exp model code**:
`Qwen4MoeForConditionalGeneration` maps to `Qwen4ExpForConditionalGeneration`,
and a config adapter rewrites `qwen4_moe` / `qwen4_moe_text` /
`qwen4_moe_vision` to the qwen4_exp names before `Qwen4ExpConfig.from_dict`.
The Qwen4 text config has exactly the Flash-Next key set (Flash-Next adds only
`ple_embedding_dtype`); only the sizes differ. The QSA selection math is the
same on this base (the 0.35 nightly expands the indexer's top-k blocks into a
token list; #71659's base passes the block ids and expands them in the kernel).
So the qwen4_exp code this image already serves Flash-Next with also serves
Qwen4, and every `thor-qwen4-*` switch applies unchanged.
`thor-qwen4moe-alias.patch` backports only the registration half of #71659:

- `transformers_utils/config.py`: the `qwen4_moe` config adapter. Transformers
  5.23 has no `qwen4_moe`, so without it the checkpoint cannot load at all;
- the architecture in the model registry, the hybrid-cache config class
  (`model_executor/models/config.py`), the engram field map
  (`config/engram.py`, which `engram-config` needs), the breakable-cudagraph
  list (`config/vllm.py`) and the engram-DP check (`distributed/parallel_state.py`);
- the `qwen4` reasoning and tool parsers (`parser/qwen4.py` copied as is,
  plus their registrations). They are the Qwen3 grammar, except that a tool
  call opens only on the `<tool_call>` token, and thinking is also off with
  `thinking=False` or `reasoning_effort="off"`.

Left out of the backport: the native `qwen4` renderer and tokenizer mode. The
checkpoint's own tokenizer is tiktoken remote code, and its chat encoding is
Python only. The configs therefore serve `tokenizer-compat/` from the pinned
snapshot instead (a fast tokenizer and a Jinja template; same BPE, merges and
added tokens as Qwen3.8-Flash-Next, but `<think>` and `<tool_call>` are
special tokens there). Also left out: NVFP4 QSA KV (FlashInfer PrimTS on
SM100/103; the impl refuses compute capability major 11) and the SM100-only
HC and QSA kernels. All of these are inert on sm_110 anyway.

Checked with a CPU-only container of the current image
(`v0.35.0rc0.dev-integ3cc2`, vLLM `0.34.0rc1.dev1133+g647a76866`): the
patch applies with `--fuzz=0` and again idempotently; `get_config` gives
`Qwen4ExpConfig` (40 layers, hidden 2048); `ModelConfig` resolves
(`architecture=Qwen4MoeForConditionalGeneration`, hybrid, `fp8`); and both
parsers and the compat tokenizer/template load. `side_fp8` composes onto the
checkpoint's `Fp8Config`, and the `mjolnir.qsa_impl` swap contract still
holds.

## What runs where on sm_110 (this base)

| component | Qwen4-35B-A3B | path on Thor |
|---|---|---|
| routed experts, `Qwen/Qwen4-35B-A3B-FP8` | 256 x top-8, 2048 -> 512, block FP8 128x128 | **Triton** fused MoE (`oracle/fp8.py`: FlashInfer TRT-LLM is family 100 only, FlashInfer CUTLASS excludes SM110 (flashinfer#3134), DeepGEMM is 90/100/120, vLLM CUTLASS is off for this config). There is no tuned `device_name=NVIDIA_Thor` table, so the default tile config is used. |
| routed experts, `RadixArk/Qwen4-35B-A3B-NVFP4` | NVFP4 W4A4, group 16 | CuTe DSL NVFP4 MoE (`thor-sm110-cutedsl-moe-gate` + `fi-cutedsl-moe-sm110`), the Flash-Next path |
| GDN (30 layers) | `in_proj_qkvz` 12288 x 2048, `out_proj` 2048 x 4096 | BF16 in both checkpoints -> `QWEN4EXP_SIDE_FP8` |
| QSA (10 layers) | qkv(+gate) 9216 + indexer 640, `o_proj` 2048 x 4096; budget 2048 = 512 blocks x 4 | stock Triton sparse decode. The cooperative top-k is excluded on family 110 upstream, so it falls through to persistent top-k. `MJOLNIR_ATTN_QSA` is optional. |
| hyperconnections | 4 streams, rank 256: down 272 (260 + 12 pad) x 8192, up 8192 x 256 | BF16 -> `QWEN4EXP_HC_FP8`. The fused CuTe DSL down+SiLU runs for BF16 weights at M <= its limit. The SM100 tcgen05/up-gate-mix kernels are family-100 gated, so they are inert here, not misfiring. |
| PLE | one table at layer 2, 20 GB FP8 (`modules_to_convert` / ModelOpt FP8) | `engram-config: {disk_offload: true}` + `MJOLNIR_PLE_DISK_CACHE_GB=0.5` (`thor-qwen4-ple-disk`, the Flash-Next reader). A/B: `cpu_offload: false` keeps it in GPU memory. |
| MTP | 1 layer; FP8 experts in the FP8 checkpoint, all BF16 in RadixArk (fused 3D experts, loaded by `RoutedExperts`) | `thor-qwen4-draft-head` (+ draft vocabulary) |
| lm_head | 248320 x 2048 BF16 (1.02 GB) | `QWEN4EXP_LM_HEAD_SCREENED` |

## Differences from Flash-Next that change which levers pay off

- **Smaller per token, same family:** 40 layers (30 GDN + 10 QSA; Flash-Next
  has 48 = 36 + 12), hidden 2048 (2560), experts 256 x top-8 of width 512
  (512 x top-10 of width 640), HC rank 256 (320), and 32 GDN value heads (48).
  The lm_head is 2048 wide, so 1.02 GB instead of 1.27 GB. That is a larger
  share of each step, so the screened head and the draft head pay more.
- **HC up-projection K = 256:** the `fp8_per_block` format now fits the up
  projection too (`QWEN4EXP_HC_FP8_FORMAT=fp8_per_block` is valid). The down
  projection has N = 272, which is not a multiple of 32, so it must stay
  `fp8_per_block`.
- **PLE table 20 GB, not 47.7 GB:** it would fit in GPU memory at a share of
  0.80 (`cpu_offload: false`: no host read, no eager lookup break). The
  configs keep the disk table and slot pool (the proven Flash-Next reader,
  and 20 GB more room for KV); the GPU table is the first A/B. Never use
  pinned host memory: that table sits outside the memory share (it
  hard-froze a GB10 at 0.75).
- **The official FP8 checkpoint's experts take an untuned Triton path**,
  while RadixArk NVFP4 takes the CuTe DSL path that Flash-Next measured. The
  NVFP4 experts also read 0.57 instead of 1.01 GB per token.

## Bytes per step (estimate, one sequence, MTP K = 1, two verify rows)

| | FP8 stock | FP8 + recipe | NVFP4 stock | NVFP4 + recipe |
|---|--:|--:|--:|--:|
| target dense (GDN, QSA, shared expert, router, HC) | 3.57 | 1.82 | 3.57 | 1.82 |
| lm_head | 1.02 | 0.51 | 1.02 | 0.51 |
| routed experts (~1.8 x 8 distinct per layer) | 1.81 | 1.81 | 1.02 | 1.02 |
| drafter pass (head + MTP layer) | ~1.2 | ~0.22 | ~1.25 | ~0.25 |
| **GB per step** | **~7.6** | **~4.4** | **~6.9** | **~3.6** |

The recipe halves the bytes per step on the FP8 checkpoint. On the NVFP4
checkpoint it is 1.9x fewer. The next-biggest levers, in order:
1. A better drafter. MTP accepts about 1.7 tokens per step at K = 1 (GB10
   per-position acceptance was about 0.70 / 0.34 / 0.10). The RadixArk
   DFlash2 drafter accepts about 4.4. `thor-qwen4-dflash2-*` and the
   `FP8_SFP8_DFLASH2_FG` config serves it
   ([qwen4-dflash2/NOTES.md](qwen4-dflash2/NOTES.md)).
2. Host overhead. The target stays PIECEWISE because QSA's `_run_qsa` and
   the PLE short conv are eager breaks, and Flash-Next was host-bound at the
   same recipe.
3. A Thor-tuned Triton MoE table for the FP8 checkpoint.

Only `mjolnir bench` settles any of these.
