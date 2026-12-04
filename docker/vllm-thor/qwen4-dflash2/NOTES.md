# DFlash2 drafter for Qwen4-35B-A3B on the qwen4_exp stack (2026-12-04)

> **Shipped config:** only `configs/Qwen/Qwen4-35B-A3B/FP8_SFP8_DFLASH2_FG`. The other config names below
> (`FP8_SFP8`, `FP8_SFP8_FG`, `FP8_SFP8_DFLASH2`) were A/B arms during bring-up and are not shipped.

`RadixArk/Qwen4-35B-A3B-Dflash2` as the drafter of `Qwen/Qwen4-35B-A3B-FP8`
(or the RadixArk NVFP4 target it was evaluated on) in this image's vLLM.
Written before the first GPU run (results further down). Line numbers refer to the vllm package of
`narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4` (vLLM `0.34.0rc1.dev1133+g647a76866`
plus this repo's patches) **before** the two patches below.

## Verdict

The draft side is already in the base. The DFlash2 model is
`qwen3_dflash2.DFlash2Qwen3ForCausalLM` (registry.py:701 maps
`DFlash2DraftModel` to it), and the speculator is `spec_decode/dflash2/`, the
same code that serves Inkling DFlash2. The checkpoint loads as it is:
81 tensors (`fc` [2048, 10240] = 5 taps x 2048, `hidden_norm`,
`candidate_selector.*`, 5 layers with `attention_conv`/`mlp_conv`), and it
has no embeddings or lm_head of its own, so it shares the target's. The
target side lacked three things. Two small patches add them:

| needed | where | patch |
|---|---|---|
| hidden-state taps at the 5 target layers | `models/qwen4_exp/nvidia/model.py`: `Qwen4ExpModel` (452) has no `EagleModelMixin`, the forward (571-703) returns only the sampled stream, and `Qwen4ExpForCausalLM` (749) is not `SupportsEagle3`. The VL class gets it from `Qwen3VLForConditionalGeneration` (qwen3_vl.py:1836-1846), but `get_eagle_decoder` (interfaces.py:1774-1790) then finds no mixin and asserts. | `thor-qwen4-dflash2-taps.patch` |
| the method gate | `model_executor/models/config.py:1645-1653`: `Qwen4ExpForConditionalGenerationConfig` raises for anything except mtp/ngram/ngram_gpu. This is blocker 4 of vllm#56088. | same patch. `dflash` is admitted only with `QWEN4EXP_DFLASH2=1` (`mjolnir.qwen4exp.dflash2.spec_methods`). |
| a QSA raw-key ring for K = 7 | `models/qwen4_exp/common/qsa_indexer.py:853-866`: ring = `round_up(4 + K, 4)` = 12 at K = 7, and it must divide the attention block size | `thor-qwen4-dflash2-qsa-ring.patch`, vLLM #71242 verbatim (merged upstream as 44693d51): `next_power_of_2(4 + K)` = 16, plus `MultipleOf(lcm)` block-size planning |

Everything else the task brief listed turned out to be either present already
or not needed:

- **GDN / PLE state rollback.** It does not depend on the method. The GDN
  builder keeps `num_spec + 1` state slots per request
  (`v1/attention/backends/gdn_attn.py:166,198-249`;
  `layers/mamba/abstract.py:115-121`). `MambaHybridModelState` picks the
  accepted slot through `num_accepted_tokens` (`model_states/mamba_hybrid.py:274-295,375-390`).
  The GDN and PLE short-conv state shapes take `num_speculative_tokens`
  (`qwen4_exp/nvidia/model.py:880-935`). The PLE n-gram context is rebuilt
  from `num_computed_tokens` (`model_state.py:71-100`). MTP uses exactly this
  path today. Cost at K = 7: 8 slots x 30 GDN layers x 1 MiB (bf16,
  32 v-heads x 128 x 128) = 240 MiB per sequence, against 60 MiB at K = 1.
- **The MTP hidden-state swap.** It stays off: `_mtp_hidden_buffer` exists
  only for `method == "mtp"` (model.py:533-551), and `get_drafter_hidden_states`
  falls back on None (`spec_decode/utils.py:24-38`; vllm#56088 blocker 2 is
  already fixed in this base). The speculator's `hc_mult` widening
  (`spec_decode/speculator.py:61-71,203-215`) reads `hc_mult` from the
  *draft* config. The DFlash2 config has none, so the factor is 1.
- **The "only MTP" refusal.** The allowlist above is the only one. There is
  no other target-type check on the V2 runner. The V1 runner cannot prepare
  PLE inputs (blocker 1), but Qwen4Exp already requires V2.
- **The anchor layout.** The drafter is 1+N (row 0 is the anchor; SGLang
  `dflash_worker_v2.py:297-298`, `shift_label` unset) and has no
  `sample_from_anchor` key, so `dflash/speculator.py:202-208` (blocker 3)
  does not fire.
- **Draft attention.** It is causal: `is_causal: true` resolves through
  `qwen3_dflash.py:89-100`, so no non-causal FlashInfer prefill-wrapper path
  is involved (which is the thing the Inkling patches had to guard). Sliding
  window 2048, GQA 16:2, head_dim 128, on `attention_backend: FLASHINFER`.
- **Verification.** SGLang's `--speculative-use-block-verification` is vLLM's
  `rejection_sample_method: block` (`spec_decode/rejection_sampler.py:185-186`).
  Greedy acceptance is the same with either method.
- **CUDA graphs.** The target stays PIECEWISE (breakable). The graph manager
  already copies a tuple output's aux list into persistent buffers
  (`v1/worker/gpu/cudagraph_utils.py:706-728,872-874`). The draft graphs
  are the DFlash speculator's own, as on Inkling.
- **The hyper-connection question.** The tap is unambiguous; see the next
  section.

## The tap: which stream, pre- or post-norm

SGLang (`sgl-project/sglang`, branch `qwen4` at `b69214f3`, the line the
RadixArk day-0 branch belongs to):

- `qwen3_vl.py:1666-1674`: `set_dflash_layers_to_capture([id + 1 ...])`,
  so taps are taken at layers 20/24/28/32/36. vLLM's `eagle3_utils`
  (`get_eagle3_aux_layers_from_config`, +1 for non-Inkling targets) gives the
  same layers.
- `models/qwen4_exp.py:1966-1985` (`_prepare_attn_stage`): `hidden_states =
  self.attn_boundary.prepare(...)`, then `captured.capture(hidden_states)`.
  The value captured is the attention stage's *read*.
- `layers/layer_boundary/residual/gated.py:62-73`: the read is
  `attn_mix(residual)`, which is `GatedResidual.mix`
  (`layers/hyperconnection.py:238-340`): a per-branch GemmaRMSNorm of the 4
  streams, then down/SiLU/up/sigmoid gates, then the gated mean into one
  2048-wide stream. That mix is the attention block's own input, and no
  further norm sits between it and the attention.

vLLM computes the same tensor as `block_input` in `Qwen4ExpDecoderLayer.forward`
(`attn_hc.mix` / `combine_and_mix`, model.py:358-364; the module docstring
of `nvidia/hyperconnection.py` describes the same pipeline). The patch
appends it right after the optional SP all-gather, so every token row is
captured. The answer to the open question is therefore a single stream, the
post-norm gated mix of the 4 streams at layer `id + 1`. It is not a raw
stream and not the final mixer's output. `fc` concatenates the five taps in
layer order. The CPU check below confirms that order.

The card names the day-0 build `e5465283`, which is not on GitHub. The `qwen4`
branch's capture code dates from #41550 ("Capture auxiliary states at residual
reads"). If e5465283 tapped differently, acceptance would show it at once:
the wrong tap gives about 1 token per step.

## How much of the Inkling DFlash2 work carries over

- **Reused unchanged:** the DFlash2 model and speculator, and the fp8
  candidate shortlist `mjolnir.dflash2_head` (`MJOLNIR_DFLASH2_CANDIDATE_HEAD=fp8`).
  The target lm_head stays BF16 here, so the shortlist's precondition holds,
  and `QWEN4EXP_LM_HEAD_SCREENED` leaves `lm_head` in place. Also reused:
  `thor-dflash-skip-target-draft-metadata`, the draft full-graph gate
  (`VLLM_THOR_DRAFT_CG_MIN_BATCH=1`). **Not** the FI native draft-decode
  update: it advances only a single-token decode plan, and a causal block
  draft claimed it anyway (first GPU run, below).
- **Should carry over, to be measured:** `thor-inkling2-adaptive-verify`
  (`MJOLNIR_ADAPTIVE_VERIFY=1`). It marks dead verify rows as padding, and
  the generic routers honor `is_padding`
  (`fused_moe/router/fused_topk_router.py`). With 256 experts and top-8,
  that is the biggest lever against verify-row expert reads (see the
  estimate below). GDN still runs the dead rows; that is harmless because
  the rows are causal and their states are never selected.
- **Not needed:** the Inkling-only hunks of `thor-inkling2-dflash2`
  (`after_correction` soft-cap, `embed_norm` via `attach_target`, visit ids
  without the +1). They are all keyed to `inkling2*` and are inert here. This
  drafter has `final_logit_softcapping: null`, and Qwen4Exp's embedding is a
  plain `embed_tokens`. Also not needed: the non-causal FI guards.

## Registration (left to the owner of those files)

- `apply_patches.py` `PATCH_ORDER`, after `thor-qwen4moe-alias.patch`
  (the diffs are against the tree with every earlier qwen4 patch applied):
  `thor-qwen4-dflash2-taps.patch` (touches nvidia/model.py, after
  draft-head/screened-head/side-fp8/hc-fp8/dense; model_executor/models/config.py,
  after the alias patch) and `thor-qwen4-dflash2-qsa-ring.patch`
  (common/qsa_indexer.py, which no other patch touches).
- `verify_patches.py` `FIXES` sentinels:
  - `"thor qwen4 DFlash2 taps (THOR_QWEN4_DFLASH2)"`:
    `models/qwen4_exp/nvidia/model.py`: `aux_hidden_states.append(block_input)`
    and `class Qwen4ExpModel(nn.Module, EagleModelMixin)`;
    `model_executor/models/config.py`: `_dflash2_methods`.
  - `"71242 QSA raw-key ring power of two"`:
    `models/qwen4_exp/common/qsa_indexer.py`: `def get_block_size_alignment`.
- `PATCHES.md`: one row per patch (the text of each patch's header comment),
  plus a pointer from `PATCHES-qwen4-moe.md`'s "next-biggest levers" item 1
  to this file.
- `tests/cli/test_qwen4exp_dflash2.py` covers the module. It imports no
  torch or vLLM, so `qwen4exp_stubs.QWEN4EXP` needs no entry.

## Serving config (sketch, `configs/Qwen/Qwen4-35B-A3B/FP8_SFP8_DFLASH2`)

As `FP8_SFP8`, with this speculative config instead of the MTP one:

```yaml
speculative-config:
  method: dflash
  model: RadixArk/Qwen4-35B-A3B-Dflash2
  revision: cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
  num_speculative_tokens: 7          # block_size 8 = anchor + 7
  draft_sample_method: probabilistic
  rejection_sample_method: block     # SGLang's block verification (T > 0)
  kv_cache_dtype: bfloat16           # the card: the draft KV must stay bf16
  attention_backend: FLASHINFER
```

`.env` additions: `QWEN4EXP_DFLASH2=1` (required),
`MJOLNIR_DFLASH2_CANDIDATE_HEAD=fp8`, `MJOLNIR_SKIP_TARGET_DRAFT_METADATA=1`,
`VLLM_THOR_DRAFT_CG_MIN_BATCH=1`. Then, as A/B arms: `MJOLNIR_ADAPTIVE_VERIFY=1`
and `QWEN4EXP_LM_HEAD_SCREENED`. Drop the MTP-only switches
(`MJOLNIR_DRAFT_VOCAB*`, `QWEN4EXP_MTP_DENSE_FP8`). The drafter is 0.79 GB
(BF16). Leave its selector codebooks (2 x 127 MB) in BF16: they are gathered
16 rows at a time, not streamed.

## CPU check (done 2026-12-04, no GPU)

In a CPU-only container of the image on Thor (`--runtime runc -e
NVIDIA_VISIBLE_DEVICES=void`), from the site-packages root: both patches
`patch -p1 --forward --fuzz=0 --dry-run` clean, then applied; a second dry-run
reports every hunk "previously applied" (8/8, 1/1, 5/5); `py_compile` of the
three files and `mjolnir/qwen4exp/dflash2.py` OK; `cpu_check.py
<drafter config.json>` passes:

```
ring: K 0..8 -> [4, 8, 8, 8, 8, 16, 16, 16, 16]
tap layers: (20, 24, 28, 32, 36)
layer: block_input captured
model: taps [20, 24, 28, 32, 36]
interfaces: EagleModelMixin + SupportsEagle3
method gate: dflash only with QWEN4EXP_DFLASH2=1
OK
```

## GPU bring-up (remaining)

1. Download the drafter (`model.safetensors`, 790,326,352 bytes, revision
   `cb9d9b21`).
2. Build the image with both patches, or apply them over
   `v0.35.0rc0.dev-qwen4`. Serve the config above at c1, T=0. Look for:
   `Using Eagle3 auxiliary layers from config: (20, 24, 28, 32, 36)`, the
   load of `DFlash2Qwen3ForCausalLM`, and the hybrid block size (it must
   now be a multiple of 16).
3. Acceptance gate: greedy GSM8K-like prompts should reach 4 to 5 tokens per
   step (the card's greedy pooled figure is 4.66 on GB300 with NVFP4; expect
   less on the FP8 target and on Thor, where Inkling reached 3.3-3.5 against
   its card). About 1 token per step means a wrong tap. Then T=1 with
   `rejection_sample_method: block` against the default.
4. `mjolnir bench perf` against `FP8_SFP8` (MTP K=1), then the
   adaptive-verify and screened-head arms.

## First GPU run (2026-12-04, FP8_SFP8_DFLASH2_FG): 0.0 acceptance

Served fine (taps at 20/24/28/32/36, drafter loaded, target FULL + PIECEWISE
graphs, dflash2 FULL graphs), then drafted at exactly 0.0 acceptance, 23.9
tok/s c1. Cause: the draft attention, not the taps. The drafter is causal, so
`thor-fused-draft-decode-fi-native-update`'s grant (which excluded only
non-causal drafters) set `supports_draft_decode_metadata_update` on its
FlashInfer builder. `DFlashSpeculator.propose` then skips
`_build_uniform_attn_metadata` before every FULL replay and relies on
`update_draft_decode_metadata` inside the graph, which returns at once for a
1 + K-query block ("expected to be a uniform single-token decode", logged at
capture). Every replay attended the capture-time plan: the same failure as
Inkling DFlash2's graphed c1 before its non-causal guard. Fix: the grant also
excludes `speculator_config.parallel_drafting` (regression test
`tests/cli/test_fi_draft_update_grant.py`, sentinel in `verify_patches.py`).
The target's aux path under FULL graphs is fine: `store_capture_output`
copies the tap list into persistent buffers inside the capture and
`run_fullgraph` returns slices of them (`cudagraph_utils.py:706-728,872-874`).
A PIECEWISE target (FP8_SFP8_DFLASH2) never hits this: the draft graph needs a
FULL target decode mode, so the draft runs eagerly and rebuilds every step.

The greedy outputs differ from the MTP K=3 server at near-ties. That is
expected. The GDN state is kept in fp32 within a verify step but stored as
bf16 (`mamba-ssm-cache-dtype: bfloat16`; FLA `fused_recurrent.py:103-166`),
and the next step starts from the stored state of the last accepted position.
A different acceptance pattern therefore rounds the recurrent state at
different tokens, even with identical kernels. Kernel choice by verify row
count (8 vs 4: the MoE Triton config, the cuBLAS/CUTLASS tactics, the QSA
decode shape) can add to it. FULL vs PIECEWISE alone changes nothing (MTP K=3:
4/4 identical). `mamba-ssm-cache-dtype: float32` (the checkpoint's own
setting) on both servers removes the rounding-point part.

## Risks

- **Expert reads per verify step.** This is the main one. With 8 verify rows
  x top-8 of 256 experts, a layer reads up to about 57 distinct experts if
  routing were independent (about 14 for MTP's 2 rows). Correlated routing
  lowers that, maybe to 35-45. On the FP8 checkpoint that is about 4-5.5 GB
  of experts per step, against 1.8 GB. Adaptive verify trims dead rows, and
  NVFP4 experts read 0.57x the bytes.
- **QSA verify at 8 rows per request.** Decode config with
  `_max_decode_query_len = 1 + K` (`nvidia/qsa.py:540-544,861`). It is the
  same kernel path MTP K = 5 used on Flash-Next (block-size 1152), but 8 rows
  have not run on sm_110.
- **The planning half of #71242.** `MultipleOf(lcm)` now also feeds
  block-size planning for every qwen4_exp config. It is 8 at K <= 4, and
  existing block sizes (for example 1616 or 1152) are already multiples of 8,
  so no change is expected; check the logged block size on `FP8_SFP8` once.
- **Target mismatch.** The drafter was trained against the NVFP4 target, so
  acceptance on the FP8 target may differ a little. Its taps are BF16
  activations either way.
- **The unpublished day-0 commit** (see the tap section).

## Expected speedup (estimate)

FP8_SFP8 recipe today: about 4.4 GB per step at about 1.7 tokens per step
(MTP K = 1). DFlash2 K = 7 adds the drafter (about 0.5 GB dense), the
candidate pass (0.5 GB with the fp8 shortlist), a 4x wider verify (lm_head
rows) and the extra experts. That comes to about 8-9 GB per step at about
3.5-4.5 tokens per step. If decode is bandwidth-bound, that is about
**1.1-1.3x** on the FP8 checkpoint and **1.3-1.5x** on NVFP4 (experts about
0.57x), more with adaptive verify. Flash-Next was host-bound at this recipe
(PIECEWISE, eager QSA/PLE breaks), and in that regime the gain approaches
the tokens-per-step ratio: **up to about 2-2.3x**. A realistic first target
is 1.3-1.6x at c1. Only `mjolnir bench` settles it.
