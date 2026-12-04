# Qwen4-35B-A3B decode under FULL CUDA graphs (2026-12-04)

> **Shipped config:** only `configs/Qwen/Qwen4-35B-A3B/FP8_SFP8_DFLASH2_FG`. The other config names below
> (`FP8_SFP8`, `FP8_SFP8_FG`, `FP8_SFP8_DFLASH2`) were A/B arms during bring-up and are not shipped.

Analysis note for running the target's decode under FULL CUDA graphs instead
of breakable PIECEWISE graphs. Written before the first GPU run; `FP8_SFP8_DFLASH2_FG` ships this design.

Base: image `narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4` (vLLM
`0.34.0rc1.dev1133+g647a76866` plus the Mjolnir patches). Paths `vllm/...` are
under `/usr/local/lib/python3.14/dist-packages`.

## Verdict

**FULL decode graphs work with stock code. Two changes are needed, both in
the config: keep the PLE table on the GPU, and keep `MJOLNIR_ATTN_QSA` off.**
No vLLM patch is needed.

The current configs force PIECEWISE because of Mjolnir's PLE slot-pool disk
reader, and for no other reason. QSA, the PLE short conv and GDN are eager
breaks only inside a *breakable PIECEWISE* capture. That capture breaks at
every attention or mamba op, so they are breaks there by design. Their
metadata lives in persistent buffers, and every builder declares
`UNIFORM_BATCH`. Inside a FULL capture the `eager_break_during_capture`
decorator runs the op inline (`vllm/compilation/breakable_cudagraph.py:112-117`).
Upstream relies on the same behaviour: qwen4_exp is on the default
breakable-graph list (`vllm/config/vllm.py:130-133`), vLLM's default mode is
`FULL_AND_PIECEWISE`, and `vllm/models/qwen4_exp/nvidia/model_state.py:44`
says "PLE runs inside captured regions".

## 1. What breaks capture in decode

| piece | inside a FULL capture | evidence |
|---|---|---|
| **PLE, Mjolnir slot pool** (`MJOLNIR_PLE_DISK_CACHE_GB` > 0) | **Blocks capture, deliberately.** Each step the ids go to the host (D2H copy plus an event), a background thread runs CLOCK-cache lookups, misses are read with `pread`, and the H2D copy and slot scatter are sized by the number of misses. The main thread waits for that job. None of this can be captured, so the reader raises `RuntimeError` when it sees a capture. | `src/mjolnir/mjolnir/qwen4exp/ple_disk.py:225-261` (start_prefetch: ids D2H, event, `stage_async`), `:276-303` (finalize: `job.result()` host wait), `:328-343` (sync path: `ids.cpu()`), `:409-415` (`_refuse_capture`), `:486-491` (custom op) |
| PLE, stock `disk_offload` (no Mjolnir cache) | **Graph-safe, but one host sync per step.** The rows are read and staged in `prepare_inputs`, before the replay, behind a stream sync; the graph reads fixed staging buffers. | `vllm/models/qwen4_exp/nvidia/ngram_embedding.py:748-767` (sync at `:765`), `model_state.py:114-120`, `:628` |
| PLE, pinned host (`cpu_offload: true`, the default) | Graph-safe: a side-stream UVA gather, forked and joined inside the graph. **Not usable on Thor**: the table is pinned host memory outside the memory share. | `vllm/models/qwen4_exp/common/ngram_embedding.py:774-842` |
| **PLE, GPU-resident** (`cpu_offload: false`) | **Graph-safe.** `ple_ngram_ids` is a Triton hash, followed by `F.embedding` on the FP8 table and the FP8 dequantization. There is no prefetch and no eager break. | `common/ngram_embedding.py:596-626`, `nvidia/ngram_embedding.py:633`, `common/ops/ple.py:152` |
| PLE short conv | Graph-safe. Mamba-style state, `UNIFORM_BATCH` builder. Every branch depends on host ints that are constant for a uniform decode batch. | `nvidia/ple_layer.py:372-430`, `vllm/v1/attention/backends/short_conv_attn.py:169` |
| **QSA, stock** (`_run_qsa`: indexer prepare, decode top-k, expand, sparse attention) | **Graph-safe.** The metadata references runner buffers. The decode scoring grid comes from the static page-table width, top-k is `persistent_topk` on sm_110, and the valid count is a device column. The host ints (`num_actual_tokens`, `decode_query_len`) are fixed per captured shape. | `nvidia/qsa.py:769-860`; `common/qsa.py:29,45-56,70`; `common/qsa_indexer.py:612,631-660,676-689`; `nvidia/qsa_indexer.py:424-465`; `nvidia/ops/qsa_indexer.py:588-626,629-701`; `nvidia/ops/qsa.py:675` |
| **QSA, Mjolnir decode** (`MJOLNIR_ATTN_QSA=1`) | **Not graph-safe, and it fails silently.** The impl syncs the host each step (`seq_lens.cpu()`, block table `.cpu()`, `runner.plan(eff.tolist())`). Under stream capture it **zero-fills the output and returns**, so a FULL graph replays zeros. With max-num-seqs 1 and K ≥ 1 the target verify (K+1 rows > 1 slot) falls back to stock, but **the drafter's 1-row decode would take this path. That hazard already exists today**: the `.env` suggests `MJOLNIR_ATTN_QSA=1` as an A/B next to `MJOLNIR_SPEC_STEP_DRAFT_FULL_CG=1`. | `src/mjolnir/mjolnir/qsa_impl.py:541-548` (zero fill), `:558`, `:642-643`, `:704` |
| GDN (30 layers) | Graph-safe. `UNIFORM_BATCH` builder; upstream runs Qwen3-Next/3.5 with MTP under FULL_AND_PIECEWISE by default. | `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:2748`, `vllm/v1/attention/backends/gdn_attn.py:145` |
| HC, side FP8, HC FP8, MXFP8 tactic pin | Graph-safe: no host reads. They already run inside the graph segments today. | grep of `nvidia/hyperconnection.py`, `nvidia/ops/hc.py`, `mjolnir/qwen4exp/{hc_fp8,side_fp8}.py`: no `.item()`, `.cpu()` or sync |
| Screened head, sampler, rejection sampler | Outside the model graph (`sample()`), so unaffected. | `PATCHES-qwen38-flash-next.md` (screened head) |

## 2. Graph-safe design per piece

- **PLE: GPU-resident table** (`engram-config: {cpu_offload: false}`, no
  `disk_offload`, no `MJOLNIR_PLE_DISK_*`). The lookup is a plain gather: 16
  rows × 128 B = 2 KB per token. The table in the checkpoint is **20.48 GB**
  (FP8, 16 n-gram heads × ~10 M rows; summed from the safetensors headers).
  - **GPU-resident vs pinned host.** GPU-resident is a `cudaMalloc` inside the
    `gpu-memory-utilization` share. The profiler counts it as model memory and
    the KV cache shrinks by the same amount. Pinned host memory is a
    `cudaHostAlloc` *outside* the share, non-reclaimable, and rounded up to a
    power of two (32 GiB for this table; vLLM #59848). On a unified-memory
    machine that puts share + table above physical memory, which is how the
    GB10 froze at 0.75. `cpu_offload` **defaults to true**, so the config must
    set `false` explicitly.
  - **Budget on Thor** (122 GiB): 0.80 × 122 ≈ 97.6 GiB. Weights ≈ 38 GiB
    (41 GB, the config's estimate) plus the table 19.1 GiB is ≈ 57 GiB.
    Activations, the profiling peak and graphs take ≈ 4–5 GiB, which leaves
    ≈ 35 GiB of KV cache. One 262,144-token sequence needs ≈ 2.7 GB (10 QSA
    layers ≈ 10 KB per token at fp8, plus small GDN/PLE state). It fits with
    a wide margin; 0.75 (≈ 30 GiB KV) or 0.70 (≈ 24 GiB KV) also fit and leave
    the OS more room.
  - **At load**, the table passes through the page cache: about 20 GB of clean
    pages that the kernel can reclaim. Drop the caches between tries, as
    usual.
- **PLE: other options, if 20 GB must be saved:**
  - (b) stock `disk_offload` without the Mjolnir cache. Graph-legal, but one
    stream sync per step: the host cannot run ahead, and the GPU waits about
    1–3 ms for the serial `pread`s and the launch.
  - (c) vLLM #58439, `checkpoint_mapped`. Open, not in this base. A FULL graph
    captures its lookup, but it needs pageable memory access through the host
    page tables. It is validated on GB10 only; Thor support is unverified.
  - (d) move Mjolnir's slot-pool staging into `prepare_inputs`: (b) with a
    cache. That is a new mechanism and needs approval; worth it only if the
    memory is needed.
  - A fully device-side lookup over a disk table is impossible without a host
    read for the misses.
- **QSA:** nothing to build. Stock QSA is already a graph-safe decode, with
  metadata in persistent runner buffers. Mjolnir's scratch-gather decode needs
  a graph-safe rewrite before it can run in any FULL graph: a device-side
  scratch plan, and a fixed-capacity scratch sized at configuration. That is
  a separate project. Until then, keep it off whenever FULL graphs are on.
  - **Proposed one-line fix** (needs approval; `qsa_impl.py` is being edited
    elsewhere): at `qsa_impl.py:541-548`, take `self._stock_forward(...)`
    under capture instead of `output.zero_()`. The stock path is graph-safe,
    and the eager breakable path never reaches this branch: `add_eager` ends
    the capture segment before it runs the op. A FULL graph would then
    capture the correct stock kernel instead of zeros.

## 3. FULL_DECODE_ONLY / FULL_AND_PIECEWISE with MTP

Both work. They differ only in prefill.

- **Target verify.** `get_decode_cudagraph_query_lens(K+1)` gives
  `{K+1: max_num_seqs}` (`vllm/config/vllm.py:779-795`). The manager captures
  one FULL graph per (requests n, q = K+1), keyed by `uniform_token_count`
  (`vllm/v1/worker/gpu/cudagraph_utils.py:338-361`). Spec decode with FULL
  decode requires `UNIFORM_BATCH` (`vllm/config/compilation.py:1662-1680`),
  which every builder meets. The QSA indexer builds with `require_uniform=True`
  and checks `num_decodes × decode_query_len == num_decode_tokens`
  (`nvidia/qsa_indexer.py:426-428`).
- **Drafter.**
  - Pass 0 (draft prefill over K+1) uses the target's mode and query lengths
    (`spec_decode/target_dependent_ar/speculator.py:43-51`), so it becomes
    FULL too. Today it is PIECEWISE with one QSA break.
  - Passes 1..K-1 take FULL_DECODE_ONLY whenever the target's decode mode is
    FULL (`spec_decode/autoregressive/speculator.py:42-73`), so
    `MJOLNIR_SPEC_STEP_DRAFT_FULL_CG=1` becomes redundant (harmless).
- **K = 5** keeps the existing `block-size: 1152` requirement; nothing new.
- **FULL_DECODE_ONLY** runs prefill and mixed batches eagerly, about 15 ms
  more TTFT on short prompts and noise on 8K chunks. The breakable PIECEWISE
  runner is not built (`cudagraph_utils.py:228-231`).
- **Recommended: `FULL_AND_PIECEWISE`** (vLLM's default) with
  `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, so mixed batches keep the breakable
  PIECEWISE graphs. Under either mode the Mjolnir slot pool fails at decode
  capture (loud).

## 4. Expected gain (estimate; only `mjolnir bench` settles it)

| per decode step (K = 1, one sequence) | PIECEWISE + slot pool (today) | FULL_AND_PIECEWISE + GPU table |
|---|--:|--:|
| GPU busy (≈ 4.4 GB/step at ≈ 245 GB/s, ≈ 80 % busy) | ≈ 22 ms | ≈ 21.5 ms (no gaps between ≈ 44 segments) |
| host: target forward | ≈ 7–13 ms (43 eager breaks + 44 replays; Flash-Next: 51 breaks ≈ 8–15 ms) | ≈ 0.05 ms (one replay) |
| host: metadata, sample, drafter, bookkeeping | ≈ 4–6 ms | ≈ 3–5 ms |
| PLE wait (host blocked until the GPU has this step's ids) | GPU idle 0–1 ms on cache hits, 2.5–3.5 ms on new content (Flash-Next measured) | none |
| **step** | **≈ 23–26 ms**, GPU-bound with a thin host margin; host-bound under any jitter | **≈ 21.5–22.5 ms**, GPU-bound, host ≈ 4 ms fully overlapped |

- **Expected:** ≈ +5–15 % decode tok/s while today's step is GPU-bound;
  up to ≈ 1.3–1.5× if it turns out host-bound.
- **Why this outweighs Flash-Next's "≤ 0.45 ms" estimate**
  (FLASH-NEXT-SPEED-PLAN): there the GPU step was ≈ 45 ms and the host ran
  13–17 ms ahead. Qwen4's GPU step is about half as long while its host work
  shrinks only by 40/48, so the margin is mostly gone.
- **Other effects:**
  - Each step frees ≈ 10–15 ms of the main thread's CPU time on Thor's ARM
    cores.
  - Concurrency > 1 later costs no extra host time per layer.
  - A separate A/B arm isolates the PLE wait (see below).

## 5. Recipe and validation

**Config delta** (a new arm such as `FP8_SFP8_FG`, or FP8_SFP8 itself):

```yaml
engram-config:
  cpu_offload: false        # GPU-resident table, inside the share (never pinned host)
compilation-config:
  cudagraph_mode: FULL_AND_PIECEWISE
  cudagraph_num_of_warmups: 5
gpu-memory-utilization: 0.80   # 0.75 also fits; check the KV-token log line
```

`.env` changes:
- drop `MJOLNIR_PLE_DISK_PREFETCH` and `MJOLNIR_PLE_DISK_CACHE_GB`;
- keep `VLLM_USE_BREAKABLE_CUDAGRAPH=1`;
- `MJOLNIR_SPEC_STEP_DRAFT_FULL_CG` is optional;
- **`MJOLNIR_ATTN_QSA` must stay unset.**

`tests/cli/test_qwen4exp_configs.py::test_ple_cache_comes_with_disk_offload`
still holds. A natural sibling test: FULL decode mode ⇒ engram
`cpu_offload: false`, no `MJOLNIR_PLE_DISK_CACHE_GB`, no `MJOLNIR_ATTN_QSA`.

**A/B on Thor** (one sequence, the same prompts, greedy):
1. Today's FP8_SFP8.
2. PIECEWISE with `cpu_offload: false` (isolates the PLE wait).
3. FULL_AND_PIECEWISE with `cpu_offload: false`.

Compare tok/s, the step time, the KV-token line, the "Capturing CUDA graphs
(FULL)" log line, and greedy outputs. They should be identical across all
three arms: the same FP8 rows and the same kernels and shapes.

**CPU canary** (no GPU; re-run at every base bump):

```bash
docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void \
  -v "$PWD/docker/vllm-thor/qwen4-fullgraph:/c:ro" --entrypoint python3 \
  narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4 -I /c/check_fullgraph_preconditions.py
```

It checks the `UNIFORM_BATCH` builders, the eager-break semantics under
FULL and PIECEWISE, that the GPU PLE table has no breaks, the
`cpu_offload` default, that the slot pool refuses a FULL capture, and the
K+1 query lengths. It also reports the `MJOLNIR_ATTN_QSA` zero-fill hazard.
2026-12-04 on the image above: 17/17 PASS, and the hazard reported.

## Risks

- **`MJOLNIR_ATTN_QSA=1` with any FULL graph**, the drafter included:
  silently wrong attention (zeros). Keep it off, or apply the one-line fix
  above.
- **Forgetting `cpu_offload: false`** gives the default pinned-host table:
  ≈ 32 GiB outside the share, the GB10 freeze class.
- **First FULL capture of the QSA indexer and `persistent_topk` on sm_110.**
  Today those run eagerly; upstream captures them on SM100. Greedy equality
  against arm 1 covers it.
- **max-num-seqs > 1** adds padded uniform-decode graphs. This analysis is
  for one sequence; check the padded-request handling (`visible_blocks`,
  `seq_lens` of zero) before raising it.
- **The checkpoint snapshot on Thor is incomplete**
  (`~/thor-hf-cache/hub/.../4d35041f...`: 22 of 33 shards, 39 GB). The PLE
  shards are all present.

Digest check: config-only change of an existing opt-in serving arm, no new
mechanism; the `qsa_impl` fix and option (d) are proposals that need approval;
the canary is a test, not runtime machinery.
