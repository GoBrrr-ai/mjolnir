<p align="center">
  <img src="assets/hero.webp" alt="Mjolnir — faster, bigger-context LLM serving at the edge: a dedicated decode kernel, a tuned vLLM image, one CLI" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/mjolnir-kernel/"><img src="https://img.shields.io/pypi/v/mjolnir-kernel?label=mjolnir-kernel&color=eb6834" alt="mjolnir-kernel on PyPI"></a>
  <a href="https://pypi.org/project/mjolnir-cli/"><img src="https://img.shields.io/pypi/v/mjolnir-cli?label=mjolnir-cli&color=2a78d6" alt="mjolnir-cli on PyPI"></a>
  <a href="https://hub.docker.com/r/narandill/mjolnir-vllm"><img src="https://img.shields.io/docker/v/narandill/mjolnir-vllm?label=docker&sort=semver&arch=arm64&color=1baf7a" alt="narandill/mjolnir-vllm on Docker Hub"></a>
  <img src="https://img.shields.io/badge/vLLM--blue" alt="vLLM ">
  <img src="https://img.shields.io/badge/platforms-Jetson%20Thor%20%C2%B7%20Orin%20%C2%B7%20DGX%20Spark-76b900" alt="Supported platforms: Jetson AGX Thor, Jetson Orin, DGX Spark">
  <a href="https://github.com/GoBrrr-ai/mjolnir/actions/workflows/ci.yml"><img src="https://github.com/GoBrrr-ai/mjolnir/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0">
</p>

<p align="center">
  ⭐ Star us on GitHub — it motivates us a lot!
</p>

<p align="center">
  <b><em>Mjölnir</em></b> — <em>faster, bigger-context LLM serving on <b>edge GPUs</b>: a dedicated decode kernel per platform, a tuned vLLM image that carries every kernel, and a CLI that serves, benchmarks and documents it.</em>
</p>

<p align="center">
  <a href="#-key-features">Features</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="docs/platforms/thor/README.md#end-to-end">Benchmarks</a> •
  <a href="https://GoBrrr-ai.github.io/mjolnir/">Interactive charts</a> •
  <a href="#supported-hardware">Platforms</a> •
  <a href="docs/platforms/thor/README.md#-kernel">Case study</a> •
  <a href="#contributing">Contributing</a>
</p>

## What is <img src="assets/emoji/mjolnir_emoji.png" alt="Mjölnir" width="26" align="absmiddle"> Mjolnir?

> *Mjölnir* is Old Norse for "Thor's hammer" — pronounced **"MYOL-nir"**.

**Mjolnir makes LLM serving on edge GPUs faster and roomier.** It is four things:

- a **decode-attention kernel per platform** — a CuTe DSL kernel on the Thor's `tcgen05` tensor cores, an `mma.sync` kernel on the Orin — each written for its exact chip;
- a **6-bit `e2m3` KV cache** for vLLM — 25% fewer bytes than fp8 at near-fp8 accuracy;
- a **patched vLLM image** that carries all of it; and
- a **CLI** that serves models from YAML configs and benchmarks every claim.

```bash
mjolnir serve up    # or: vllm serve <model> --attention-backend MJOLNIR
```

Why any of this helps: **every generated token re-reads the whole KV cache** — on an edge GPU, decode speed is a memory problem. Stock vLLM reads bf16 (twice the bytes) or, at best, fp8; Mjolnir reads less, tuned per chip. The per-board story: [Supported Hardware](#supported-hardware).

## <img src="assets/emoji/mjolnir_emoji.png" alt="" width="26" align="absmiddle"> Key Features

<p align="center">
<img src="assets/benchmarks/thor/Qwen3.8-27B/opening-thor-infographic.svg" alt="Mjolnir image vs the official vLLM image — end-to-end decode and prefill" width="100%">
</p>

<details>
<summary>How the % and × here are calculated</summary>

- **Throughput** (decode, prefill — tokens/s, higher is better): change = (Mjolnir − official) ÷ official × 100. `+57%` = 1.57× the tokens per second. On the infographic a change of +100% or more is written as the multiple Mjolnir ÷ official (`+200%` = `3×`).
- **Latency** (TTFT, ITL — milliseconds, lower is better): change = (Mjolnir − official) ÷ official × 100, so a negative value is a **latency reduction**: `−27%` = 27% fewer milliseconds. It is *not* the reciprocal speedup official ÷ Mjolnir − 1, which reads larger for the same pair.
- **Worked example** (Jetson AGX Thor, 4K context, 1 request): TTFT 2,253 → 1,983 ms: (1,983 − 2,253) ÷ 2,253 × 100 = **−12.0%** (a latency reduction of 12.0%). The reciprocal speedup would be 2,253 ÷ 1,983 = 1.14× (+13.6%) — the same measurement, a different convention.
- **Values**: the mean over the measured runs per cell (6 measured after 2 warm-ups, llama-benchy): decode = generated tokens ÷ generation time per request (summed over requests at higher concurrency), prefill = prompt tokens ÷ prompt-processing time, TTFT = time to the first content token, ITL = 1000 ÷ the per-request decode rate.
- **Colors**: green = better by at least 3%, grey = within ±3% (`E2E_NOISE_PCT`), red = worse by at least that. With speculative decoding a single decode cell moves more between runs (acceptance depends on the prompt), so repeat (`--repeat`) before reading a few-% difference.

</details><br />

<table width="100%">
  <tr>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🚀&nbsp;<a href="docs/platforms/thor/README.md#end-to-end">Faster decode</a></h3>
      <p><b>+54% tokens/s</b> vs the official vLLM image. MTP with <b>5 draft tokens</b>: an fp8 lm_head and a 64K draft vocabulary.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>⏱️&nbsp;<a href="docs/platforms/thor/README.md#end-to-end">Faster prompts</a></h3>
      <p><b>+153%</b> prefill throughput, <b>−12%</b> time to first token.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🧠&nbsp;<a href="docs/platforms/thor/kernel/kv-cache-size.md">More context per GB</a></h3>
      <p>The 6-bit <code>e2m3</code> KV cache holds 25% fewer bytes per token, so more tokens in the same memory.</p>
      <br>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🎯&nbsp;<a href="docs/platforms/thor/kernel/accuracy.md">Same accuracy</a></h3>
      <p>Tool calling within <b>±3.6 points</b> of the stock FlashInfer fp8 baseline.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🖥️&nbsp;<a href="docs/cli.md">CLI</a></h3>
      <p>One command surface for the whole repo: <code>serve</code> · <code>bench</code> · <code>verify</code> · <code>calibrate</code> · <code>plot</code>.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>📄&nbsp;<a href="configs/Qwen/Qwen3.8-27B/README.md">Models as Code</a></h3>
      <p>Each model is a YAML file of serve flags. <code>mjolnir serve up</code> does the rest.</p>
      <br>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🧪&nbsp;<a href="docs/faq/fp6-kv.md">Calibrated per model</a></h3>
      <p>KV-cache scales and the draft vocabulary come from <code>mjolnir calibrate</code> and ship next to the config.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>📊&nbsp;<a href="docs/methodology/benchmarking.md">Benchmarks you can rerun</a></h3>
      <p>Kernel, serving and accuracy benches in one CLI, raw JSON for every table, chart and number on this page.</p>
      <br>
    </td>
    <td width="33%" valign="top" align="center">
      <br>
      <h3>🔬&nbsp;<a href="docs/faq/autoresearch.md">Autoresearch</a></h3>
      <p>An agent loop proposes, tests and logs kernel experiments; every try leaves data behind.</p>
      <br>
    </td>
  </tr>
</table>

## Quickstart

> [!IMPORTANT]
> Requirements: a supported board — <img src="assets/emoji/mjolnir_thor_emoji.png" alt="" width="20" align="absmiddle"> Jetson AGX Thor (JetPack 7.x), <img src="assets/emoji/mjolnir_orin_emoji.png" alt="" width="20" align="absmiddle"> Jetson Orin (JetPack 7.2.1+) or <img src="assets/emoji/mjolni_spark_emoji.png" alt="" width="20" align="absmiddle"> DGX Spark (DGX OS + CUDA 13), see [Supported Hardware](#supported-hardware) — with Docker + the NVIDIA Container Toolkit, and [`uv`](https://docs.astral.sh/uv/).

```bash
# the CLI (the package is mjolnir-cli; the command is `mjolnir`)
uv tool install mjolnir-cli

# one-time: Jetson host setup for stable numbers (clocks, power mode, fans, swap)
mjolnir hw setup

# serve: the active model's default config on the Mjolnir image, --attention-backend MJOLNIR, port 6001
mjolnir serve up
```

```bash
curl -s http://localhost:6001/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "Qwen/Qwen3.8-27B", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}'
```

**Use the image directly** (any model, any vLLM flags):

```bash
docker run --rm -it --gpus all --ipc host -p 8000:8000 \
  narandill/mjolnir-vllm <model> --kv-cache-dtype fp8 --attention-backend MJOLNIR
```

## Supported Hardware

Mjolnir is detection-first: the CLI resolves the host platform (never a silent
guess), every platform gets [its own page](docs/platforms/README.md) and — once
kernel results exist for its headline model — its own kernel case study.

<table width="100%">
  <thead>
    <tr><th width="25%"></th><th align="center" width="25%"><center><a href="docs/platforms/thor/README.md"><img src="assets/emoji/mjolnir_thor_emoji.png" alt="Jetson AGX Thor" width="72"><br><strong>Jetson AGX Thor</strong></a></center></th><th align="center" width="25%"><center><a href="docs/platforms/spark/README.md"><img src="assets/emoji/mjolni_spark_emoji.png" alt="DGX Spark" width="72"><br><strong>DGX Spark</strong></a></center></th><th align="center" width="25%"><center><a href="docs/platforms/orin/README.md"><img src="assets/emoji/mjolnir_orin_emoji.png" alt="Jetson Orin" width="72"><br><strong>Jetson Orin</strong></a></center></th></tr>
  </thead>
  <tbody>
    <tr><td align="center"><strong>status</strong></td><td align="center">✅ supported</td><td align="center">⏳ research</td><td align="center">✅ supported</td></tr>
    <tr><td align="center"><strong>kernel</strong></td><td align="center"><a href="docs/platforms/thor/README.md#-kernel">case study</a></td><td align="center">—</td><td align="center"><a href="docs/platforms/orin/README.md#-kernel">case study</a></td></tr>
    <tr><td align="center"><strong>host requirements</strong></td><td align="center">JetPack 7.x</td><td align="center">DGX OS + CUDA 13</td><td align="center">JetPack 7.2.1+</td></tr>
  </tbody>
</table>

## Measured Models

<table width="100%">
  <thead>
    <tr><th align="left" width="25%">model</th><th align="center" width="25%"><center><a href="docs/platforms/thor/README.md"><img src="assets/emoji/mjolnir_thor_emoji.png" alt="" width="20" align="absmiddle"> <strong>Jetson AGX Thor</strong></a></center></th><th align="center" width="25%"><center><a href="docs/platforms/spark/README.md"><img src="assets/emoji/mjolni_spark_emoji.png" alt="" width="20" align="absmiddle"> <strong>DGX Spark</strong></a></center></th><th align="center" width="25%"><center><a href="docs/platforms/orin/README.md"><img src="assets/emoji/mjolnir_orin_emoji.png" alt="" width="20" align="absmiddle"> <strong>Jetson Orin</strong></a></center></th></tr>
  </thead>
  <tbody>
    <tr><td align="left"><a href="configs/Qwen/Qwen3.8-27B/README.md">Qwen3.8-27B</a></td><td align="center"><span title="NVFP4_MJOLNIR_E2M3_LMH8_VT64K">✅ 40.7 t/s</span></td><td align="center">✅</td><td align="center"><span title="AWQ_MJOLNIR_VT64K">✅ 24.3 t/s</span></td></tr>
    <tr><td align="left"><a href="configs/Qwen/Qwen4-35B-A3B/README.md">Qwen4-35B-A3B</a></td><td align="center"><span title="NVFP4_SFP8_DFLASH2_FG">✅ 74.9 t/s</span></td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="configs/nvidia/Qwen3.6-35B-A3B/README.md">Qwen3.6-35B-A3B</a></td><td align="center"><span title="NVFP4_MJOLNIR_E2M3">✅ 126.2 t/s</span></td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="configs/nvidia/Qwen3.8-Flash-Next/README.md">Qwen3.8-Flash-Next</a></td><td align="center"><span title="NVFP4_SFP8">✅ 40.5 t/s</span></td><td align="center">—</td><td align="center">—</td></tr>
    <tr><td align="left"><a href="configs/thinkingmachines/Inkling-2-Mini/README.md">Inkling-2-Mini</a></td><td align="center"><span title="NVFP4_FP8KV_DFLASH2_FP8D">✅ 70.7 t/s</span></td><td align="center">—</td><td align="center">—</td></tr>
  </tbody>
</table>

> <sub>✅ serves natively · ❌ every config targeting it is unavailable · — no config targets it · t/s = decode tokens/s at 1 request / 0 context, the fastest config's latest run (hover a cell for it) · from [benchmarks/history.jsonl](benchmarks/history.jsonl)</sub>

### Model Configs

**A served model is a file, not a command line.** Each config is the `vllm serve` flags as YAML — model, quantization, KV-cache dtype, attention backend, speculative decoding, context length — one directory per config under `configs/<vendor>/<model>/`, with everything the variant needs beside it: a `.env` sidecar for what YAML cannot carry (the fp8 lm_head, the draft vocabulary) and the model's calibration files. A whole model directory:

```bash
configs/Qwen/Qwen3.8-27B/
├── NVFP4_MJOLNIR_E2M3_LMH8_VT64K/          # attention-backend: MJOLNIR · kv-cache-dtype: fp6_e2m3 · MTP, 5 drafts
│   ├── config.yaml
│   └── .env                           # MJOLNIR_LM_HEAD=fp8 · MJOLNIR_DRAFT_VOCAB={configs}/draft_vocab.json
├── NVFP4/
│   └── config.yaml                    # the stock FlashInfer baseline, same model and limits
├── kv_scales/e2m3.json                # per-channel KV scales (mjolnir calibrate)
└── draft_vocab.json                   # the drafter's vocabulary (mjolnir calibrate --draft-vocab)
```

```bash
mjolnir model use                               # pick the model and config (interactive)
mjolnir serve up --config NVFP4_MJOLNIR_E2M3    # or serve one explicitly
```

- **One file per variant** — an A/B is two configs, not two shell histories: `mjolnir bench ab --backends NVFP4,NVFP4_MJOLNIR_E2M3_LMH8_VT64K`.
- **The same config everywhere** — `serve`, `bench`, `verify` and `calibrate` read the same YAML and `.env`, so a benchmark measures exactly what you serve.
- **Yours without forking** — drop configs into `~/.local/share/mjolnir/configs/` (same layout); they appear next to the repo's.

More: [adding a model config](docs/faq/new-model-config.md) · [the default model and config](docs/faq/default-model-quant.md) · [serving](docs/faq/serve-server.md) · [which setting wins](docs/faq/settings-precedence.md) · [fp6 KV and calibration](docs/faq/fp6-kv.md).

## The CLI

```bash
mjolnir                                      # help + next steps
mjolnir serve [up|down|status|logs]          # the vLLM container on the Mjolnir image
mjolnir model | image                        # pick the active model config / vLLM image
mjolnir calibrate [--draft-vocab]            # fp6 KV-cache scales (and the drafter's vocabulary) per model
mjolnir verify <stage>                       # kernel correctness + ncu benchmarks -> benchmarks/raw/verify
mjolnir verify bench | all                   # every benchmark stage (all = + correctness)
mjolnir verify show | list                   # re-print saved results
mjolnir bench e2e | compare                  # official vLLM image vs Mjolnir: decode, prefill, TTFT, ITL
mjolnir bench perf | ab | accuracy           # serving benchmarks, A/B legs, model quality
mjolnir plot --readme [--site DIR]           # charts + README + docs (+ the interactive site) from raw data
mjolnir autoresearch [init|run|ledger]       # the autonomous kernel-research loop
mjolnir gate | hw | litellm | perses         # clean-window gate, Thor host setup, side stacks
```

Every command, sub-command and option, with defaults: **[the CLI reference](docs/cli.md)** — generated from the commands themselves; `mjolnir <command> --help` prints the same.

## Contributing

**Mjolnir** is meant to be a **community case study**: every claim is reproducible with one command, and every experiment — kept or discarded — leaves raw data behind.

- **Run the benchmarks on your Thor** — `mjolnir verify bench` writes JSON you can open a PR with; the README, docs and charts re-render from it.
- **Try a kernel idea** — change `src/mjolnir/mjolnir/arch/thor/` (the Thor kernel family), prove it with `mjolnir verify correctness` and an `mjolnir verify ab --variants ...` run, and send the raw result with the PR.
- **Let the agents try** — `mjolnir autoresearch run` drives an OpenCode research loop (web + arXiv research, implementation, debugging) where every experiment is logged on [the ledger](research/README.md).
- Guidelines: [CONTRIBUTING.md](.github/CONTRIBUTING.md) · [docs index](docs/README.md).

## Repository layout

```
├── src/
│   ├── mjolnir/                the kernel package (PyPI: mjolnir-kernel, import `mjolnir`)
│   │   └── mjolnir/            arch/{thor,orin}/ (kernel families) · runner.py · backend.py
│   └── mjolnir-cli/            the CLI package (PyPI: mjolnir-cli, command `mjolnir`)
│       └── mjolnir_cli/        verify/ · charts.py · readme.py · autoresearch.py · serve/bench/...
├── docker/vllm-thor/           the image: Dockerfile, patches/, apply/verify gates, PATCHES.md
├── configs/                    model configs (NVFP4_MJOLNIR_E2M3_LMH8_VT64K default, NVFP4 = FlashInfer, NVFP4_FA2)
├── benchmarks/raw/verify/      raw verify results (one JSON per stage run) — the charts' only input
├── assets/benchmarks/          generated charts (SVG; the hero banners stay JPEG)
├── docs/platforms/             per-platform pages + the kernel case studies (rendered)
├── research/                   the autoresearch program + ledger
└── .opencode/                  OpenCode agents (autoresearch, researchers, engineer, debugger)
```

## Security

The served API is unauthenticated; expose it deliberately. See [SECURITY.md](.github/SECURITY.md).

## License

Mjolnir is open source under the [Apache License 2.0](LICENSE) — the license of vLLM and FlashInfer, which it builds on — with one exception: the kernel, [`src/mjolnir/mjolnir/arch/thor/decode.py`](src/mjolnir/mjolnir/arch/thor/decode.py), is derived from an NVIDIA CUTLASS CuTe DSL example and stays under that example's **BSD-3-Clause** license, with NVIDIA's notice kept at the top of the file.

### Third-party
Third-party code, the vLLM / FlashInfer / FlashAttention files the image patches, and what the [`narandill/mjolnir-vllm`](https://hub.docker.com/r/narandill/mjolnir-vllm) image redistributes are listed in [NOTICE](NOTICE).

---

<br />

<p align="center"><sub><img src="assets/emoji/mjolnir_emoji.png" alt="Mjölnir" width="20" align="absmiddle"> Mjölnir — built on and for the edge ❤️.</sub></p>
<p align="center"><sub>Generated from <code>README.md.j2</code> by <code>mjolnir plot --readme</code>.</sub></p>
