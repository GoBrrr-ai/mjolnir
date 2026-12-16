# Keep the start of a long prompt reusable after an edit

An exact repeat can hit the cache while a small edit near the end causes
almost the entire prompt to run again. A hybrid model may have retained
the final recurrent state but discarded the intermediate state needed to
resume before the edit.

## Check the running server

Choose a window you own. The probe waits for an idle server and sends three
one-token completions. It leaves the server running. The requests populate
the cache and can evict other entries. Start small and keep room for one
output token within the configured context length.

```bash
mjolnir bench prefix --dry-run
mjolnir bench prefix --length 16384 --edit 13000
mjolnir bench prefix --length 102400 --edit 82000 --json > prefix.json
```

Use the same `--model`, `--config` and `--port` as for `serve up`. The inputs
are synthetic token IDs. Each invocation starts with a new random prefix,
repeats it exactly, then changes one token at the zero-based `--edit`
position. The probe reads local prefix cache hit and query counters around
each request. It discards the run if the counters are missing or inconsistent
with one request per sample.

| Observation | What to check |
|---|---|
| The repeat has few hits | Check prefix caching, available cache blocks, eviction and request routing. Use one engine for this comparison. |
| The repeat has many hits and the edit has few | Check whether the hybrid cache keeps intermediate state. Try the retention setting below. |
| The edit reuses a prefix ending before the changed ID | Look for the last available aligned prefill boundary. Hits need not reach the edited position. |

## Compare retention intervals

Use an image whose `vllm serve --help=all` includes
`--prefix-cache-retention-interval`. For a hybrid cache, check the
**scheduler block size in tokens** for the selected model, cache dtypes
and speculative configuration. Choose a positive multiple of that size.
One block asks vLLM to retain eligible intermediate checkpoints. It cannot
create a checkpoint in the middle of a prefill chunk.

For example, the Qwen4-35B-A3B setup in
[PR #92](https://github.com/GoBrrr-ai/mjolnir/pull/92) with BF16 recurrent
state, FP8 KV and seven DFlash2 proposals used a 1,216-token alignment.
That value is specific to this layout. Recheck it when changing the model,
state precision or number of proposals. A smaller hash block alone cannot
restore discarded state.

Preview the two launches with the same model and config. Set `BLOCK` to
the alignment for **your** server.

```bash
mjolnir serve up --dry-run -- --enable-prefix-caching --prefix-cache-retention-interval 0
mjolnir serve up --dry-run -- --enable-prefix-caching --prefix-cache-retention-interval "${BLOCK:?set scheduler block size}"
```

On separate launches you control, run the same probe with each interval.
Compare the edited case and check the repeat as a control. Extra checkpoints
compete for cache space, so repeat the check under representative memory
pressure. Omit the override to restore the image's policy.

This probe reports cache reuse only. Verify answer freshness separately
by changing a value in a real prompt and asking for the replacement. Keep
the preceding token IDs stable, including chat templates and tool definitions.
For serving performance use the [gated benchmarks](e2e-vs-vllm.md).
