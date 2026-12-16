"""Measure prefix reuse across a one-token edit without restarting the server."""

from __future__ import annotations

import json
import random
import urllib.request

from mjolnir_cli import gate
from mjolnir_cli.config import Settings


class PrefixError(RuntimeError):
    """The server could not isolate or complete the prefix probe."""


def _complete(s: Settings, ids: list[int], api_key: str | None) -> None:
    body = {"model": s.served_model, "prompt": ids, "temperature": 0, "max_tokens": 1, "add_special_tokens": False}
    request = urllib.request.Request(
        f"{s.base_url}/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            usage = json.load(response)["usage"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise PrefixError(f"completion failed for {s.served_model}: {e}") from e
    if not isinstance(usage, dict) or usage.get("prompt_tokens") != len(ids) or usage.get("completion_tokens") != 1:
        raise PrefixError("unexpected token counts from /completions, check the model context limit")


def _counters(url: str) -> dict:
    counters = gate.server_counters(url)
    if not counters or not {"prefix_queries", "prefix_hits", "generation_tokens"} <= counters.keys():
        raise PrefixError("missing vLLM prefix cache or generation counters, check /metrics and prefix caching")
    return counters


def probe(s: Settings, length: int, edit: int, api_key: str | None, timeout_s: float) -> list[dict]:
    # Use token IDs directly to prevent a text edit from shifting a token boundary.
    # A new first block on each run avoids warming the next run's baseline.
    rng = random.Random()
    ids = [rng.randrange(32, 127) for _ in range(length)]
    samples = []
    url = s.metrics_url
    if gate.server_load(url) is None:
        raise PrefixError(f"vLLM metrics unreachable at {url}")
    if gate.wait_for_idle(url, timeout_s=timeout_s) is None:
        raise PrefixError("timed out waiting for an idle server")
    before = _counters(url)
    for case, limit in (("fresh", 0), ("repeat", length), ("edited", edit)):
        if case == "edited":
            ids[edit] ^= 1
        _complete(s, ids, api_key)
        if gate.wait_for_idle(url, confirm=2, timeout_s=timeout_s) is None:
            raise PrefixError("server did not return to idle")
        after = _counters(url)
        hits = after["prefix_hits"] - before["prefix_hits"]
        queries = after["prefix_queries"] - before["prefix_queries"]
        generated = after["generation_tokens"] - before["generation_tokens"]
        if queries != length or generated != 1 or not 0 <= hits <= limit:
            raise PrefixError(
                f"{case}: unexpected counter deltas (queries={queries}, hits={hits}, generated={generated}). "
                "Check for other traffic, counter resets or disabled prefix caching."
            )
        samples.append({"case": case, "queried_tokens": int(queries), "cached_tokens": int(hits)})
        before = after
    return samples
