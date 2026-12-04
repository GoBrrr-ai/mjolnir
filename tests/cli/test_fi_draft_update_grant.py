"""The FlashInfer in-place draft-decode grant of
``thor-fused-draft-decode-fi-native-update.patch``, evaluated from the patch.

``update_draft_decode_metadata`` only advances a uniform single-token decode
plan. When the grant is claimed, the DFlash speculator skips its per-step
metadata rebuild before a FULL draft replay. A parallel (block) drafter has
1 + K queries per request, so with the grant claimed every replay read the
capture-time plan: the causal Qwen4-35B-A3B DFlash2 ran at 0.0 acceptance.
The grant must therefore stay off for any parallel drafter, causal or not.
It must stay on for the single-token fused draft loop (MTP/EAGLE) it was
written for.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

PATCH = Path(__file__).resolve().parents[2] / "docker/vllm-thor/patches/thor-fused-draft-decode-fi-native-update.patch"
HEAD = "self.supports_draft_decode_metadata_update = ("


def _grant_expr() -> str:
    """The right-hand side of the grant assignment, as the patch adds it."""
    added = [line[1:] for line in PATCH.read_text().splitlines() if line.startswith("+") and not line.startswith("+++")]
    start = next(i for i, line in enumerate(added) if line.strip() == HEAD)
    indent = len(added[start]) - len(added[start].lstrip())
    end = next(
        i
        for i in range(start + 1, len(added))
        if added[i].strip() == ")" and len(added[i]) - len(added[i].lstrip()) == indent
    )
    body = textwrap.dedent("\n".join(added[start : end + 1]))
    return body.split("=", 1)[1].strip()


def _grant(*, parallel: bool | None, non_causal: bool = False, upstream: bool = False):
    spec = None if parallel is None else NS(speculator_config=NS(parallel_drafting=parallel))
    builder = NS(
        supports_draft_decode_metadata_update=upstream,
        enable_cuda_graph=True,
        dcp_world_size=1,
        use_trtllm_decode_attention=False,
    )
    vllm_config = NS(attention_config=NS(use_non_causal=non_causal), speculative_config=spec)
    return eval(_grant_expr(), {}, {"self": builder, "vllm_config": vllm_config})


def test_single_token_drafter_keeps_the_grant():
    assert _grant(parallel=False) is True  # MTP / EAGLE fused draft loop
    assert _grant(parallel=None) is True  # no speculative config: unchanged


@pytest.mark.parametrize("non_causal", [False, True])
def test_parallel_drafter_never_claims_it(non_causal):
    # causal: the Qwen4-35B-A3B DFlash2 regression; non-causal: Inkling DFlash2
    assert _grant(parallel=True, non_causal=non_causal) is False


def test_upstream_trtllm_grant_is_untouched():
    assert _grant(parallel=True, upstream=True) is True
