"""``Qwen4ExpQSAMjolnirImpl.forward`` under CUDA graph capture.

Defect (fixed): under ``torch.cuda.is_current_stream_capturing()`` the
scratch-gather impl used to ``output.zero_(); return output``. That only holds
in a breakable PIECEWISE graph, where the layer is an eager break and runs
eagerly at replay. In a FULL graph (incl. the MTP drafter's FULL decode
graphs, ``MJOLNIR_SPEC_STEP_DRAFT_FULL_CG=1``) the captured zero-fill is what
replays: silently wrong attention. The fix runs the stock (graph-safe) path
under capture with the same arguments.

The stock base class and the indexer metadata are stand-ins, so this is a
host test (torch on CPU, no CUDA, no CUTLASS, no vLLM).

    python -m pytest -q tests/kernel/test_qsa_impl_capture.py
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

# qsa_impl imports the tcgen05 runner (CUTLASS DSL) at module level; the
# paths under test never reach it.
if "mjolnir.arch.thor.runner" not in sys.modules:
    try:
        import mjolnir.arch.thor.runner  # noqa: F401
    except Exception:  # noqa: BLE001 - no cutlass on this host
        _runner = types.ModuleType("mjolnir.arch.thor.runner")
        _runner.T5DecodeRunner = object
        sys.modules["mjolnir.arch.thor.runner"] = _runner

from mjolnir import qsa_impl  # after the runner stand-in

HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE = 4, 1, 8, 16
SENTINEL = 3.0  # what the stock stand-in writes into ``output``


class _StockQSAImpl:
    """Stand-in for vLLM's ``Qwen4ExpQSAImpl``: the 0.34+ ctor, and a forward
    that records its arguments and writes SENTINEL into ``output``."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, kv_cache_dtype):
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.stock_calls = []

    def forward(self, layer, query, kv_cache, attn_metadata, output, **kw):
        self.stock_calls.append((layer, query, kv_cache, attn_metadata, output, kw))
        output.fill_(SENTINEL)
        return output


@pytest.fixture
def impl(monkeypatch):
    """A Mjolnir impl built over the stand-in base (fp8 cache, decode), with
    this step's indexer metadata (one request) behind the forward context."""
    stock_qsa = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa")
    stock_qsa.Qwen4ExpQSAImpl = _StockQSAImpl
    for name in ("vllm", "vllm.models", "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.nvidia"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.model", types.ModuleType("model"))
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.nvidia.qsa", stock_qsa)
    monkeypatch.setattr(qsa_impl, "_IMPL_CLASS", None)
    indexer_md = types.SimpleNamespace(seq_lens=torch.tensor([10], dtype=torch.int32))
    monkeypatch.setattr(qsa_impl, "_indexer_metadata", lambda layer: indexer_md)
    cls = qsa_impl.build_impl_class()
    layer = types.SimpleNamespace(
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        scaling=HEAD_DIM**-0.5,
        num_kv_heads=KV_HEADS,
        kv_cache_dtype="fp8",
        layer_name="model.layers.0.self_attn",
    )
    return cls(layer), layer


def _decode_args(layer):
    """One decode row on the token API, shaped to pass every guard before the
    capture branch (fp8 HND pool, page size a multiple of the ratio)."""
    args = (
        layer,
        torch.zeros(1, HEADS, HEAD_DIM, dtype=torch.bfloat16),  # query
        torch.zeros(2, KV_HEADS, PAGE_SIZE, 2 * HEAD_DIM, dtype=torch.uint8),  # kv_cache
        types.SimpleNamespace(num_actual_tokens=1),  # attn_metadata
        torch.full((1, HEADS * HEAD_DIM), -7.0, dtype=torch.bfloat16),  # output
    )
    kw = {
        "token_to_req": torch.zeros(1, dtype=torch.int32),
        "use_prefill_config": False,
        "output_gate": torch.ones(1, HEADS * HEAD_DIM, dtype=torch.bfloat16),
    }
    return args, kw


def test_capture_runs_the_stock_path_not_a_zero_fill(impl, monkeypatch):
    mj, layer = impl
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    args, kw = _decode_args(layer)
    output = args[4]

    result = mj.forward(*args, **kw)

    assert len(mj.stock_calls) == 1
    *got_args, got_kw = mj.stock_calls[0]
    assert all(g is a for g, a in zip(got_args, args, strict=True))
    assert got_kw.keys() == kw.keys()
    assert all(got_kw[k] is v for k, v in kw.items())
    assert result is output
    # the captured (and in a FULL graph: replayed) output is the stock
    # attention, not zeros
    assert torch.equal(output, torch.full_like(output, SENTINEL))


class _ReachedScratchSelection(Exception):
    pass


def test_eager_decode_takes_the_scratch_path(impl, monkeypatch):
    """Outside capture the same step passes the capture branch and reaches the
    scratch path's selection (the next step needs the CUDA runner)."""
    mj, layer = impl
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def reached(*_a, **_k):
        raise _ReachedScratchSelection

    monkeypatch.setattr(mj, "_selection_rows", reached)
    args, kw = _decode_args(layer)

    with pytest.raises(_ReachedScratchSelection):
        mj.forward(*args, **kw)
    assert mj.stock_calls == []
