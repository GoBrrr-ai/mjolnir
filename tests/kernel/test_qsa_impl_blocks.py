"""``mjolnir.qsa_impl.block_selection_rows``: the block-ID selection API of the
Qwen4 MoE base (vLLM #71659 and later) turned into the scratch-gather's
per-row block lists, checked against the stock token expansion
(``ops/qsa_indexer.qsa_selected_tokens``: the selected complete blocks plus
the open group's causal tail). Host torch only.

    python -m pytest -q tests/kernel/test_qsa_impl_blocks.py
"""

from __future__ import annotations

import sys
import types

import torch

# qsa_impl imports the tcgen05 runner (CUTLASS DSL) at module level; the
# selection helper needs neither, so a stand-in keeps this a host test.
if "mjolnir.arch.thor.runner" not in sys.modules:
    try:
        import mjolnir.arch.thor.runner  # noqa: F401
    except Exception:  # noqa: BLE001 - no cutlass on this host
        _runner = types.ModuleType("mjolnir.arch.thor.runner")
        _runner.T5DecodeRunner = object
        sys.modules["mjolnir.arch.thor.runner"] = _runner

from mjolnir import qsa_impl
from mjolnir.arch.thor import qsa

RATIO = qsa.IndexerSpec().ratio


def _stock_tokens(blocks: list[int], position: int, block_topk: int) -> set[int]:
    """The stock kernel's visible tokens of one row (qsa_selected_tokens)."""
    seq_len = max(position + 1, 0)
    visible = seq_len // RATIO
    tokens = set()
    for b in blocks[: min(visible, block_topk)]:
        if b >= 0:
            tokens.update(range(b * RATIO, b * RATIO + RATIO))
    tokens.update(range(visible * RATIO, seq_len))
    return tokens


def _covered(sel_row: torch.Tensor, seq_len: int) -> set[int]:
    tokens = set()
    for b in sel_row.tolist():
        if b >= 0:
            tokens.update(t for t in range(b * RATIO, b * RATIO + RATIO) if t < seq_len)
    return tokens


def test_block_rows_match_the_stock_expansion():
    block_topk = 6
    rows = [
        ([3, 0, 7, -1, -1, -1], 33),  # tail of 2 (seq_len 34)
        ([1, 2, -1, -1, -1, -1], 11),  # no tail (seq_len 12 = 3 blocks)
        ([0, -1, -1, -1, -1, -1], 1),  # only the open group's tail
    ]
    ids = torch.tensor([r for r, _ in rows], dtype=torch.int32)
    pos = torch.tensor([p for _, p in rows], dtype=torch.int64)
    sel, lens = qsa_impl.block_selection_rows(ids, pos, len(rows), RATIO)
    assert lens.tolist() == [p + 1 for _, p in rows]
    eff = qsa.effective_seq_lens(sel, lens, qsa.IndexerSpec())
    for i, (blocks, p) in enumerate(rows):
        want = _stock_tokens(blocks, p, block_topk)
        assert _covered(sel[i], p + 1) == want
        assert int(eff[i]) == len(want)
        row = [b for b in sel[i].tolist() if b >= 0]
        assert row == sorted(set(row))


def test_padding_row_is_inert():
    ids = torch.tensor([[0, -1]], dtype=torch.int32)
    assert qsa_impl.block_selection_rows(ids, torch.tensor([-1]), 1, RATIO) is None
