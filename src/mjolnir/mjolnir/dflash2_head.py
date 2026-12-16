"""A cheaper DFlash2 candidate pass; the target's head is left untouched.

DFlash2 (``qwen3_dflash2.DFlash2Qwen3ForCausalLM.compute_candidates``) picks
its top-16 candidates per draft row by projecting the drafter's hidden states
through the target's full BF16 head (on Inkling 2 Mini 201,024 x 2,304,
0.93 GB, read on every decode step). ``MJOLNIR_DFLASH2_CANDIDATE_HEAD``
replaces only that pass with a two-stage one:

1. shortlist: an e4m3 per-row copy of the head (``fp8``: every row, +0.46 GB)
   or of a VocabTrim subset of it (``vt``: the ids of
   ``MJOLNIR_DFLASH2_CANDIDATE_VOCAB``, first ``..._VOCAB_SIZE``, default
   65536, +0.15 GB) gives the top ``2 x top_k`` ids;
2. rescore: those ids' BF16 rows (a gather of 32 rows per draft row) are
   multiplied in fp32 by default, then the best ``top_k`` are returned in
   the stock pass's logits dtype before scaling.

On Thor, ``MJOLNIR_DFLASH2_BF16_RESCORE=1`` uses a BF16 batched row-vector
product for BF16 inputs, weights and logits. The original FP32 product
can round differently from the full BF16 projection on shared ids and
trip the value check. Both paths must pass the same startup checks.

The candidate ids are full target-vocabulary ids (the selector codebooks and
the draft-logits cache are indexed by them) and the unary values are the
stock pass's values for the same ids, so the walk and the rejection read the
same distribution as before. Only the candidate set can differ: where the
fp8 shortlist misses a true top-16 token (rare: a 32-wide shortlist for a
16-wide pick), or, with ``vt``, where a true top-16 token is outside the kept
vocabulary. Rejection sampling stays exact either way; only acceptance moves.

Self-gating like ``mjolnir.lmhead``: nothing happens unless the env is set;
any check that fails logs a warning and leaves the stock pass in place.

Inspired by the draft-only INT8 weight copies of the runtimenotes GB10 recipe
(runtimenoteslabs/home-ai-lab, after sxuff's INT8 GEMV) and built on this
package's fp8 head (``mjolnir.lmhead.quantize_rows``) and VocabTrim; the
shortlist-then-exact-rescore pass is new here.
"""

from __future__ import annotations

import logging
import os

import torch

from . import lmhead

_log = logging.getLogger("vllm.mjolnir")

ENV = "MJOLNIR_DFLASH2_CANDIDATE_HEAD"  # fp8 | vt
ENV_BF16_RESCORE = "MJOLNIR_DFLASH2_BF16_RESCORE"
ENV_VOCAB = "MJOLNIR_DFLASH2_CANDIDATE_VOCAB"  # vt: a mjolnir.draft_vocab/1 file
ENV_VOCAB_SIZE = "MJOLNIR_DFLASH2_CANDIDATE_VOCAB_SIZE"  # vt: kept ids (default 65536)
SHORTLIST = 2  # shortlist width = SHORTLIST x top_k
MAX_BM = 64  # rows per kernel launch (one weight pass per launch)
# BLOCK_M -> (BN, BK, warps, stages): a Thor tile sweep's winners at N=201024,
# K=2304 (2026-11-29; the head's tiles at BLOCK_M 32 ran 2.78 vs 2.08 ms).
# BLOCK_M 16 keeps the head's own tiles (lmhead._head_tiles), which won there.
_TILES = {32: (128, 256, 4, 4), 64: (64, 128, 4, 4)}


def mode() -> str:
    return os.environ.get(ENV, "").strip().lower()


def fp8_scores(x: torch.Tensor, w8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x [M, K] bf16 @ (w8 * scale)^T -> [M, N] fp32, one weight pass per 64 rows.

    The head kernel of ``mjolnir.lmhead`` with an fp32 output (no bf16 rounding
    of the logits) and BLOCK_M sized to M, so up to 64 rows (8 requests x 7
    drafts) stream the weight once instead of once per 16 rows."""
    M, K = x.shape
    N = w8.shape[0]
    out = torch.empty(M, N, dtype=torch.float32, device=x.device)
    for m0 in range(0, M, MAX_BM):
        xm = x[m0 : m0 + MAX_BM]
        mm = xm.shape[0]
        bm = 16 if mm <= 16 else 32 if mm <= 32 else 64
        bn, bk, warps, stages = _TILES.get(bm) or lmhead._head_tiles()
        lmhead._fp8_head_kernel[(lmhead.triton.cdiv(N, bn), 1)](
            xm, w8, scale, out[m0:], mm, N, K, xm.stride(0), out.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=warps, num_stages=stages,
        )  # fmt: skip
    return out


def _shortlist_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    try:  # vLLM's own vocab top-k (FlashInfer radix, ~2x torch.topk)
        from vllm.model_executor.layers.logits_processor import _topk
    except Exception:  # noqa: BLE001 - an older vLLM
        _topk = None
    if _topk is not None:
        return _topk(scores, k)[1].to(torch.int64)
    return torch.topk(scores, k, dim=-1)[1]


class CandidateHead:
    """The two-stage candidate pass (see the module docstring)."""

    def __init__(self, lm_head, lp, top_k: int, w8, scale, kept_ids=None, *, bf16_rescore: bool = False):
        self.bf16_rescore = bf16_rescore
        self.lm_head = lm_head  # the shared BF16 head: read live, never copied
        self.lp = lp
        self.top_k = top_k
        self.w8 = w8
        self.scale = scale
        self.kept_ids = kept_ids  # vt: shortlist row -> target id; None = identity
        self.width = min(SHORTLIST * top_k, w8.shape[0])

    def __call__(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.lm_head.weight
        h = hidden_states.reshape(-1, hidden_states.shape[-1]).to(w.dtype).contiguous()
        sl = _shortlist_topk(fp8_scores(h, self.w8, self.scale), self.width)
        if self.kept_ids is not None:
            sl = self.kept_ids[sl]
        rows = w.index_select(0, sl.reshape(-1)).view(*sl.shape, -1)  # [M, width, K]
        head_dtype = self.lp.head_dtype
        if (
            self.bf16_rescore
            and hidden_states.dtype == w.dtype == torch.bfloat16
            and head_dtype in (None, torch.bfloat16)
        ):
            # Same operand order as the stock hidden @ weight.T. Avoid
            # expanding the gathered [M, width, K] rows to FP32.
            exact = torch.bmm(h[:, None, :], rows.transpose(1, 2))[:, 0]
        else:
            exact = torch.bmm(rows.float(), h.float().unsqueeze(-1)).squeeze(-1)
        if head_dtype is None or head_dtype == hidden_states.dtype:
            exact = exact.to(hidden_states.dtype)  # the stock pass's logits dtype
        values, sel = torch.topk(exact, self.top_k, dim=-1, sorted=True)
        ids = sl.gather(-1, sel)
        values = values.float()  # get_top_k_tokens' tail (return_log_probs=False)
        if self.lp.scale != 1.0:
            values = values * self.lp.scale
        if self.lp.soft_cap is not None:
            values = torch.tanh(values / self.lp.soft_cap) * self.lp.soft_cap
        return ids, values


def compare(head: CandidateHead, ref, x: torch.Tensor) -> tuple[float, float]:
    """(mean top-k set overlap, max |value diff| on shared ids) of ``head`` vs
    the stock pass ``ref(x) -> (ids, values)``."""
    ids, vals = head(x)
    rids, rvals = ref(x)
    hit = (ids[:, :, None] == rids[:, None, :]).float()  # [M, k, k]
    overlap = float(hit.sum(dim=(1, 2)).mean() / ids.shape[1])
    shared = hit.sum(-1) > 0
    matched = (hit * rvals[:, None, :]).sum(-1)
    diff = float(((vals - matched).abs() * shared).max()) if bool(shared.any()) else float("inf")
    return overlap, diff


def _probe_inputs(w: torch.Tensor, m: int, seed: int = 0) -> torch.Tensor:
    """Hidden-state-like rows: RMS-normalized noise plus a head row, so the
    logits peak on a token the way a confident draft row's do."""
    g = torch.Generator(device=w.device).manual_seed(seed)
    tok = torch.randint(0, w.shape[0], (m,), device=w.device, generator=g)
    noise = torch.randn(m, w.shape[1], device=w.device, generator=g)
    rows = w.index_select(0, tok).float()
    x = noise + 3.0 * rows / rows.norm(dim=-1, keepdim=True) * w.shape[1] ** 0.5
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).to(w.dtype)


def install(draft) -> bool:
    """Swap the DFlash2 drafter's ``compute_candidates`` for the two-stage pass."""
    m = mode()
    if m not in ("fp8", "vt"):
        _log.warning("Mjolnir dflash2 candidates: %s=%r unknown (want fp8|vt); left as is", ENV, m)
        return False
    lp = getattr(draft, "candidate_logits_processor", None)
    sel = getattr(getattr(draft, "model", None), "candidate_selector", None)
    lm_head = getattr(draft, "lm_head", None)
    if (
        not type(draft).__name__.startswith("DFlash2")
        or lp is None
        or sel is None
        or lm_head is None
        or not hasattr(draft, "compute_candidates")
    ):
        _log.warning("Mjolnir dflash2 candidates: %s set but the drafter is not DFlash2; left as is", ENV)
        return False
    if getattr(draft, "_mjolnir_candidate_head", None) is not None:
        return True
    if os.environ.get(lmhead.ENV_LM_HEAD, "").strip().lower() == "fp8":
        # the shared head goes fp8 and its bf16 rows (the rescore's source) are freed
        _log.warning("Mjolnir dflash2 candidates: MJOLNIR_LM_HEAD=fp8 already replaces the head; left as is")
        return False
    if lmhead.triton is None:
        _log.warning("Mjolnir dflash2 candidates: triton unavailable; left as is")
        return False
    qm = getattr(lm_head, "quant_method", None)
    w = getattr(lm_head, "weight", None)
    if (
        qm is None
        or "Unquantized" not in type(qm).__name__
        or w is None
        or w.ndim != 2
        or w.numel() == 0
        or w.dtype not in (torch.bfloat16, torch.float16)
        or getattr(lm_head, "tp_size", 1) != 1
        or lp.scale <= 0.0
    ):
        _log.warning(
            "Mjolnir dflash2 candidates: needs a plain bf16/fp16 head at TP=1 (%s, %s; MJOLNIR_LM_HEAD=fp8 "
            "already replaces it); left as is",
            type(qm).__name__,
            None if w is None else (tuple(w.shape), w.dtype),
        )
        return False
    vocab = min(int(lp.org_vocab_size), int(w.shape[0]))  # rows past it are masked by the stock pass
    kept = None
    if m == "vt":
        path = os.environ.get(ENV_VOCAB, "").strip()
        if not path:
            _log.warning("Mjolnir dflash2 candidates: vt needs %s (a draft_vocab.json); left as is", ENV_VOCAB)
            return False
        size = int(os.environ.get(ENV_VOCAB_SIZE, "0") or 0) or 65536
        ids = lmhead.pad_vocab(lmhead.load_vocab(path), size, vocab)
        kept = torch.tensor(sorted(set(ids)), dtype=torch.long, device=w.device)
        src = w.index_select(0, kept)
    else:
        src = w[:vocab]
    w8, scale = lmhead.quantize_rows(src)
    del src
    bf16_rescore = (
        os.environ.get(ENV_BF16_RESCORE) == "1"
        and w.dtype == torch.bfloat16
        and lp.head_dtype in (None, w.dtype)
        and w.is_cuda
        and torch.cuda.get_device_capability(w.device) == (11, 0)
    )
    head = CandidateHead(lm_head, lp, int(sel.top_k), w8, scale, kept, bf16_rescore=bf16_rescore)
    orig = draft.compute_candidates
    worst_overlap, worst_diff = 1.0, 0.0
    for rows in (7, 16, 32, 56):  # compiles every BLOCK_M before graph capture
        overlap, diff = compare(head, orig, _probe_inputs(w[:vocab], rows, seed=rows))
        worst_overlap, worst_diff = min(worst_overlap, overlap), max(worst_diff, diff)
    # the values must be the stock values (a kernel / gather bug shows here);
    # the overlap bar holds for fp8 only - vt's probes hit trimmed tokens by design
    if not worst_diff < 0.05 or (m == "fp8" and not worst_overlap > 0.95):
        _log.warning(
            "Mjolnir dflash2 candidates: self-check overlap %.3f, value diff %.4f; left as is",
            worst_overlap,
            worst_diff,
        )
        return False
    draft.compute_candidates = head
    draft._mjolnir_candidate_head = head
    _log.info(
        "Mjolnir dflash2 candidates: %s shortlist %d x %d e4m3 (+%.2f GiB), top-%d of %d rescored in %s from "
        "the shared head; self-check overlap %.3f, value diff %.2e",
        m,
        w8.shape[0],
        w8.shape[1],
        (w8.numel() + scale.numel() * 4) / 2**30,
        head.top_k,
        head.width,
        "bf16" if bf16_rescore else "fp32",
        worst_overlap,
        worst_diff,
    )
    return True
