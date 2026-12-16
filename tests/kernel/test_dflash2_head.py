"""Rescore a known shortlist against the full head without vLLM or a GPU."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mjolnir import dflash2_head as d  # noqa: E402


@pytest.mark.parametrize("head_dtype", [None, torch.bfloat16])
@pytest.mark.parametrize("trim", [False, True])
def test_bf16_rescore(monkeypatch, head_dtype, trim):
    # Different winners per row, with the largest target id outside the
    # trimmed table. An accidental gather by shortlist index changes both.
    w = torch.eye(8, dtype=torch.bfloat16)
    x = torch.tensor([[2, 5, 1, 3, 0, 4, 6, 7], [8, 3, 5, 6, 4, 2, 9, 1]], dtype=w.dtype)
    kept = torch.tensor([0, 2, 3, 5, 6]) if trim else None
    table = w[kept] if kept is not None else w
    lp = SimpleNamespace(head_dtype=head_dtype, scale=0.5, soft_cap=2.0)
    head = d.CandidateHead(SimpleNamespace(weight=w), lp, 2, table, None, kept, bf16_rescore=True)
    monkeypatch.setattr(d, "fp8_scores", lambda h, table, scale: (h @ table.T).float())
    monkeypatch.setattr(d, "_shortlist_topk", lambda scores, k: scores.topk(k).indices)
    ids, values = head(x)
    scores, expected = (x @ table.T).topk(2)
    assert torch.equal(ids, kept[expected] if kept is not None else expected)
    torch.testing.assert_close(values, (scores.float() * 0.25).tanh() * 2, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("enabled", "input_dtype", "weight_dtype", "head_dtype", "product_dtype"),
    [
        (True, torch.bfloat16, torch.bfloat16, None, torch.bfloat16),
        (False, torch.bfloat16, torch.bfloat16, None, torch.float32),
        (True, torch.bfloat16, torch.bfloat16, torch.float32, torch.float32),
        (True, torch.float32, torch.bfloat16, None, torch.float32),
        (True, torch.float16, torch.float16, None, torch.float32),
    ],
)
def test_product_dtype(monkeypatch, enabled, input_dtype, weight_dtype, head_dtype, product_dtype):
    w = torch.ones(8, 4, dtype=weight_dtype)
    lp = SimpleNamespace(head_dtype=head_dtype, scale=1.0, soft_cap=None)
    head = d.CandidateHead(SimpleNamespace(weight=w), lp, 2, w, None, bf16_rescore=enabled)
    monkeypatch.setattr(d, "fp8_scores", lambda *args: torch.arange(8).view(1, 8))
    monkeypatch.setattr(d, "_shortlist_topk", lambda scores, k: scores.topk(k).indices)
    bmm = torch.bmm

    def checked(a, b):
        assert a.dtype == b.dtype == product_dtype
        return bmm(a, b)

    monkeypatch.setattr(torch, "bmm", checked)
    head(torch.ones(1, 4, dtype=input_dtype))


@pytest.mark.parametrize(
    ("opt_in", "capability", "diff", "use_bf16", "installed"),
    [
        (False, (11, 0), 0.0, False, True),
        (True, (12, 1), 0.0, False, True),
        (True, (11, 0), 0.0, True, True),
        (True, (11, 0), 0.05, True, False),
    ],
)
def test_install_gates(monkeypatch, opt_in, capability, diff, use_bf16, installed):
    class DFlash2Draft(SimpleNamespace):
        pass

    class UnquantizedMethod:
        pass

    # Exercise the install path without allocating any CUDA storage.
    class Weight(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    w = torch.eye(8, dtype=torch.bfloat16).as_subclass(Weight)
    ref = object()
    draft = DFlash2Draft(
        candidate_logits_processor=SimpleNamespace(scale=1.0, head_dtype=None, org_vocab_size=8),
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=2)),
        lm_head=SimpleNamespace(weight=w, quant_method=UnquantizedMethod()),
        compute_candidates=ref,
    )
    monkeypatch.setenv(d.ENV, "fp8")
    monkeypatch.setenv(d.ENV_BF16_RESCORE, "1" if opt_in else "0")
    monkeypatch.delenv(d.lmhead.ENV_LM_HEAD, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(d.lmhead, "triton", object())
    monkeypatch.setattr(d.lmhead, "quantize_rows", lambda src: (src, torch.ones(8)))

    def check(head, orig, x):
        assert orig is ref and head.bf16_rescore is use_bf16
        return 1.0, diff

    monkeypatch.setattr(d, "compare", check)
    assert d.install(draft) is installed
    assert (draft.compute_candidates is ref) is not installed
