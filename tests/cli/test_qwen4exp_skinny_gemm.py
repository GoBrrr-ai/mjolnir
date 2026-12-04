"""Decode-size kernels for the online 8-bit HC / shared-expert GEMMs
(``mjolnir.qwen4exp.skinny_gemm``), against stand-ins for torch and vLLM.

* ``QWEN4EXP_SKINNY_GEMM`` is off by default, ``1`` selects hc_down,hc_up, a
  comma list selects kinds and an unknown kind refuses;
* the kind regexes match the target's HC down(+inject) / up projections, the
  final mixer and the shared-expert gate_up / down, never the drafter
  (``mtp.``), the shared_expert_gate or other layers;
* the split-K Triton table covers M <= 16 for the tuned (N, K) and keeps
  CUTLASS above it and for other shapes;
* the install swaps exactly the stock kernel objects of the selected kinds for
  their subclasses, with the same kernel config, and is hooked into
  ``hc_fp8.log_hc_fp8``.

The kernels themselves are checked on the GPU against the stock kernels
(bit-identical up to fp32 accumulation order):
``docker/vllm-thor/qwen4-skinny-gemm/gpu_check_skinny.py``.
"""

from __future__ import annotations

import sys
import types

import pytest
import qwen4exp_stubs
from qwen4exp_stubs import fresh, stand_ins

EXTRA_MODULES = (
    "vllm.model_executor.kernels",
    "vllm.model_executor.kernels.linear",
    "vllm.model_executor.kernels.linear.mxfp8",
    "vllm.model_executor.kernels.linear.mxfp8.flashinfer",
    "vllm.model_executor.kernels.linear.scaled_mm",
    "vllm.model_executor.kernels.linear.scaled_mm.cutlass",
    "vllm.utils",
    "vllm.utils.torch_utils",
)


@pytest.fixture
def sg(monkeypatch):
    for _mods in stand_ins(monkeypatch):
        for name in EXTRA_MODULES:
            monkeypatch.setitem(sys.modules, name, qwen4exp_stubs._AnyModule(name))
        monkeypatch.delenv("QWEN4EXP_SKINNY_GEMM", raising=False)
        monkeypatch.delitem(sys.modules, "mjolnir.qwen4exp.skinny_gemm", raising=False)
        mod = fresh("mjolnir.qwen4exp.skinny_gemm")
        mod.registered = []
        monkeypatch.setattr(
            sys.modules["vllm.utils.torch_utils"],
            "direct_register_custom_op",
            lambda name, fn, fake_impl=None, _mod=mod: _mod.registered.append(name),
            raising=False,
        )
        yield mod
        sys.modules.pop("mjolnir.qwen4exp.skinny_gemm", None)


@pytest.mark.parametrize(
    ("raw", "kinds"),
    [
        ("", ()),
        ("0", ()),
        ("1", ("hc_down", "hc_up")),
        ("hc_down", ("hc_down",)),
        ("hc_up, shared", ("hc_up", "shared")),
    ],
)
def test_kinds(sg, monkeypatch, raw, kinds):
    monkeypatch.setenv("QWEN4EXP_SKINNY_GEMM", raw)
    assert sg.skinny_kinds() == kinds


def test_unknown_kind_refuses(sg, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_SKINNY_GEMM", "hc_down,router")
    with pytest.raises(ValueError, match="router"):
        sg.skinny_kinds()


ALL = ("hc_down", "hc_up", "shared")


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("layers.7.attn_hyper_connection.input_mix_weight_down_block_inject", "hc_down"),
        ("language_model.model.layers.7.mlp_hyper_connection.input_mix_weight_down_block_inject", "hc_down"),
        ("hyper_connection_mixer.input_mix_weight_down", "hc_down"),
        ("layers.0.mlp_hyper_connection.input_mix_weight_up", "hc_up"),
        ("hyper_connection_mixer.input_mix_weight_up", "hc_up"),
        ("layers.3.mlp.shared_expert.gate_up_proj", "shared"),
        ("model.layers.3.mlp.shared_expert.down_proj", "shared"),
        ("layers.3.mlp.shared_expert_gate", None),
        ("layers.3.mlp.gate", None),
        ("layers.3.linear_attn.out_proj", None),
        ("mtp.layers.40.mlp.shared_expert.down_proj", None),
        ("mtp.hyper_connection_mixer.input_mix_weight_up", None),
        ("model.mtp.layers.40.attn_hyper_connection.input_mix_weight_down_block_inject", None),
    ],
)
def test_layer_kind(sg, name, kind):
    assert sg.layer_kind(name, ALL) == kind


def test_layer_kind_only_selected(sg):
    assert sg.layer_kind("layers.3.mlp.shared_expert.down_proj", ("hc_down", "hc_up")) is None


def test_fp8_table(sg):
    for (n, k), rows in sg.FP8_TABLE.items():
        assert k % 128 == 0
        assert [r[0] for r in rows] == sorted(r[0] for r in rows) and rows[-1][0] <= sg.SKINNY_MAX_M
        for m in range(1, rows[-1][0] + 1):
            block_n, split_k, stages, warps = sg.fp8_config(n, k, m)
            assert block_n in (16, 32, 64, 128) and split_k >= 1 and stages >= 1 and warps in (1, 2, 4, 8)
        assert sg.fp8_config(n, k, rows[-1][0] + 1) is None
    assert sg.fp8_config(272, 8192, 4) is not None  # HC down
    assert sg.fp8_config(4096, 2048, 4) is None  # not tuned: CUTLASS


@pytest.mark.parametrize(
    ("k", "split", "expect"), [(8192, 8, (8, 8)), (8192, 3, (22, 3)), (512, 16, (1, 4)), (2048, 1, (16, 1))]
)
def test_split_k_blocks(sg, k, split, expect):
    per, eff = sg.split_k_blocks(k, split)
    assert (per, eff) == expect
    assert per * (eff - 1) < k // 128 <= per * eff  # every split has work


def test_mxfp8_ll_tactics(sg):
    for (_n, k), (cta_k, stages, sfb, split) in sg.MXFP8_LL_TACTIC.items():
        assert k % cta_k == 0 and cta_k % 32 == 0 and stages >= 1 and sfb == 1 and split >= 1
    assert sg.LL_MAX_M <= 8  # the kernel's tile width


def _model(sg, entries):
    fp8_stock = sg.CutlassFp8BlockScaledMMKernel
    mx_stock = sg.FlashInferCutlassMxfp8LinearKernel
    modules = []
    for name, attr in entries:
        qm = types.SimpleNamespace()
        if attr == "fp8_linear":
            qm.fp8_linear = fp8_stock(f"cfg:{name}")
            qm.fp8_linear.config = f"cfg:{name}"
        elif attr == "kernel":
            qm.kernel = mx_stock(f"cfg:{name}")
            qm.kernel.config = f"cfg:{name}"
        modules.append((name, types.SimpleNamespace(quant_method=qm)))
    return types.SimpleNamespace(named_modules=lambda: iter(modules)), dict(modules)


def test_install(sg, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_SKINNY_GEMM", "1")
    down = "layers.0.attn_hyper_connection.input_mix_weight_down_block_inject"
    up = "layers.0.attn_hyper_connection.input_mix_weight_up"
    shared = "layers.0.mlp.shared_expert.down_proj"
    mtp = "mtp.layers.40.attn_hyper_connection.input_mix_weight_up"
    model, mods = _model(sg, [(down, "fp8_linear"), (up, "kernel"), (shared, "fp8_linear"), (mtp, "kernel")])
    assert sg.install_skinny_gemms(model) == {"hc_down": 1, "hc_up": 1}
    assert type(mods[down].quant_method.fp8_linear) is sg.SkinnyFp8BlockScaledMMKernel
    assert mods[down].quant_method.fp8_linear.args == (f"cfg:{down}",)
    assert type(mods[up].quant_method.kernel) is sg.SkinnyMxfp8LinearKernel
    assert type(mods[shared].quant_method.fp8_linear) is sg.CutlassFp8BlockScaledMMKernel  # kind not selected
    assert type(mods[mtp].quant_method.kernel) is sg.FlashInferCutlassMxfp8LinearKernel  # drafter
    assert sorted(sg.registered) == ["mjolnir_mxfp8_ll_mm", "mjolnir_skinny_fp8_block_mm"]
    # once swapped, a second walk finds no stock kernel
    assert sg.install_skinny_gemms(model) == {}


def test_install_off(sg):
    model, _ = _model(sg, [("layers.0.attn_hyper_connection.input_mix_weight_up", "kernel")])
    assert sg.install_skinny_gemms(model) == {}
    assert sg.registered == []


def test_hooked_into_log_hc_fp8(sg, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_HC_FP8", "1")
    monkeypatch.setenv("QWEN4EXP_SKINNY_GEMM", "hc_up")
    fresh("mjolnir.qwen4exp.draft_head")
    fresh("mjolnir.qwen4exp.side_fp8")
    hc = fresh("mjolnir.qwen4exp.hc_fp8")
    up = "layers.0.mlp_hyper_connection.input_mix_weight_up"
    model, mods = _model(sg, [(up, "kernel")])
    hc.log_hc_fp8(model)
    assert type(mods[up].quant_method.kernel) is sg.SkinnyMxfp8LinearKernel
