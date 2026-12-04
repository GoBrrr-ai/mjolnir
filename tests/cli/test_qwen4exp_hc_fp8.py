"""Online 8-bit hyperconnection GEMMs (``mjolnir.qwen4exp.hc_fp8``), against
stand-ins for torch and vLLM.

* off unless ``QWEN4EXP_HC_FP8`` is set: every HC Linear keeps
  ``quant_config=None`` (stock BF16);
* on, the target's down(+inject) and up projections and the final mixer get
  one shared online config with the per-kind formats; the drafter's mixers
  (``mtp.*``) and anything else stay ``None``;
* ``QWEN4EXP_HC_FP8_FORMAT`` takes ``<down>[,<up>]`` and refuses anything else;
* the merged down+inject layer's alignment pad is the base's own (0.35:
  ``padding_size`` rows, zeroed, not a checkpoint shard): the patch never loads
  into it, and the byte accounting excludes it via the layer's ``padding_size``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from qwen4exp_stubs import fresh, stand_ins

DOWN = "language_model.model.layers.7.attn_hyper_connection.input_mix_weight_down_block_inject"
UP = "language_model.model.layers.7.mlp_hyper_connection.input_mix_weight_up"
MIXER = "language_model.model.hyper_connection_mixer.input_mix_weight_down"
PATCH = Path(__file__).resolve().parents[2] / "docker/vllm-thor/patches/thor-qwen4-hc-fp8.patch"


@pytest.fixture
def stubs(monkeypatch):
    yield from stand_ins(monkeypatch)


@pytest.fixture
def hc(stubs, monkeypatch):
    for name in ("QWEN4EXP_HC_FP8", "QWEN4EXP_HC_FP8_FORMAT"):
        monkeypatch.delenv(name, raising=False)
    fresh("mjolnir.qwen4exp.draft_head")
    fresh("mjolnir.qwen4exp.side_fp8")
    return fresh("mjolnir.qwen4exp.hc_fp8")


def test_off_by_default(hc):
    assert hc.hc_fp8_quant_config(DOWN) is None


def test_targets_and_formats(hc, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_HC_FP8", "1")
    cfg = hc.hc_fp8_quant_config(DOWN)
    assert cfg is not None and hc.hc_fp8_quant_config(UP) is cfg and hc.hc_fp8_quant_config(MIXER) is cfg
    (args,) = cfg.args
    assert args.kwargs == {"targets": {hc.HC_DOWN_TARGET: "fp8_per_block", hc.HC_UP_TARGET: "mxfp8"}}


@pytest.mark.parametrize(
    "prefix",
    [
        "mtp.layers.48.attn_hyper_connection.input_mix_weight_up",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
        "language_model.model.layers.7.mlp.shared_expert.down_proj",
    ],
)
def test_drafter_and_others_stay_bf16(hc, monkeypatch, prefix):
    monkeypatch.setenv("QWEN4EXP_HC_FP8", "1")
    assert hc.hc_fp8_quant_config(prefix) is None


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("mxfp8", ("mxfp8", "mxfp8")),
        ("fp8_per_block, mxfp8", ("fp8_per_block", "mxfp8")),
        ("", ("fp8_per_block", "mxfp8")),
    ],
)
def test_format_parsing(hc, monkeypatch, raw, want):
    monkeypatch.setenv("QWEN4EXP_HC_FP8_FORMAT", raw)
    assert hc._hc_formats() == want


@pytest.mark.parametrize("raw", ["fp4", "mxfp8,mxfp8,mxfp8"])
def test_bad_format_refuses(hc, monkeypatch, raw):
    monkeypatch.setenv("QWEN4EXP_HC_FP8_FORMAT", raw)
    with pytest.raises(ValueError, match="QWEN4EXP_HC_FP8_FORMAT"):
        hc._hc_formats()


def test_patch_never_loads_into_the_pad():
    # 0.35's MergedColumnParallelLinear takes shard ids 0..len(output_sizes)-1
    # only; loading zeros into the pad as shard len(output_sizes) - 1 refused
    # at load ("should be one of (0, 1), got shard id 2"). The base zeroes the
    # pad and sizes the online loader without it, so the patch adds no loader.
    added = [line for line in PATCH.read_text().splitlines() if line.startswith("+")]
    assert added and not [line for line in added if "load_hc_pad" in line or "weight_loader" in line]


def test_byte_accounting_excludes_the_layer_padding(hc, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_HC_FP8", "1")
    down_fmt, up_fmt = hc._hc_formats()
    # Flash-Next shapes: down+inject 324 real rows padded to 336 by the base
    # (padding_size), up 10240 x 320 without padding.
    down = NS(
        quant_method=hc._FP8_METHODS[down_fmt](),
        output_size_per_partition=336,
        input_size_per_partition=10240,
        padding_size=12,
    )
    up = NS(quant_method=hc._FP8_METHODS[up_fmt](), output_size_per_partition=10240, input_size_per_partition=320)
    layers = 97  # one down + one up each: the 194 matrices of the checkpoint
    modules = [(DOWN.replace(".7.", f".{i}."), down) for i in range(layers)]
    modules += [(UP.replace(".7.", f".{i}."), up) for i in range(layers)]
    hc.log_hc_fp8(NS(named_modules=lambda: modules))
    (line,) = hc.logger.lines
    bf16 = layers * 2 * (324 * 10240 + 10240 * 320)  # 1.279 GB; the pad counted: 1.303
    fp8 = layers * (hc._fp8_bytes(down_fmt, 336, 10240) + hc._fp8_bytes(up_fmt, 10240, 320))
    assert f"{bf16 / 1e9:.3f} GB BF16 -> {fp8 / 1e9:.3f} GB" in line
