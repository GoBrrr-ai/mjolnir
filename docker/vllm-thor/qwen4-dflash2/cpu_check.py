"""CPU check of the thor-qwen4-dflash2-* patches inside the image (no GPU).

Run in a CPU-only container of the Mjolnir image after the two patches are
applied to its vllm package and ``mjolnir/qwen4exp/dflash2.py`` is in place
(NOTES.md, "CPU check"). Exercises the patched code paths with real torch on
CPU, stubbing only the modules around them:

1. the QSA raw-key ring (vLLM #71242): 4 / 8 rows for K <= 4 as before,
   16 for K = 5..8, and the compressed cache's alignment;
2. the DFlash tap layers vLLM derives from the drafter's config.json
   (``target_layer_ids`` + 1 on a qwen4_exp target);
3. ``Qwen4ExpDecoderLayer.forward`` appends its attention input
   (``block_input``) to the aux list, and only when given one;
4. ``Qwen4ExpModel.forward`` hands the list to the aux layers only, returns
   ``(hidden, [taps in layer order])`` with taps and the bare hidden states
   without;
5. the Eagle3 plumbing: the model is an ``EagleModelMixin`` and both
   architectures are ``SupportsEagle3``;
6. the method gate: ``dflash`` refused unless ``QWEN4EXP_DFLASH2=1``.

Usage: python3 cpu_check.py <drafter config.json>
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace as NS
from unittest import mock

import torch

import vllm.models.qwen4_exp.nvidia.model as qm
from vllm.model_executor.models import config as model_configs
from vllm.model_executor.models.interfaces import EagleModelMixin, supports_eagle3
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSACompressedKeyCache,
    QSARawKeyCache,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)


def check_ring() -> None:
    old = {k: -(-(4 + k) // 4) * 4 for k in range(9)}  # round_up(4 + K, 4)
    for k in range(9):
        cap = QSARawKeyCache.get_block_size_alignment(NS(compress_ratio=4), NS(num_speculative_tokens=k))
        want = 4 if k == 0 else 8 if k <= 4 else 16
        assert cap == want, (k, cap)
        if k <= 4:
            assert cap == old[k], (k, cap, old[k])
    assert QSACompressedKeyCache.get_block_size_alignment(NS(compress_ratio=4), NS(num_speculative_tokens=7)) == 4
    ring = QSARawKeyCache.get_block_size_alignment
    rings = [ring(NS(compress_ratio=4), NS(num_speculative_tokens=k)) for k in range(9)]
    print("ring: K 0..8 ->", rings)


def check_tap_layers(draft_config: dict) -> tuple[int, ...]:
    spec = NS(
        draft_model_config=NS(hf_config=NS(**draft_config)),
        target_model_config=NS(hf_config=NS(model_type="qwen4_exp")),
    )
    layers = get_eagle3_aux_layers_from_config(spec)
    want = tuple(i + 1 for i in draft_config["dflash_config"]["target_layer_ids"])
    assert layers == want == (20, 24, 28, 32, 36), layers
    print("tap layers:", layers)
    return layers


class _Mix:
    """A GatedResidual stand-in: block_input = a fixed tensor per call."""

    def __init__(self, block_input):
        self.block_input = block_input

    def mix(self, h):
        return h, self.block_input, None

    def combine_and_mix(self, h, out, inj):
        return h, self.block_input, None


def check_layer_forward() -> None:
    bi = torch.randn(3, 8)
    layer = NS(
        attn_hyper_connection=_Mix(bi),
        mlp_hyper_connection=_Mix(torch.zeros(3, 8)),
        ple=None,
        use_hc_sequence_parallel=False,
        use_sequence_parallel=False,
        layer_type="linear_attention",
        linear_attn=lambda hidden_states: torch.zeros_like(hidden_states),
        mlp=lambda x: x,
    )
    h = torch.randn(3, 32)
    kw = dict(positions=torch.arange(3), input_ids=None, query_start_loc=None, ngram_context=None)
    aux: list[torch.Tensor] = []
    qm.Qwen4ExpDecoderLayer.forward(layer, h, None, None, aux_hidden_states=aux, **kw)
    assert len(aux) == 1 and aux[0] is bi
    qm.Qwen4ExpDecoderLayer.forward(layer, h, None, None, **kw)  # no list: nothing captured
    print("layer: block_input captured")


class _Layer:
    def __init__(self, idx):
        self.idx, self.ple, self.calls = idx, None, []

    def __call__(self, *, hidden_states, prev_block_output, prev_injection, aux_hidden_states=None, **kw):
        self.calls.append(aux_hidden_states is not None)
        if aux_hidden_states is not None:
            aux_hidden_states.append(torch.full((2, 4), float(self.idx)))
        return hidden_states, hidden_states[:, :4], None


def check_model_forward(tap_layers: tuple[int, ...]) -> None:
    n = 40
    layers = [_Layer(i) for i in range(n)]
    sample = torch.randn(2, 4)
    model = NS(
        config=NS(hc_count=4),
        use_hc_sequence_parallel=False,
        use_sequence_parallel=False,
        start_layer=0,
        end_layer=n,
        layers=layers,
        embed_input_ids=lambda ids: torch.zeros(ids.shape[0], 4),
        _start_layer_ple_prefetch=lambda *a: None,
        hyper_connection_mixer=NS(combine_and_mix=lambda h, o, i: (h, sample, None)),
        _mtp_hidden_buffer=None,
        aux_hidden_state_layers=(),
    )
    pp = NS(is_first_rank=True, is_last_rank=True)
    with mock.patch.object(qm, "get_pp_group", lambda: pp):
        out = qm.Qwen4ExpModel.forward(model, torch.zeros(2, dtype=torch.long), torch.arange(2))
        assert out is sample, "no taps: the bare hidden states"
        model.aux_hidden_state_layers = tap_layers
        for layer in layers:
            layer.calls.clear()
        out = qm.Qwen4ExpModel.forward(model, torch.zeros(2, dtype=torch.long), torch.arange(2))
    hidden, aux = out
    assert hidden is sample
    assert [int(t[0, 0]) for t in aux] == list(tap_layers)
    assert [i for i, layer in enumerate(layers) if layer.calls[0]] == list(tap_layers)
    print("model: taps", [int(t[0, 0]) for t in aux])


def check_interfaces() -> None:
    assert issubclass(qm.Qwen4ExpModel, EagleModelMixin)
    assert supports_eagle3(qm.Qwen4ExpForCausalLM)
    assert supports_eagle3(qm.Qwen4ExpForConditionalGeneration)
    print("interfaces: EagleModelMixin + SupportsEagle3")


def check_method_gate() -> None:
    cls = model_configs.Qwen4ExpForConditionalGenerationConfig
    cfg = NS(
        model_config=NS(hf_text_config=NS(hc_count=4, ple_layer_ids=[]), multimodal_config=None),
        parallel_config=NS(use_sequence_parallel_moe=False, pipeline_parallel_size=1, enable_dbo=False, ubatch_size=1),
        speculative_config=NS(method="dflash"),
    )
    parent = model_configs.Qwen3_5ForConditionalGenerationConfig
    with mock.patch.object(parent, "verify_and_update_config", lambda c: None):
        for value, ok in (("", False), ("0", False), ("1", True)):
            os.environ["QWEN4EXP_DFLASH2"] = value
            try:
                cls.verify_and_update_config(cfg)
                got = True
            except NotImplementedError:
                got = False
            assert got == ok, (value, got)
        os.environ["QWEN4EXP_DFLASH2"] = "1"
        cfg.speculative_config = NS(method="eagle3")
        try:
            cls.verify_and_update_config(cfg)
            raise AssertionError("eagle3 admitted")
        except NotImplementedError:
            pass
        cfg.speculative_config = NS(method="mtp")
        os.environ.pop("QWEN4EXP_DFLASH2")
        cls.verify_and_update_config(cfg)
    print("method gate: dflash only with QWEN4EXP_DFLASH2=1")


def main() -> None:
    with open(sys.argv[1]) as f:
        draft_config = json.load(f)
    check_ring()
    taps = check_tap_layers(draft_config)
    check_layer_forward()
    check_model_forward(taps)
    check_interfaces()
    check_method_gate()
    print("OK")


if __name__ == "__main__":
    main()
