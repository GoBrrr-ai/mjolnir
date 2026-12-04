"""[qwen4-dflash2] A DFlash2 drafter on the qwen4_exp target (Qwen4-35B-A3B).

``RadixArk/Qwen4-35B-A3B-Dflash2`` (5 causal GQA layers, verify block 8 =
anchor + 7 drafts, ``target_layer_ids`` [19, 23, 27, 31, 35]) is stock vLLM
DFlash2 on the draft side (``qwen3_dflash2.DFlash2Qwen3ForCausalLM``, the
same class the Inkling DFlash2 config serves). What the base lacks is on the
target side, and ``thor-qwen4-dflash2-taps.patch`` adds it:

* **The taps.** SGLang (``models/qwen4_exp.py``, branch ``qwen4``)
  captures, at layer ``target_layer_id + 1``, the value its attention-stage
  read returns (``Qwen4ExpLayerExtensionMixin._prepare_attn_stage``): the
  gated hyper-connection mix of that layer's per-branch-normed streams, i.e.
  the attention block's own input, one 2048-wide stream. vLLM's
  ``Qwen4ExpDecoderLayer.forward`` computes the same tensor as
  ``block_input`` (``GatedResidual.mix`` / ``combine_and_mix``), so the patch
  appends it there. DFlash's ``+1`` (``eagle3_utils``) maps the ids to
  layers 20/24/28/32/36, SGLang's ``set_dflash_layers_to_capture`` does the
  same. ``fc`` [2048, 10240] concatenates the five in that order.
* **The method gate.** ``Qwen4ExpForConditionalGenerationConfig`` admits only
  MTP and n-gram; :func:`spec_methods` adds ``dflash`` when
  ``QWEN4EXP_DFLASH2=1``. Nothing else changes for any other method, so the
  patch is inert unless that switch and a ``method: dflash`` config are set.

GDN/PLE state rollback, the rejection sampler (``rejection_sample_method:
block`` is SGLang's ``--speculative-use-block-verification``) and the draft
CUDA graphs are method-agnostic in this base. The QSA raw-key ring for K = 7
comes from ``thor-qwen4-dflash2-qsa-ring.patch`` (vLLM #71242).
"""

from __future__ import annotations

import os

ENV = "QWEN4EXP_DFLASH2"
METHOD = "dflash"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip() not in ("", "0")


def spec_methods(base: set[str]) -> set[str]:
    """The speculative methods Qwen4Exp admits: ``base``, plus DFlash when on."""
    return base | {METHOD} if enabled() else set(base)
