"""The Qwen4Exp DFlash2 method gate (``mjolnir.qwen4exp.dflash2``).

``thor-qwen4-dflash2-taps.patch`` asks it which speculative methods the
qwen4_exp target admits: the stock set unless ``QWEN4EXP_DFLASH2`` is set
(and not ``0``), then that set plus ``dflash``. The patched vLLM paths
themselves are checked in the image (``docker/vllm-thor/qwen4-dflash2/
cpu_check.py``).
"""

from __future__ import annotations

import importlib

import pytest

STOCK = {"mtp", "ngram", "ngram_gpu"}


@pytest.fixture
def dflash2(monkeypatch):
    monkeypatch.delenv("QWEN4EXP_DFLASH2", raising=False)
    return importlib.import_module("mjolnir.qwen4exp.dflash2")


@pytest.mark.parametrize("value", [None, "", "0", " 0 "])
def test_off_keeps_the_stock_methods(dflash2, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("QWEN4EXP_DFLASH2", value)
    assert not dflash2.enabled()
    assert dflash2.spec_methods(STOCK) == STOCK


@pytest.mark.parametrize("value", ["1", "yes"])
def test_on_adds_dflash_only(dflash2, monkeypatch, value):
    monkeypatch.setenv("QWEN4EXP_DFLASH2", value)
    assert dflash2.spec_methods(STOCK) == STOCK | {"dflash"}


def test_the_caller_set_is_not_mutated(dflash2, monkeypatch):
    monkeypatch.setenv("QWEN4EXP_DFLASH2", "1")
    base = set(STOCK)
    dflash2.spec_methods(base)
    assert base == STOCK
