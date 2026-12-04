"""CPU canary: the preconditions for FULL decode CUDA graphs on Qwen4 MoE.

Runs inside the Mjolnir vLLM image without a GPU (a CPU-only container):

    docker run --rm --runtime runc -e NVIDIA_VISIBLE_DEVICES=void \
      -v "$PWD/docker/vllm-thor/qwen4-fullgraph:/c:ro" --entrypoint python3 \
      <image> -I /c/check_fullgraph_preconditions.py

It checks the code facts that NOTES.md (this directory) builds the
`cudagraph_mode: FULL_AND_PIECEWISE` + GPU-resident PLE recipe on, so a base
bump that breaks one of them shows up before a GPU run:

1. every metadata builder of the target decode step declares UNIFORM_BATCH
   (FULL graphs for the uniform K+1-token verify batch);
2. inside a FULL capture an `eager_break_during_capture` op runs inline (it
   is captured), inside a breakable PIECEWISE capture it becomes an eager
   segment;
3. the GPU-resident PLE table has no prefetch and no eager break, and
   `cpu_offload` defaults to true (the config must set it false explicitly);
4. Mjolnir's slot-pool disk reader refuses a FULL capture loudly;
5. MTP K gives one uniform decode query length K + 1 per target graph.

It also reports (does not fail on) the known MJOLNIR_ATTN_QSA hazard: its
decode impl zero-fills the output under stream capture, which a FULL graph
replays as zeros.

Exit status 0 when every check passes.
"""

from __future__ import annotations

import inspect
import sys
import types

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def builders_uniform_batch() -> None:
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadataBuilder
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadataBuilder
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.attention.backends.short_conv_attn import (
        PleShortConvAttentionMetadataBuilder,
    )

    for builder in (
        Qwen4ExpQSAMetadataBuilder,
        QSAIndexerMetadataBuilder,
        PleShortConvAttentionMetadataBuilder,
        GDNAttentionMetadataBuilder,
    ):
        support = builder._cudagraph_support
        check(
            f"{builder.__name__} supports FULL uniform-batch decode",
            support.value >= AttentionCGSupport.UNIFORM_BATCH.value,
            support.name,
        )


def eager_break_semantics() -> None:
    import vllm.compilation.breakable_cudagraph as bcg
    from vllm.config import CUDAGraphMode

    class FakeCapture:
        _capturing = True

        def __init__(self) -> None:
            self.eager: list = []

        def add_eager(self, fn):
            self.eager.append(fn)
            return fn()

    calls: list[str] = []

    @bcg.eager_break_during_capture
    def op() -> str:
        calls.append("run")
        return "out"

    saved = (bcg.is_forward_context_available, bcg.get_forward_context)
    try:
        for mode, expect_eager in (
            (CUDAGraphMode.FULL, 0),
            (CUDAGraphMode.PIECEWISE, 1),
        ):
            capture = FakeCapture()
            bcg.BreakableCUDAGraphCapture._tls.active = capture
            bcg.is_forward_context_available = lambda: True
            bcg.get_forward_context = lambda m=mode: types.SimpleNamespace(
                cudagraph_runtime_mode=m
            )
            calls.clear()
            out = op()
            check(
                f"eager break under {mode.name} capture",
                out == "out" and calls == ["run"] and len(capture.eager) == expect_eager,
                "captured inline" if expect_eager == 0 else "eager segment",
            )
    finally:
        bcg.BreakableCUDAGraphCapture._tls.active = None
        bcg.is_forward_context_available, bcg.get_forward_context = saved


def device_ple_is_graph_safe() -> None:
    from vllm.config.engram import EngramConfig
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEDeviceEmbedding,
    )

    check(
        "device PLE table has no prefetch",
        Qwen4ExpPLEDeviceEmbedding.supports_prefetch is False,
    )
    for name in ("forward", "start_prefetch"):
        fn = getattr(Qwen4ExpPLEDeviceEmbedding, name)
        check(
            f"device PLE {name} is not an eager break",
            not hasattr(fn, "__wrapped__"),
        )
    default = EngramConfig()
    check(
        "engram cpu_offload defaults to true (config must set false)",
        default.cpu_offload is True and default.disk_offload is False,
        f"cpu_offload={default.cpu_offload} disk_offload={default.disk_offload}",
    )
    resident = EngramConfig(cpu_offload=False)
    check(
        "EngramConfig(cpu_offload=False) selects neither host nor disk storage",
        not resident.cpu_offload and not resident.disk_offload,
    )


def mjolnir_ple_disk_refuses_full_capture() -> None:
    import torch

    from mjolnir.qwen4exp import ple_disk

    saved = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: True
    try:
        ple_disk._refuse_capture()
        refused = False
    except RuntimeError:
        refused = True
    finally:
        torch.cuda.is_current_stream_capturing = saved
    check("mjolnir PLE slot-pool reader refuses a FULL capture", refused)


def decode_query_lens() -> None:
    from vllm.config import CUDAGraphMode, VllmConfig

    for k in (1, 3, 5):
        stub = types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(max_num_seqs=1),
            speculative_config=types.SimpleNamespace(
                uses_dynamic_speculative_decoding=lambda: False
            ),
            num_speculative_tokens=k,
        )
        lens = VllmConfig.get_decode_cudagraph_query_lens(stub, k + 1)
        check(f"MTP K={k}: one decode graph query length", lens == {k + 1: 1}, str(lens))
    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    check(
        "FULL_AND_PIECEWISE = FULL decode + PIECEWISE mixed",
        mode.decode_mode() == CUDAGraphMode.FULL
        and mode.mixed_mode() == CUDAGraphMode.PIECEWISE,
    )
    mode = CUDAGraphMode.FULL_DECODE_ONLY
    check(
        "FULL_DECODE_ONLY = FULL decode + eager mixed",
        mode.decode_mode() == CUDAGraphMode.FULL
        and mode.mixed_mode() == CUDAGraphMode.NONE,
    )


def report_qsa_impl_hazard() -> None:
    try:
        import mjolnir.qsa_impl as qsa_impl
    except Exception as exc:  # the kernel package may be absent
        print(f"[info] mjolnir.qsa_impl not importable ({exc})")
        return
    source = inspect.getsource(qsa_impl)
    capture = source.find("is_current_stream_capturing()")
    zero_fill = capture >= 0 and "output.zero_()" in source[capture : capture + 600]
    print(
        "[info] MJOLNIR_ATTN_QSA decode zero-fills under stream capture: "
        + (
            "YES - keep MJOLNIR_ATTN_QSA off with any FULL graph (target or draft)"
            if zero_fill
            else "no (re-read qsa_impl before enabling it with FULL graphs)"
        )
    )


def main() -> int:
    for step in (
        builders_uniform_batch,
        eager_break_semantics,
        device_ple_is_graph_safe,
        mjolnir_ple_disk_refuses_full_capture,
        decode_query_lens,
        report_qsa_impl_hazard,
    ):
        try:
            step()
        except Exception as exc:
            check(step.__name__, False, f"{type(exc).__name__}: {exc}")
    print("PASS" if not FAILURES else f"FAILED: {FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
