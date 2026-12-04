"""The llama-benchy invocation: ``--warmup-runs`` must map onto what
llama-benchy 0.4.0 actually does (one discarded warmup run per cell unless
``--no-warmup``), so the history record's ``warmup_runs`` is true."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from mjolnir_cli import benchy
from mjolnir_cli.config import Settings


def _cmd(warmup_runs: int, runs: int = 6) -> list[str]:
    return benchy.build_command(
        ["llama-benchy"], Settings(), runs, warmup_runs, True, [0, 4096], [1, 2], 2048, 128, Path("out.json"), None
    )


def _runs(cmd: list[str]) -> int:
    return int(cmd[cmd.index("--runs") + 1])


def test_zero_warmups_passes_no_warmup():
    cmd = _cmd(0)
    assert "--no-warmup" in cmd
    assert _runs(cmd) == 6


def test_one_warmup_is_llama_benchys_own():
    cmd = _cmd(1)
    assert "--no-warmup" not in cmd
    assert _runs(cmd) == 6


@pytest.mark.parametrize("w", [0, 1])
def test_no_nonexistent_flag(w):
    assert "--warmup-runs" not in _cmd(w)  # llama-benchy 0.4.0 has no such flag


@pytest.mark.parametrize("w", [2, -1])
def test_unsupported_warmup_count_refused(w):
    with pytest.raises(benchy.BenchError, match="warmup"):
        _cmd(w)


def test_default_warmups_match_what_runs():
    assert inspect.signature(benchy.run_perf).parameters["warmup_runs"].default == 1


def _settings_with(tmp_path, monkeypatch, yaml_text: str) -> Settings:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml_text)
    monkeypatch.setattr(Settings, "config_path", property(lambda self: cfg))
    return Settings()


def test_no_config_tokenizer_keeps_benchys_default(tmp_path, monkeypatch):
    s = _settings_with(tmp_path, monkeypatch, "model: org/m\n")
    cmd = benchy.build_command(["llama-benchy"], s, 6, 1, True, [0], [1], 2048, 128, Path("o.json"), None)
    assert "--tokenizer" not in cmd


def test_config_tokenizer_maps_to_the_host_hf_cache(tmp_path, monkeypatch):
    # Qwen4 serves tokenizer-compat/ from the HF cache: llama-benchy must count
    # tokens with it, at the host path the container's download dir mounts.
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setenv("MJOLNIR_HF_CACHE", str(hub))
    rel = "models--Qwen--Qwen4-35B-A3B-FP8/snapshots/abc/tokenizer-compat"
    s = _settings_with(
        tmp_path, monkeypatch, f"model: Qwen/Qwen4-35B-A3B-FP8\ntokenizer: /data/models/huggingface/{rel}\n"
    )
    cmd = benchy.build_command(["llama-benchy"], s, 6, 1, True, [0], [1], 2048, 128, Path("o.json"), None)
    assert cmd[cmd.index("--tokenizer") + 1] == str(hub / rel)


def test_config_tokenizer_outside_the_cache_passes_through(tmp_path, monkeypatch):
    s = _settings_with(tmp_path, monkeypatch, "model: org/m\ntokenizer: org/tok\n")
    cmd = benchy.build_command(["llama-benchy"], s, 6, 1, True, [0], [1], 2048, 128, Path("o.json"), None)
    assert cmd[cmd.index("--tokenizer") + 1] == "org/tok"
