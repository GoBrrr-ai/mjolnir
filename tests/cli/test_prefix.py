"""Prefix diagnostic with an in-memory vLLM API and real counter parsing."""

from __future__ import annotations

import io
import json
import urllib.request

import pytest
from typer.testing import CliRunner

from mjolnir_cli import cli, gate


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("MJOLNIR_STATE", str(tmp_path / "state"))
    requests = []
    hits = [0, 112, 80]
    waits = []

    def respond(request, timeout):
        if isinstance(request, str):
            assert request.endswith("/metrics")
            count = len(requests)
            text = f"""vllm:num_requests_running 0
vllm:num_requests_waiting 0
vllm:generation_tokens_total {30 + count}
vllm:prefix_cache_queries_total{{engine="0"}} {300 + count * 128}
vllm:prefix_cache_hits_total{{engine="0"}} {sum(hits[:count])}
vllm:prefix_cache_hits_total{{engine="1"}} 200
vllm:external_prefix_cache_hits_total 500
"""
            return io.BytesIO(text.encode())
        assert request.full_url.endswith("/v1/completions")
        assert request.get_header("Authorization") == "Bearer fixture-key"
        body = json.loads(request.data)
        assert body["temperature"] == 0 and body["max_tokens"] == 1
        assert body["add_special_tokens"] is False
        requests.append(body["prompt"])
        return io.BytesIO(b'{"usage":{"prompt_tokens":128,"completion_tokens":1}}')

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    monkeypatch.setattr(gate, "wait_for_idle", lambda url, **kw: waits.append(len(requests)) or 1)
    return requests, hits, waits


def run(*extra):
    return CliRunner().invoke(
        cli.app,
        ["bench", "prefix", "--length", "128", "--api-key", "fixture-key", "--json", *extra],
    )


def test_prefix_edit_and_deltas(server):
    requests, hits, waits = server
    result = run("--edit", "83")
    assert result.exit_code == 0, result.output
    assert "fixture-key" not in result.output
    data = json.loads(result.output)
    assert data["edit"] == 83 and data["length"] == 128
    assert [s["case"] for s in data["samples"]] == ["fresh", "repeat", "edited"]
    assert [s["cached_tokens"] for s in data["samples"]] == hits
    fresh, repeat, edited = requests
    assert len(fresh) == 128 and repeat == fresh
    assert [i for i in range(128) if edited[i] != fresh[i]] == [83]
    assert waits == [0, 1, 2, 3]


def test_dry_run_and_invalid_edit_skip_server(server):
    requests, _, waits = server
    assert json.loads(run("--dry-run").output)["edit"] == 102
    assert run("--edit", "128").exit_code == 2
    assert not requests and not waits


def test_rejects_reuse_past_edit(server):
    _, hits, _ = server
    hits[2] = 103
    result = run()
    assert result.exit_code == 1 and "edited" in result.output


@pytest.mark.parametrize("reason", ["busy", "missing", "traffic"])
def test_discard_unreliable_samples(server, monkeypatch, reason):
    requests, _, _ = server
    if reason == "busy":
        monkeypatch.setattr(gate, "wait_for_idle", lambda *a, **kw: None)
    elif reason == "missing":
        monkeypatch.setattr(gate, "server_counters", lambda url: {"generation_tokens": 1})
    else:
        samples = iter(
            [
                {"prefix_queries": 0, "prefix_hits": 0, "generation_tokens": 0},
                {"prefix_queries": 128, "prefix_hits": 0, "generation_tokens": 2},
            ]
        )
        monkeypatch.setattr(gate, "server_counters", lambda url: next(samples))
    result = run()
    assert result.exit_code == 1
    assert len(requests) == (1 if reason == "traffic" else 0)
    assert '"samples"' not in result.output
