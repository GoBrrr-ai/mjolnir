"""``mjolnir bench`` — the gated end-to-end legs: perf / ab / accuracy / e2e
/ compare / prefix. The prefix probe uses a running server. The
result tables and the post-run re-render live in
:mod:`mjolnir_cli.commands.bench_report`."""

from __future__ import annotations

import json
import shlex

import typer

from mjolnir_cli import benchy, charts, dockerctl, e2e, readme
from mjolnir_cli import legs as legs_
from mjolnir_cli.commands.bench_report import print_accuracy, print_compare, rerender
from mjolnir_cli.cli_shared import platform_leg
from mjolnir_cli.commands._common import HELP_CTX, settings
from mjolnir_cli.config import (
    DEFAULT_IMAGE,
    DEFAULT_PLATFORM,
    DEFAULT_QUANT,
    E2E_DEPTHS,
    STOCK_IMAGE,
    VLLM_VERSION,
    ConfigEntry,
    Settings,
    load_layout,
    scan_all_configs,
)
from mjolnir_cli.e2e import MAX_CTX as _E2E_MAX_CTX

app = typer.Typer(
    help="gated end-to-end benchmarks: perf / ab / accuracy / e2e / compare / prefix, plus history + plot",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def _platform_backends(ctx: typer.Context, s: Settings, stage: str, backends: str) -> str:
    """``--backends`` sentinel semantics: the import-time typer default is the
    default platform's leg table, so on another platform an unset flag
    re-resolves the legs there (filtered to configs that exist for the model);
    an explicit flag always wins."""
    platform = s.platform or DEFAULT_PLATFORM  # a direct Settings serves the default table
    resolved = platform_leg(ctx, "backends", platform, backends, legs_.bench_legs(stage, platform, s.model))
    assert resolved is not None  # `backends` is a str: the sentinel never nulls an explicit value
    return resolved


@app.command("perf")
def bench_perf(
    runs: int = typer.Option(6, "--runs", help="measured runs per cell (llama-benchy --runs)"),
    warmup_runs: int = typer.Option(
        1, "--warmup-runs", min=0, max=1, help="discarded warmup runs per cell: 1 (llama-benchy's own) or 0"
    ),
    repeat: int = typer.Option(1, "--repeat", help="independent gated sweeps (default: one sweep, 6 runs per cell)"),
    depths: str = typer.Option(
        ",".join(str(d) for d in E2E_DEPTHS if d <= _E2E_MAX_CTX),
        "--depths",
        help="context depths (hardcoded default cap: e2e MAX_CTX=32K; pass --depths explicitly to go deeper)",
    ),
    concurrency: str = typer.Option("1,2,4", "--concurrency"),
    pp: int = typer.Option(2048, "--pp"),
    tg: int = typer.Option(128, "--tg"),
    exact_tg: bool = typer.Option(
        True, "--exact-tg/--no-exact-tg", help="pin output length to --tg (kills EOS variance)"
    ),
    gate: bool = typer.Option(True, "--gate/--no-gate"),
    confirm: int = typer.Option(3, "--confirm", help="clean-window confirm samples"),
    gate_timeout: float = typer.Option(3600.0, "--gate-timeout"),
    label: str | None = typer.Option(None, "--label", help="backend label for the history log"),
    api_key: str | None = typer.Option(None, "--api-key"),
    model: str | None = typer.Option(None, "--model"),
    config: str | None = typer.Option(None, "--config"),
    image: str | None = typer.Option(None, "--image"),
    port: int | None = typer.Option(None, "--port"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
):
    """End-to-end perf bench (gated clean window, raw JSON, history log)."""
    s = settings(model, config, image, port)
    layout = load_layout()

    def split_ints(v):
        return [int(x) for x in str(v).split(",") if x.strip()]

    try:
        benchy.run_perf(
            s,
            layout,
            runs=runs,
            warmup_runs=warmup_runs,
            exact_tg=exact_tg,
            repeat=repeat,
            depths=split_ints(depths),
            concurrency=split_ints(concurrency),
            pp=pp,
            tg=tg,
            gate=gate,
            confirm=confirm,
            gate_timeout_s=gate_timeout,
            api_key=api_key,
            label=label,
        )
    except benchy.BenchError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if plot:
        try:
            charts.render_all(layout)
        except RuntimeError as e:
            typer.secho(f"(plots skipped: {e})", fg=typer.colors.YELLOW, err=True)
        try:
            readme.render_readme(layout)
        except (RuntimeError, FileNotFoundError) as e:
            typer.secho(f"(readme skipped: {e})", fg=typer.colors.YELLOW, err=True)


def _ab_legs(
    specs: str, default_model: str, default_image: str, entries: list[ConfigEntry]
) -> list[tuple[str, str, str]]:
    """Parse ``--backends`` into ``(model, image, quant)`` legs.

    Each element is one of:
      * ``<config>``            — the default model's config, served from
                                   ``default_image``;
      * ``<image>:<config>``    — the default model's config pinned to an
                                   image (the last ``:`` splits, so the image
                                   may carry its own registry port / tag);
      * ``<model>/<config>``    — a different model (``vendor/Model``) with
                                   its config, served from ``default_image``;
      * ``<image>:<model>/<config>`` — the same, with the image pinned too
                                   (the last ``:`` splits the image off).
    """
    quants = {e.quant for e in entries if e.model == default_model}
    model_quants = {(e.model, e.quant) for e in entries}
    legs: list[tuple[str, str, str]] = []
    for spec in (b.strip() for b in specs.split(",")):
        if not spec:
            continue
        if ":" in spec:
            image, _, spec = spec.rpartition(":")
            if not image.strip():
                raise ValueError(f"bad leg '{spec}' — expected '<config>', '<model>/<config>' or '<image>:<config>'")
        else:
            image = None
        if "/" in spec:
            model, _, quant = spec.rpartition("/")
            if not model or not quant or model.count("/") != 1:
                raise ValueError(f"bad leg '{spec}' — expected '<config>', '<model>/<config>' or '<image>:<config>'")
            if (model, quant) not in model_quants:
                raise ValueError(f"unknown model config '{model}/{quant}' — available configs: mjolnir model list")
            legs.append((model, image or default_image, quant))
        else:
            if spec not in quants:
                raise ValueError(
                    f"unknown config '{spec}' for model {default_model} — available configs: mjolnir model list"
                )
            legs.append((default_model, image or default_image, spec))
    if not legs:
        raise ValueError("--backends is empty")
    return legs


@app.command("ab")
def bench_ab(
    ctx: typer.Context,
    backends: str = typer.Option(
        legs_.bench_legs("bench.ab"),
        "--backends",
        help="comma-separated legs: each is "
        "'<config>' (the --model/state "
        "model, served from --image), "
        "'<image>:<config>', "
        "'<model>/<config>' or "
        "'<image>:<model>/<config>' — "
        "available: mjolnir model list",
    ),
    depths: str = typer.Option(
        ",".join(str(d) for d in E2E_DEPTHS if d <= _E2E_MAX_CTX),
        "--depths",
        help="context depths (tokens already in the KV); defaults to the 32K e2e scope —"
        " pass deeper values (e.g. 65536,131072) for deliberate deep-cell runs",
    ),
    runs: int = typer.Option(6, "--runs"),
    repeat: int = typer.Option(1, "--repeat"),
    gate: bool = typer.Option(True, "--gate/--no-gate"),
    model: str | None = typer.Option(None, "--model"),
    image: str | None = typer.Option(
        None, "--image", help="image for bare-config legs (default: $MJOLNIR_IMAGE / built-in default)"
    ),
    port: int | None = typer.Option(None, "--port"),
    dry_run: bool = typer.Option(False, "--dry-run", help="print the resolved legs, run nothing"),
):
    """Headline A/B: restart the server per leg, gated perf bench for each,
    one history row-set per leg.

    Each leg is a model config (quant), optionally model-qualified and/or
    image-pinned: '<config>', '<image>:<config>', '<model>/<config>' or
    '<image>:<model>/<config>'. The image carries the backend (kernel stack
    is baked in); the config (configs/<model>/<quant>/config.yaml, repo or local)
    carries the serving parameters. Bare configs use --model/--image.
    Compare images on one model and/or models on one image. Charts
    re-render at the end."""
    s = settings(model, None, image, port)
    layout = load_layout()
    entries = scan_all_configs(layout)
    try:
        legs = _ab_legs(_platform_backends(ctx, s, "bench.ab", backends), s.model, s.image, entries)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(4) from e

    if dry_run:
        for m_, img, q in legs:
            name = q if m_ == s.model else f"{m_}/{q}"
            typer.echo(f"   ▸ {name:<34} ({img})")
        return
    for _m, img, q in legs:
        if q != DEFAULT_QUANT and e2e.is_mjolnir({"image": img}):
            typer.secho(
                f"note: {q} on {img} is not native vLLM (the Mjolnir image patches FlashInfer too) — it is kept in "
                f"history but never charted; measure native backends on {STOCK_IMAGE}",
                fg=typer.colors.YELLOW,
            )
    run_legs(
        s,
        layout,
        [(m, i, q, None) for m, i, q in legs],
        runs=runs,
        repeat=repeat,
        gate=gate,
        depths=[int(x) for x in depths.replace(" ", ",").split(",") if x.strip()],
    )
    rerender(layout)


@app.command(
    "accuracy",
    context_settings={**HELP_CTX, "allow_extra_args": True, "ignore_unknown_options": True},
)
def bench_accuracy(
    ctx: typer.Context,
    backends: str = typer.Option(
        legs_.bench_legs("bench.accuracy"),
        "--backends",
        help="comma-separated legs, as in 'bench ab': '<config>', '<image>:<config>', '<model>/<config>' or "
        "'<image>:<model>/<config>' (default: mjolnir_cli.legs)",
    ),
    restart: bool = typer.Option(
        True,
        "--restart/--no-restart",
        help="serve each leg (restarts the server; the GPU must be yours) — --no-restart measures the running "
        "server as one leg (pass its config with --backends)",
    ),
    model: str | None = typer.Option(None, "--model"),
    image: str | None = typer.Option(None, "--image", help="image for bare-config legs"),
    port: int | None = typer.Option(None, "--port"),
    dry_run: bool = typer.Option(False, "--dry-run", help="print the legs and the tool-eval-bench command"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
):
    """Model quality per serving config with tool-eval-bench: does fp6 KV /
    the fp8 lm_head keep the model's answers?

    Default per leg: the 69 standard tool-calling scenarios + the 28 Hard Mode
    ones (`tool-eval-bench run --hardmode --seed 42 --timeout 600`). Anything
    after `--` replaces that and is forwarded verbatim (the leg's --base-url is
    added), e.g. `-- run --hardmode --no-think --trials 3` or
    `-- --gsm8k --mmlu --ifeval --skip-tool-eval --gsm8k-limit 200`.
    Results: benchmarks/raw/accuracy/<run>/accuracy.json (committed; the
    tool's SQLite, reports and the server log stay next to it, untracked);
    docs/platforms/<platform>/kernel/accuracy.md is rendered from the newest
    result per config and suite."""
    from mjolnir_cli import accuracy

    s = settings(model, None, image, port)
    layout = load_layout()
    entries = scan_all_configs(layout)
    try:
        legs = _ab_legs(_platform_backends(ctx, s, "bench.accuracy", backends), s.model, s.image, entries)
    except ValueError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(4) from e
    passthrough = list(ctx.args)
    if not restart and len(legs) != 1:
        typer.secho("--no-restart measures the running server: give exactly one leg", fg=typer.colors.RED, err=True)
        raise typer.Exit(2)
    if dry_run:
        try:
            tool = accuracy.find_tool()
        except accuracy.AccuracyError as e:
            tool = [f"<{e}>"]
        for m_, img, q in legs:
            typer.echo(f"{m_}/{q} on {img}:")
            typer.echo("  " + shlex.join(tool + accuracy.tool_args(passthrough, s.base_url)))
        return
    if restart:
        typer.secho(
            "bench accuracy restarts the vLLM server for each leg — the GPU must be yours for the whole run.",
            fg=typer.colors.YELLOW,
        )
    elif not dockerctl.container_running():
        typer.secho("--no-restart: no vLLM server is running (mjolnir serve up)", fg=typer.colors.RED, err=True)
        raise typer.Exit(3)
    try:
        out = accuracy.run_accuracy(s, layout, legs, passthrough, restart=restart)
    except accuracy.AccuracyError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    print_accuracy(json.loads(out.read_text()))
    typer.secho(f"wrote {out}", fg=typer.colors.GREEN)
    if plot:
        rerender(layout)


def run_legs(s: Settings, layout, legs: list[tuple], **perf) -> None:
    """Serve each (model, image, config, label) leg in turn — the server is
    restarted per leg on purpose — run one gated perf bench on it, and stop
    the leg's server when it is done (or fails), so no vLLM stays up holding
    the GPU after the bench."""
    for leg_model, leg_image, quant, label in legs:
        s.model, s.image, s.quant = leg_model, leg_image, quant
        s.label = label
        typer.secho(f"\n{'=' * 62}\n  leg: {leg_model}/{quant}  (image {leg_image})\n{'=' * 62}", fg=typer.colors.CYAN)
        dockerctl.serve_down(s)
        try:
            dockerctl.serve_up(s, wait=True)
            benchy.run_perf(s, layout, warmup_runs=1, exact_tg=True, **perf)
        except benchy.BenchError as e:
            typer.secho(str(e), fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
        finally:
            typer.secho(f"  leg done: stopping the vLLM server ({leg_image})", fg=typer.colors.CYAN)
            dockerctl.serve_down(s)


@app.command("e2e")
def bench_e2e(
    ctx: typer.Context,
    official_image: str = typer.Option(STOCK_IMAGE, "--official-image", help="the upstream vLLM image (baseline)"),
    official_config: str = typer.Option(
        legs_.side_configs("bench.e2e", legs_.OFFICIAL)[0],
        "--official-config",
        help="config served on the official image (stock backends only)",
    ),
    image: str = typer.Option(DEFAULT_IMAGE, "--image", help="the Mjolnir image"),
    config: str = typer.Option(
        legs_.side_configs("bench.e2e", legs_.MJOLNIR)[0], "--config", help="config served on the Mjolnir image"
    ),
    model: str | None = typer.Option(None, "--model"),
    runs: int = typer.Option(6, "--runs", help="measured runs per cell"),
    repeat: int = typer.Option(1, "--repeat", help="independent gated sweeps per leg"),
    depths: str = typer.Option(
        ",".join(str(d) for d in E2E_DEPTHS if d <= _E2E_MAX_CTX),
        "--depths",
        help="context depths (tokens already in the KV); the comparison shows up to 32K",
    ),
    concurrency: str = typer.Option("1,2,4", "--concurrency"),
    pp: int = typer.Option(2048, "--pp", help="prompt tokens per request (prefill)"),
    tg: int = typer.Option(128, "--tg", help="generated tokens per request (decode)"),
    gate: bool = typer.Option(True, "--gate/--no-gate"),
    port: int | None = typer.Option(None, "--port"),
    only: str | None = typer.Option(
        None,
        "--only",
        help="run one leg: 'mjolnir' or 'official'; the comparison pairs it with the other side's latest record",
    ),
    also: str = typer.Option(
        ",".join(legs_.side_configs("bench.e2e", legs_.MJOLNIR)[1:]),
        "--also",
        help="more legs to measure after the pair, comma-separated: a config (Mjolnir image) or "
        "official:<config> / mjolnir:<config>; '' = none. They land in the history (bench compare "
        "--config <cfg>); the README table, charts and infographic stay on --config",
    ),
    optional: bool = typer.Option(
        False,
        "--optional",
        help="also measure the opt-in legs (legs.OPTIONAL: DSpark and DFlash2 on the official and the Mjolnir "
        "image) — hours per leg",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="print the serve commands, run nothing"),
    allow_stale_image: bool = typer.Option(
        False, "--allow-stale-image", help="benchmark a Mjolnir image older than the checkout's kernel"
    ),
):
    """Official vLLM image vs the Mjolnir image, end to end: decode and prefill
    throughput, time to first token and inter-token latency per context x
    concurrency. Serves each image in turn (the server is restarted per leg),
    benchmarks it with llama-benchy, then prints the comparison and re-renders
    the README (infographic + table)."""
    s = settings(model, None, None, port)
    layout = load_layout()

    def ints(v: str) -> list[int]:
        return [int(x) for x in v.replace(" ", ",").split(",") if x.strip()]

    # The typer defaults are the default platform's leg table, bound at import
    # time — on another platform an unset flag re-resolves there (the sentinel
    # shared with bench ab / accuracy); an explicit flag always wins. On a
    # research platform the Mjolnir side is empty: no Mjolnir leg is served.
    platform = s.platform or DEFAULT_PLATFORM  # resolve() always sets it; a direct Settings serves the default table
    plat_ls = legs_.available_serving_legs("bench.e2e", platform, s.model)
    plat_official = next((q for side, q in plat_ls if side == legs_.OFFICIAL), None)
    plat_mj = [q for side, q in plat_ls if side == legs_.MJOLNIR]
    official_cfg = platform_leg(ctx, "official_config", platform, official_config, plat_official)
    mj_cfg = platform_leg(ctx, "config", platform, config, plat_mj[0] if plat_mj else None)
    also_cfg = platform_leg(ctx, "also", platform, also, ",".join(plat_mj[1:])) or ""
    official_label = f"vLLM {VLLM_VERSION} (official image)"

    def leg_for(side: str, q: str) -> tuple:
        return (
            s.model,
            official_image if side == legs_.OFFICIAL else image,
            q,
            official_label if side == legs_.OFFICIAL else None,
        )

    pair = [(legs_.OFFICIAL, official_cfg), (legs_.MJOLNIR, mj_cfg)]
    if only:
        side = only.strip().lower()
        if side not in ("mjolnir", "official"):
            typer.secho(f"--only must be 'mjolnir' or 'official', got {only!r}", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        pair = [(sd, q) for sd, q in pair if sd == side]
    legs = [leg_for(sd, q) for sd, q in pair if q]
    extra = [legs_.parse_leg(q) for q in also_cfg.split(",") if q.strip()]
    if optional:
        extra += list(legs_.OPTIONAL["bench.e2e"])
    side_only = only.strip().lower() if only else None
    for side, q in dict.fromkeys(extra):
        if side_only and side != side_only:
            continue
        if (side == legs_.OFFICIAL and q != official_cfg) or (side == legs_.MJOLNIR and q != mj_cfg):
            legs.append(leg_for(side, q))
    stale = dockerctl.stale_image(image) if any(leg[1] == image for leg in legs) else None
    if stale and not dry_run:
        if not allow_stale_image:
            typer.secho(f"{stale} (or --allow-stale-image)", fg=typer.colors.RED, err=True)
            raise typer.Exit(2)
        typer.secho(f"warning: {stale}", fg=typer.colors.YELLOW, err=True)
    if dry_run:
        for m_, img, q, _ in legs:
            s.model, s.image, s.quant = m_, img, q
            dockerctl.serve_up(s, wait=False, dry_run=True)
        return
    typer.secho(
        "bench e2e restarts the vLLM server for each image — the GPU must be yours for the whole run.",
        fg=typer.colors.YELLOW,
    )
    run_legs(
        s,
        layout,
        legs,
        runs=runs,
        repeat=repeat,
        gate=gate,
        depths=ints(depths),
        concurrency=ints(concurrency),
        pp=pp,
        tg=tg,
    )
    print_compare(layout, mj_cfg or config, official_config=official_cfg, model=s.model)
    measured = [(img, q) for _, img, q, _ in legs if q not in (mj_cfg, official_cfg)]
    if measured:
        typer.echo("optional legs — compare them with:")
        offs = [q for img, q in measured if img == official_image]
        for img, q in measured:
            if img != image:
                continue
            twin = next((o for o in offs if o.split("_")[-1] == q.split("_")[-1]), None)
            typer.echo(
                f"  mjolnir bench compare --model {s.model} --config {q}"
                + (f"   |   --official-config {twin} --config {q}" if twin else "")
            )
    rerender(layout)


@app.command("compare")
def bench_compare(
    config: str | None = typer.Option(None, "--config", help="Mjolnir-side config (default: the Mjolnir backend)"),
    official_config: str | None = typer.Option(
        None, "--official-config", help="official-side config (default: the stock baseline, NVFP4)"
    ),
    as_json: bool = typer.Option(False, "--json", "-j"),
    model: str | None = typer.Option(None, "--model", help="whose runs to pair (default: the active model)"),
):
    """Official vLLM image vs Mjolnir image from the history — no new run.
    `--official-config NVFP4_DSPARK --config NVFP4_MJOLNIR_E2M3_DSPARK` compares
    the same drafter on both images; both sides are runs of one model."""
    model = settings(model, None, None, None).model
    raise typer.Exit(print_compare(load_layout(), config, as_json, official_config, model))


@app.command("prefix")
def bench_prefix(
    length: int = typer.Option(16384, "--length", min=2, help="input tokens, leave room for one output token"),
    edit: int | None = typer.Option(None, "--edit", min=1, help="zero-based changed token (default: 80% of length)"),
    model: str | None = typer.Option(None, "--model"),
    config: str | None = typer.Option(None, "--config"),
    port: int | None = typer.Option(None, "--port"),
    api_key: str | None = typer.Option(None, "--api-key"),
    gate_timeout: float = typer.Option(3600.0, "--gate-timeout", min=1),
    dry_run: bool = typer.Option(False, "--dry-run"),
    as_json: bool = typer.Option(False, "--json", "-j"),
):
    """Check prefix cache hits for a fresh prompt, an exact repeat and a late edit on the running server."""
    from mjolnir_cli.prefix import PrefixError, probe

    s = settings(model, config, None, port)
    if edit is None:
        edit = length * 4 // 5
    if edit >= length:
        raise typer.BadParameter("--edit must be smaller than --length")
    plan = {"model": s.served_model, "url": s.base_url, "length": length, "edit": edit}
    if dry_run:
        typer.echo(json.dumps(plan, indent=2))
        return
    try:
        samples = probe(s, length, edit, api_key, gate_timeout)
    except PrefixError as e:
        typer.secho(str(e), fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e
    if as_json:
        typer.echo(json.dumps({**plan, "samples": samples}, indent=2))
        return
    for sample in samples:
        typer.echo(f"{sample['case']:>6}  {sample['cached_tokens']:,} / {length:,} cached tokens")
