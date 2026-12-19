"""Command-line entry point: process, resummarize, watch, status, sync, config, version."""

from __future__ import annotations

import json
import logging
import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer

from framescribe import __version__
from framescribe.config import ConfigError, Settings, load_settings
from framescribe.errors import FramescribeError
from framescribe.ledger import CORE_STAGES, Ledger, VideoRow
from framescribe.llm import make_llm_client
from framescribe.pipeline import (
    Pipeline,
    VideoResult,
    build_backends,
    build_sync,
    discover_videos,
    ensure_outputs_outside,
    sync_pending,
)
from framescribe.resummarize import (
    ResummarizeResult,
    resolve_targets,
    resummarize_all,
)
from framescribe.watcher import Watcher

app = typer.Typer(
    name="framescribe",
    help="Turn tutorial and lecture videos into timestamped Markdown study notes.",
    no_args_is_help=True,
    add_completion=False,
)


class VlmMode(StrEnum):
    off = "off"
    auto = "auto"
    all = "all"


class Provider(StrEnum):
    ollama = "ollama"
    openai = "openai"
    anthropic = "anthropic"


ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to config.toml (default: XDG config location)."),
]
ForceOption = Annotated[
    bool, typer.Option("--force", help="Redo every stage, ignoring checkpoints.")
]
DryRunOption = Annotated[
    bool, typer.Option("--dry-run", help="Show what would run; change nothing.")
]
VlmOption = Annotated[
    VlmMode | None, typer.Option("--vlm-mode", help="Override vlm.mode: off, auto or all.")
]
SyncOption = Annotated[
    bool | None,
    typer.Option("--sync/--no-sync", help="Sync notes to Open WebUI (default: openwebui.enabled)."),
]
PdfOption = Annotated[
    bool | None,
    typer.Option("--pdf/--no-pdf", help="Export a PDF per note (default: output.pdf)."),
]
KeepMarkdownOption = Annotated[
    bool | None,
    typer.Option(
        "--keep-markdown/--no-keep-markdown",
        help="Keep the .md after the PDF is verified (default: output.keep_markdown).",
    ),
]
KeepArtifactsOption = Annotated[
    bool | None,
    typer.Option(
        "--keep-artifacts/--no-keep-artifacts",
        help="Keep slide images, assets folder and metadata.json (default: output.keep_artifacts).",
    ),
]


def _fail(message: str, code: int = 2) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code)


def _load(
    config: Path | None,
    vlm_mode: VlmMode | None = None,
    llm: dict[str, str] | None = None,
    output: dict[str, bool | None] | None = None,
) -> Settings:
    overrides: dict[str, Any] = {}
    picked = {k: v for k, v in (output or {}).items() if v is not None}
    if picked:
        overrides["output"] = picked
    if vlm_mode:
        overrides["vlm"] = {"mode": vlm_mode.value}
    if llm:
        overrides["llm"] = llm
    try:
        settings = load_settings(config, overrides=overrides or None)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    if settings.nice is not None and hasattr(os, "nice"):
        os.nice(settings.nice)  # inherited by ffmpeg child processes
    return settings


def _report(result: VideoResult) -> None:
    if result.status == "processed":
        extra = f" (sync: {result.sync_action})" if result.sync_action else ""
        ran = ", ".join(result.ran) or "-"
        typer.echo(f"[processed] {result.rel_path} -> {result.note_file}{extra}  ran: {ran}")
    elif result.status == "skipped":
        typer.echo(f"[skipped]   {result.rel_path}  (already complete)")
    elif result.status == "dry-run":
        plan = ", ".join(result.ran) if result.ran else "nothing (already complete)"
        typer.echo(f"[dry-run]   {result.rel_path}  would run: {plan}")
    else:
        typer.echo(f"[failed]    {result.rel_path}: {result.error}", err=True)


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command("config")
def show_config(config: ConfigOption = None) -> None:
    """Print the effective configuration (secrets masked)."""
    settings = _load(config)
    typer.echo(json.dumps(settings.redacted(), indent=2))


@app.command()
def process(
    paths: Annotated[list[Path], typer.Argument(help="Video files or folders to process.")],
    config: ConfigOption = None,
    force: ForceOption = False,
    vlm_mode: VlmOption = None,
    sync: SyncOption = None,
    dry_run: DryRunOption = False,
    pdf: PdfOption = None,
    keep_markdown: KeepMarkdownOption = None,
    keep_artifacts: KeepArtifactsOption = None,
) -> None:
    """Turn videos into study notes (PDF by default). Finished videos are skipped."""
    settings = _load(
        config,
        vlm_mode,
        output={"pdf": pdf, "keep_markdown": keep_markdown, "keep_artifacts": keep_artifacts},
    )
    for path in paths:
        if not path.exists():
            raise _fail(f"no such file or folder: {path}")
    with_sync = settings.openwebui.enabled if sync is None else sync
    results: list[VideoResult] = []
    try:
        with Ledger(settings.ledger_path, readonly=dry_run) as ledger:
            backends = None if dry_run else build_backends(settings, with_sync=with_sync)
            pipeline = Pipeline(settings, ledger, backends)
            for path in paths:
                results += pipeline.process_path(
                    path, force=force, dry_run=dry_run, sync=with_sync, on_result=_report
                )
    except FramescribeError as exc:
        raise _fail(str(exc)) from exc
    except ConfigError as exc:
        raise _fail(str(exc)) from exc
    failed = sum(r.status == "failed" for r in results)
    if not results:
        typer.echo("no videos found")
    typer.echo(f"{len(results)} video(s): {failed} failed")
    if failed:
        raise typer.Exit(1)


def _report_resummarize(result: ResummarizeResult, settings: Settings) -> None:
    if result.status == "failed":
        typer.echo(f"[failed]       {result.label}: {result.error}", err=True)
    elif result.status == "dry-run":
        llm = settings.llm
        typer.echo(
            f"[dry-run]      {result.label}  would write {result.note_path}"
            f"  (provider: {llm.provider}, model: {llm.model})"
        )
    else:
        extra = f"  sync: {result.sync_action}" if result.sync_action else ""
        typer.echo(
            f"[resummarized] {result.label} -> {result.note_path}"
            f"  (model: {settings.llm.model}, ledger: {result.ledger}){extra}"
        )


@app.command()
def resummarize(
    target: Annotated[
        str | None,
        typer.Argument(
            help="A video slug in the notes folder, or a path to a metadata.json. "
            "Ignored with --all."
        ),
    ] = None,
    config: ConfigOption = None,
    all_targets: Annotated[
        bool, typer.Option("--all", help="Re-summarize every saved video (notes and archive).")
    ] = False,
    provider: Annotated[
        Provider | None, typer.Option("--provider", help="Override llm.provider.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Override llm.model.")] = None,
    sync: Annotated[
        bool, typer.Option("--sync", help="Push the regenerated notes to Open WebUI.")
    ] = False,
    dry_run: DryRunOption = False,
    pdf: PdfOption = None,
    keep_markdown: KeepMarkdownOption = None,
    keep_artifacts: KeepArtifactsOption = None,
) -> None:
    """Regenerate notes from saved metadata only (no video, ffmpeg, Whisper or OCR needed)."""
    llm_overrides = {}
    if provider:
        llm_overrides["provider"] = provider.value
    if model:
        llm_overrides["model"] = model
    settings = _load(
        config,
        llm=llm_overrides,
        output={"pdf": pdf, "keep_markdown": keep_markdown, "keep_artifacts": keep_artifacts},
    )
    try:
        targets = resolve_targets(settings, target, all_targets)
        llm = None if dry_run else make_llm_client(settings.llm, settings.ollama)
        sync_client = build_sync(settings) if sync and not dry_run else None
        # An absent ledger is not an error and is never created here.
        use_ledger = not dry_run and settings.ledger_path.exists()
        ledger = Ledger(settings.ledger_path) if use_ledger else None
        try:
            results = resummarize_all(
                targets,
                settings,
                llm,
                ledger,
                sync_client,
                dry_run,
                on_result=lambda r: _report_resummarize(r, settings),
            )
        finally:
            if ledger is not None:
                ledger.close()
    except FramescribeError as exc:
        raise _fail(str(exc)) from exc
    failed = sum(r.status == "failed" for r in results)
    if not results:
        typer.echo("no metadata.json files found")
    typer.echo(f"{len(results)} note(s): {failed} failed")
    if failed:
        raise typer.Exit(1)


@app.command()
def watch(
    directory: Annotated[Path, typer.Argument(help="Folder to watch for new videos.")],
    config: ConfigOption = None,
    vlm_mode: VlmOption = None,
    sync: SyncOption = None,
    once: Annotated[
        bool, typer.Option("--once", help="Process what is there once stable, then exit.")
    ] = False,
    pdf: PdfOption = None,
    keep_markdown: KeepMarkdownOption = None,
    keep_artifacts: KeepArtifactsOption = None,
) -> None:
    """Watch a folder; process each video once its size stops changing."""
    settings = _load(
        config,
        vlm_mode,
        output={"pdf": pdf, "keep_markdown": keep_markdown, "keep_artifacts": keep_artifacts},
    )
    if not directory.is_dir():
        raise _fail(f"not a folder: {directory}")
    with_sync = settings.openwebui.enabled if sync is None else sync
    root, _ = discover_videos(directory, settings)
    try:
        ensure_outputs_outside(settings, root)
        backends = build_backends(settings, with_sync=with_sync)
    except (ConfigError, FramescribeError) as exc:
        raise _fail(str(exc)) from exc
    with Ledger(settings.ledger_path) as ledger:
        pipeline = Pipeline(settings, ledger, backends)

        def handle(path: Path) -> None:
            _report(pipeline.process_video(path, root, sync=with_sync))

        watcher = Watcher(root, settings, handle)
        typer.echo(f"watching {root} (stable for {settings.watch.stable_seconds:g}s first)")
        try:
            watcher.run(until_idle=once)
        except KeyboardInterrupt:
            typer.echo("stopped")


def _state(row: VideoRow) -> str:
    if row.last_error:
        return "failed"
    if row.is_complete():
        return "complete"
    return "partial" if row.stages else "new"


@app.command()
def status(config: ConfigOption = None) -> None:
    """Show every video in the ledger and how far it got."""
    settings = _load(config)
    with Ledger(settings.ledger_path, readonly=True) as ledger:
        rows = ledger.all_videos()
    if not rows:
        typer.echo("no videos recorded yet")
        return
    for row in rows:
        done = sum(s in row.stages for s in CORE_STAGES)
        synced = row.owui_note_sha256 is not None and row.owui_note_sha256 == row.note_sha256
        line = (
            f"{_state(row):<9} {done}/{len(CORE_STAGES)} stages  "
            f"{'synced' if synced else 'not synced':<10}  {row.rel_path}"
        )
        typer.echo(line + (f"  error: {row.last_error}" if row.last_error else ""))
    complete = sum(_state(r) == "complete" for r in rows)
    typer.echo(f"{len(rows)} video(s), {complete} complete")


@app.command()
def sync(
    config: ConfigOption = None,
    force: ForceOption = False,
    dry_run: DryRunOption = False,
) -> None:
    """Push new or changed notes from the ledger to the Open WebUI Knowledge base."""
    settings = _load(config)
    try:
        with Ledger(settings.ledger_path, readonly=dry_run) as ledger:
            client = None if dry_run else build_sync(settings)
            outcomes = sync_pending(settings, ledger, client, force=force, dry_run=dry_run)
    except FramescribeError as exc:
        raise _fail(str(exc)) from exc
    for outcome in outcomes:
        detail = f": {outcome.error}" if outcome.error else ""
        typer.echo(f"[{outcome.action}] {outcome.rel_path}{detail}")
    failed = sum(o.action == "failed" for o in outcomes)
    typer.echo(f"{len(outcomes)} note(s): {failed} failed")
    if failed:
        raise typer.Exit(1)
