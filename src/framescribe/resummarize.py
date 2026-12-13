"""Regenerate notes from ``metadata.json`` alone, for example with a different model.

Nothing here touches the original video, ffmpeg, Whisper, OCR or a vision model: the input is
the portable metadata file and the only backends are the summarizer (and, when asked, the
Open WebUI client).

Target resolution:

* a path to a ``metadata.json``: the notes folder is derived from its location. A file at
  ``<notes_dir>/assets/<slug>/metadata.json`` writes ``<notes_dir>/<slug>.md``, so a copied
  ``assets/<slug>/`` folder re-summarizes next to its own notes folder.
* a slug: ``<notes_dir>/assets/<slug>/metadata.json`` with ``notes_dir`` from the settings.
* ``--all``: every ``<notes_dir>/assets/*/metadata.json`` from the settings, sorted by slug.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from framescribe.config import Settings
from framescribe.errors import MetadataError, SyncError
from framescribe.ledger import Ledger, VideoRow
from framescribe.llm import LlmClient
from framescribe.metadata import (
    ASSETS_DIR,
    METADATA_NAME,
    VideoMetadata,
    is_valid_slug,
    load_metadata,
)
from framescribe.owui import OpenWebUISync
from framescribe.pipeline import iso_utc, utc_now
from framescribe.summarize import render_note
from framescribe.util import atomic_write_text, sha256_bytes

log = logging.getLogger(__name__)

Status = Literal["resummarized", "dry-run", "failed"]


@dataclass(frozen=True)
class Target:
    metadata_file: Path
    notes_dir: Path  # where the note is written; images live under ``notes_dir/assets``

    @property
    def label(self) -> str:
        return self.metadata_file.parent.name


@dataclass
class ResummarizeResult:
    label: str
    status: Status
    note_path: Path | None = None
    ledger: str | None = None  # "updated" when the video is tracked, else "untracked"
    sync_action: str | None = None
    error: str | None = None


def target_for_file(metadata_file: Path) -> Target:
    """Target for an explicit ``metadata.json``; the layout decides the notes folder."""
    path = metadata_file.expanduser().resolve()
    if not path.is_file():
        raise MetadataError(f"metadata file not found: {metadata_file}")
    if path.name != METADATA_NAME or path.parent.parent.name != ASSETS_DIR:
        raise MetadataError(
            f"{metadata_file} is not laid out as <notes_dir>/{ASSETS_DIR}/<slug>/{METADATA_NAME}"
        )
    return Target(path, path.parent.parent.parent)


def target_for_slug(settings: Settings, slug: str) -> Target:
    path = settings.notes_dir / ASSETS_DIR / slug / METADATA_NAME
    if not path.is_file():
        raise MetadataError(f"no metadata for slug '{slug}': {path} does not exist")
    return Target(path, settings.notes_dir)


def resolve_targets(settings: Settings, target: str | None, all_targets: bool) -> list[Target]:
    """Targets to process, in deterministic order. ``target`` is ignored with ``all_targets``."""
    if all_targets:
        files = sorted((settings.notes_dir / ASSETS_DIR).glob(f"*/{METADATA_NAME}"))
        return [Target(f, settings.notes_dir) for f in files]
    if not target:
        raise MetadataError("give a TARGET (a slug or a metadata.json path) or use --all")
    if is_valid_slug(target):
        return [target_for_slug(settings, target)]
    return [target_for_file(Path(target))]


def _find_row(
    ledger: Ledger | None, settings: Settings, target: Target, data: VideoMetadata
) -> VideoRow | None:
    """The ledger row for this video, or None when it is not tracked on this machine.

    A row matches on slug and relative source path, and only when the note belongs to the
    configured notes folder; a copied folder from elsewhere never touches the ledger.
    """
    if ledger is None or target.notes_dir.resolve() != settings.notes_dir.resolve():
        return None
    for row in ledger.all_videos():
        if row.slug == data.slug and row.rel_path == data.source:
            return row
    return None


def resummarize_one(
    target: Target,
    settings: Settings,
    llm: LlmClient | None,
    ledger: Ledger | None = None,
    sync_client: OpenWebUISync | None = None,
    dry_run: bool = False,
    now: Callable[[], datetime] = utc_now,
) -> ResummarizeResult:
    data = load_metadata(target.metadata_file)
    if target.metadata_file.parent.name != data.slug:
        raise MetadataError(
            f"{target.metadata_file}: folder name does not match slug '{data.slug}'"
        )
    note_path = target.notes_dir / f"{data.slug}.md"
    if dry_run:
        return ResummarizeResult(data.slug, "dry-run", note_path)
    if llm is None:
        raise RuntimeError("an LLM client is required unless dry_run is set")
    text = render_note(
        llm,
        data,
        settings.chunking,
        settings.ocr.min_chars,
        iso_utc(now()),
        str(settings.llm.model),
    )
    atomic_write_text(note_path, text)
    result = ResummarizeResult(data.slug, "resummarized", note_path, ledger="untracked")
    row = _find_row(ledger, settings, target, data)
    if row is not None and ledger is not None:
        _record_note(ledger, row, note_path, text)
        result.ledger = "updated"
    if sync_client is not None:
        try:
            result.sync_action = _sync(sync_client, ledger, row, note_path)
        except SyncError as exc:
            raise SyncError(f"note written to {note_path} but sync failed: {exc}") from exc
    return result


def _record_note(ledger: Ledger, row: VideoRow, note_path: Path, text: str) -> None:
    """New note hash, and drop the sync marker so Open WebUI refreshes the note.

    The previous Open WebUI file id and hash stay, so the next sync replaces the old upload.
    """
    ledger.set_note(row.id, note_path.name, sha256_bytes(text.encode("utf-8")))
    ledger.clear_stage(row.id, "owui_sync")


def _sync(
    client: OpenWebUISync, ledger: Ledger | None, row: VideoRow | None, note_path: Path
) -> str:
    if row is None or ledger is None:
        return client.sync(note_path).action  # untracked: nothing to replace or record
    result = client.sync(note_path, row.owui_file_id, row.owui_note_sha256)
    ledger.set_owui(row.id, result.file_id, result.note_sha256)
    ledger.mark_stage(row.id, "owui_sync", {"action": result.action})
    return result.action


def resummarize_all(
    targets: list[Target],
    settings: Settings,
    llm: LlmClient | None,
    ledger: Ledger | None = None,
    sync_client: OpenWebUISync | None = None,
    dry_run: bool = False,
    on_result: Callable[[ResummarizeResult], None] | None = None,
    now: Callable[[], datetime] = utc_now,
) -> list[ResummarizeResult]:
    """Process every target; one failure is reported and the rest still run."""
    results = []
    for target in targets:
        try:
            result = resummarize_one(target, settings, llm, ledger, sync_client, dry_run, now)
        except Exception as exc:
            log.debug("%s failed", target.metadata_file, exc_info=True)
            result = ResummarizeResult(target.label, "failed", error=str(exc))
        results.append(result)
        if on_result:
            on_result(result)
    return results
