"""Resumable per-video pipeline.

Stages run strictly one after another and each writes a ledger checkpoint when it finishes,
so a crash resumes at the first unfinished stage and a finished video is skipped. Source
folders are only ever read.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from framescribe.config import ConfigError, Settings
from framescribe.errors import FramescribeError, SyncError
from framescribe.export import PdfRenderer, finalize_outputs
from framescribe.ffmpeg import Runner, build_audio_cmd, probe_duration, run_command
from framescribe.frames import Hasher, KeyframeExtractor, dhash_image
from framescribe.ledger import CORE_STAGES, Ledger, VideoRow, compute_fingerprint
from framescribe.llm import LlmClient, make_llm_client
from framescribe.metadata import VideoMetadata, metadata_path, save_metadata
from framescribe.models import Frame, FrameContext, Segment
from framescribe.ocr import OcrEngine, make_ocr_engine
from framescribe.owui import OpenWebUISync
from framescribe.summarize import render_note
from framescribe.transcribe import Transcriber, make_transcriber
from framescribe.util import atomic_write_text, sha256_bytes, slugify, title_from_stem
from framescribe.vision import analyze_frames
from framescribe.vlm import Captioner, OllamaVlm

log = logging.getLogger(__name__)

Status = Literal["processed", "skipped", "failed", "dry-run"]


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_utc(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Backends:
    """Everything with side effects, injectable so tests can fake each one."""

    transcriber: Transcriber
    llm: LlmClient
    ocr: OcrEngine | None = None
    vlm: Captioner | None = None
    sync: OpenWebUISync | None = None
    runner: Runner = run_command
    hasher: Hasher = dhash_image
    pdf_renderer: PdfRenderer | None = None  # None: WeasyPrint
    now: Callable[[], datetime] = utc_now


def build_backends(settings: Settings, with_sync: bool = False) -> Backends:
    """Real backends from settings. Heavy engines load lazily on first use."""
    vlm = OllamaVlm(settings.vlm, settings.ollama) if settings.vlm.mode != "off" else None
    return Backends(
        transcriber=make_transcriber(settings.whisper),
        llm=make_llm_client(settings.llm, settings.ollama),
        ocr=make_ocr_engine(settings.ocr) if settings.ocr.enabled else None,
        vlm=vlm,
        sync=build_sync(settings) if with_sync else None,
    )


def build_sync(settings: Settings) -> OpenWebUISync:
    return OpenWebUISync(settings.openwebui)


@dataclass
class VideoResult:
    rel_path: str
    status: Status
    ran: list[str] = field(default_factory=list)  # stages executed (or planned, in dry-run)
    cached: list[str] = field(default_factory=list)  # stages already checkpointed
    note_file: str | None = None
    sync_action: str | None = None
    error: str | None = None


def discover_videos(path: Path, settings: Settings) -> tuple[Path, list[Path]]:
    """(root, videos) for a file or directory. Hidden files and folders are ignored."""
    path = path.resolve()
    if path.is_file():
        return path.parent, [path]
    found = sorted(
        p
        for p in path.rglob("*")
        if p.is_file()
        and settings.is_video(p)
        and not any(part.startswith(".") for part in p.relative_to(path).parts)
    )
    return path, found


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def ensure_outputs_outside(settings: Settings, root: Path) -> None:
    """Sources are read-only: refuse any output location inside the scanned folder."""
    for label, location in (
        ("notes_dir", settings.notes_dir),
        ("work_dir", settings.work_dir),
        ("ledger_path", settings.ledger_path.parent),
    ):
        if _is_within(location, root):
            raise ConfigError(f"{label} is inside the source folder; sources are read-only")


class Pipeline:
    def __init__(self, settings: Settings, ledger: Ledger, backends: Backends | None) -> None:
        self.settings = settings
        self.ledger = ledger
        self.backends = backends

    # ------------------------------------------------------------------ public

    def process_path(
        self,
        path: Path,
        force: bool = False,
        dry_run: bool = False,
        sync: bool | None = None,
        on_result: Callable[[VideoResult], None] | None = None,
    ) -> list[VideoResult]:
        root, videos = discover_videos(path, self.settings)
        ensure_outputs_outside(self.settings, root)
        results = []
        for video in videos:
            result = self.process_video(video, root, force=force, dry_run=dry_run, sync=sync)
            results.append(result)
            if on_result:
                on_result(result)
        return results

    def process_video(
        self,
        video: Path,
        root: Path,
        force: bool = False,
        dry_run: bool = False,
        sync: bool | None = None,
    ) -> VideoResult:
        with_sync = self.settings.openwebui.enabled if sync is None else sync
        fp = compute_fingerprint(video, root)
        if dry_run:
            return self._plan(root, fp.rel_path, force, with_sync)
        if self.backends is None:
            raise RuntimeError("backends are required unless dry_run is set")
        slug = slugify(fp.rel_path)
        row, _changed = self.ledger.register(root, fp, slug)
        if force:
            self.ledger.reset_stages(row.id)
            row = self.ledger.get(row.id) or row
        required = [*CORE_STAGES, *(["owui_sync"] if with_sync else [])]
        pending = [s for s in required if s not in row.stages]
        note_exists = self._note_path(row).exists()
        output = self._output_file(row)
        if not pending and output is not None:
            if note_exists:
                self._backfill_metadata(row)
            return VideoResult(fp.rel_path, "skipped", cached=list(required), note_file=output)
        if pending == ["owui_sync"] and output is not None and not note_exists:
            # Only the PDF remains (the note was removed on purpose): nothing to upload.
            log.warning(
                "%s: Open WebUI sync is pending but only the PDF remains; "
                "run `framescribe resummarize %s --sync` to upload a fresh note",
                fp.rel_path,
                row.slug,
            )
            return VideoResult(
                fp.rel_path,
                "skipped",
                cached=[s for s in required if s != "owui_sync"],
                note_file=output,
            )
        try:
            result = self._run(video, row, with_sync, force)
        except Exception as exc:
            self.ledger.set_error(row.id, f"{type(exc).__name__}: {exc}")
            log.debug("%s failed", fp.rel_path, exc_info=True)
            done = self.ledger.get(row.id)
            return VideoResult(
                fp.rel_path,
                "failed",
                cached=sorted(done.stages) if done else [],
                error=str(exc),
            )
        self.ledger.set_error(row.id, None)
        return result

    # ------------------------------------------------------------------ internals

    def _note_path(self, row: VideoRow) -> Path:
        return self.settings.notes_dir / (row.note_file or f"{row.slug}.md")

    def _pdf_path(self, row: VideoRow) -> Path:
        return self.settings.notes_dir / f"{row.slug}.pdf"

    def _output_file(self, row: VideoRow) -> str | None:
        """Name of the finished output (the PDF, else the Markdown note), None if neither exists.

        A finished PDF-only video (note and artifacts removed on purpose) counts as complete.
        """
        for path in (self._pdf_path(row), self._note_path(row)):
            if path.exists():
                return path.name
        return None

    def _backfill_metadata(self, row: VideoRow) -> None:
        """Write a missing metadata.json for a finished video from its ledger checkpoints.

        Best effort and checkpoint-only: no backend runs, and a failure never fails the video.
        """
        assert self.backends is not None
        path = metadata_path(self.settings.notes_dir, row.slug)
        if path.exists():
            return
        transcript = self.ledger.stage_data(row.id, "transcript")
        vision = self.ledger.stage_data(row.id, "vision")
        if not transcript or vision is None:
            return
        try:
            save_metadata(
                path,
                VideoMetadata(
                    source=row.rel_path,
                    slug=row.slug,
                    title=title_from_stem(Path(row.rel_path).stem),
                    duration_s=transcript.get("duration"),
                    transcript_model=self.settings.whisper.model,
                    extracted_at=iso_utc(self.backends.now()),
                    segments=[Segment.from_dict(d) for d in transcript["segments"]],
                    contexts=[FrameContext.from_dict(d) for d in vision],
                ),
            )
        except (OSError, FramescribeError, KeyError, TypeError, ValueError):
            log.warning("could not backfill metadata for %s", row.rel_path, exc_info=True)

    def _plan(self, root: Path, rel_path: str, force: bool, with_sync: bool) -> VideoResult:
        row = self.ledger.lookup(root, rel_path)
        done = set() if force or row is None else row.stages
        required = [*CORE_STAGES, *(["owui_sync"] if with_sync else [])]
        pending = [s for s in required if s not in done]
        return VideoResult(
            rel_path, "dry-run", ran=pending, cached=[s for s in required if s in done]
        )

    def _run(self, video: Path, row: VideoRow, with_sync: bool, force: bool) -> VideoResult:
        assert self.backends is not None
        s, b, led = self.settings, self.backends, self.ledger
        ran: list[str] = []
        cached: list[str] = []
        work = s.work_dir / row.slug
        work.mkdir(parents=True, exist_ok=True)

        def stage_done(name: str) -> bool:
            return name in (led.get(row.id) or row).stages

        # audio + transcript
        if stage_done("transcript"):
            cached += ["audio", "transcript"]
            data = led.stage_data(row.id, "transcript")
        else:
            wav = work / "audio.wav"
            if not stage_done("audio") or not wav.exists():
                b.runner(build_audio_cmd(s.ffmpeg_bin, video, wav, s.frames.ffmpeg_threads))
                led.mark_stage(row.id, "audio", {"wav": wav.name})
                ran.append("audio")
            else:
                cached.append("audio")
            segments = b.transcriber.transcribe(wav)
            duration = probe_duration(s.ffprobe_bin, video, b.runner)
            if duration is None and segments:
                duration = segments[-1].end
            data = {"segments": [seg.to_dict() for seg in segments], "duration": duration}
            led.mark_stage(row.id, "transcript", data)
            ran.append("transcript")
            wav.unlink(missing_ok=True)
        segments = [Segment.from_dict(d) for d in data["segments"]]
        duration = data.get("duration")

        # keyframes
        rel_assets = f"assets/{row.slug}"
        frames_data = led.stage_data(row.id, "frames") if stage_done("frames") else None
        frames = [Frame.from_dict(d) for d in frames_data or []]
        if stage_done("frames") and all((s.notes_dir / f.path).exists() for f in frames):
            cached.append("frames")
        else:
            extractor = KeyframeExtractor(s.ffmpeg_bin, s.frames, b.runner, b.hasher)
            frames = extractor.extract(video, s.notes_dir / rel_assets, work, rel_assets)
            led.mark_stage(row.id, "frames", [f.to_dict() for f in frames])
            led.clear_stage(row.id, "vision")
            ran.append("frames")

        # visual context
        if stage_done("vision") and "frames" not in ran:
            cached.append("vision")
            contexts = [FrameContext.from_dict(d) for d in led.stage_data(row.id, "vision") or []]
        else:
            contexts = analyze_frames(frames, s.notes_dir, segments, s.ocr, s.vlm, b.ocr, b.vlm)
            led.mark_stage(row.id, "vision", [c.to_dict() for c in contexts])
            ran.append("vision")

        # portable metadata: written whenever vision just ran, and backfilled for videos whose
        # checkpoints predate it, so notes can later be regenerated without any extraction.
        extraction = VideoMetadata(
            source=row.rel_path,
            slug=row.slug,
            title=title_from_stem(Path(row.rel_path).stem),
            duration_s=duration,
            transcript_model=s.whisper.model,
            extracted_at=iso_utc(b.now()),
            segments=segments,
            contexts=contexts,
        )
        meta_file = metadata_path(s.notes_dir, row.slug)
        if "vision" in ran or not meta_file.exists():
            save_metadata(meta_file, extraction)

        # notes
        note_path = s.notes_dir / f"{row.slug}.md"
        if stage_done("notes") and "vision" not in ran and note_path.exists():
            cached.append("notes")
        else:
            text = render_note(
                b.llm, extraction, s.chunking, s.ocr.min_chars, iso_utc(b.now()), str(s.llm.model)
            )
            atomic_write_text(note_path, text)
            led.set_note(row.id, note_path.name, sha256_bytes(text.encode("utf-8")))
            led.mark_stage(row.id, "notes", {"file": note_path.name})
            led.clear_stage(row.id, "owui_sync")
            ran.append("notes")

        # optional Open WebUI sync
        sync_action = None
        current = led.get(row.id) or row
        if with_sync:
            if "owui_sync" in current.stages and current.owui_note_sha256 == current.note_sha256:
                cached.append("owui_sync")
            else:
                if b.sync is None:
                    raise SyncError("sync requested but no Open WebUI client is configured")
                result = b.sync.sync(
                    note_path, current.owui_file_id, current.owui_note_sha256, force=force
                )
                led.set_owui(row.id, result.file_id, result.note_sha256)
                led.mark_stage(row.id, "owui_sync", {"action": result.action})
                sync_action = result.action
                ran.append("owui_sync")

        shutil.rmtree(work, ignore_errors=True)

        # PDF export; the note and artifacts are only removed once the PDF is verified
        final = finalize_outputs(
            s,
            row.slug,
            note_path,
            (note_path.read_text(encoding="utf-8")),
            s.notes_dir,
            renderer=b.pdf_renderer,
        )
        if final.pdf_path is not None:
            led.mark_stage(row.id, "pdf", {"file": final.pdf_path.name})
            ran.append("pdf")
        return VideoResult(
            row.rel_path,
            "processed",
            ran=ran,
            cached=cached,
            note_file=final.pdf_path.name if final.pdf_path else note_path.name,
            sync_action=sync_action,
        )


@dataclass
class SyncOutcome:
    rel_path: str
    action: str  # uploaded, replaced, unchanged, duplicate, would-sync, missing, failed
    error: str | None = None


def sync_pending(
    settings: Settings,
    ledger: Ledger,
    client: OpenWebUISync | None,
    force: bool = False,
    dry_run: bool = False,
) -> list[SyncOutcome]:
    """Push every ledger note whose hash differs from the last synced hash."""
    outcomes: list[SyncOutcome] = []
    for row in ledger.all_videos():
        if not row.note_file or not row.note_sha256:
            continue
        path = settings.notes_dir / row.note_file
        if not path.exists():
            # A PDF-only video had its note removed on purpose: nothing to upload.
            pdf_only = (settings.notes_dir / f"{row.slug}.pdf").exists()
            outcomes.append(SyncOutcome(row.rel_path, "unchanged" if pdf_only else "missing"))
            continue
        unchanged = row.owui_note_sha256 == row.note_sha256
        if dry_run:
            outcomes.append(
                SyncOutcome(row.rel_path, "unchanged" if unchanged and not force else "would-sync")
            )
            continue
        if client is None:
            raise SyncError("no Open WebUI client is configured")
        try:
            result = client.sync(path, row.owui_file_id, row.owui_note_sha256, force=force)
        except SyncError as exc:
            ledger.set_error(row.id, f"SyncError: {exc}")
            outcomes.append(SyncOutcome(row.rel_path, "failed", str(exc)))
            continue
        ledger.set_owui(row.id, result.file_id, result.note_sha256)
        ledger.mark_stage(row.id, "owui_sync", {"action": result.action})
        outcomes.append(SyncOutcome(row.rel_path, result.action))
    return outcomes
