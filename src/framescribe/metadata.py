"""Portable extraction metadata: ``<notes_dir>/assets/<slug>/metadata.json``.

The file holds everything the summarizer needs (transcript segments plus every kept keyframe
with its OCR text, caption and aligned transcript segment), so a note can be re-summarized,
for example with a different model, without ffmpeg, Whisper, OCR or the original video.
Every path inside is relative, so the ``assets/<slug>/`` folder can be copied to another
machine together with its PNGs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from framescribe.errors import MetadataError
from framescribe.models import Frame, FrameContext, Segment
from framescribe.util import atomic_write_text

SCHEMA_VERSION = 1
METADATA_NAME = "metadata.json"
ASSETS_DIR = "assets"
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def is_valid_slug(value: str) -> bool:
    return bool(_SLUG.match(value))


def metadata_path(notes_dir: Path, slug: str) -> Path:
    return notes_dir / ASSETS_DIR / slug / METADATA_NAME


@dataclass
class VideoMetadata:
    source: str  # the video's path relative to the scanned root, never absolute
    slug: str
    title: str
    duration_s: float | None
    transcript_model: str
    extracted_at: str  # ISO 8601 UTC
    segments: list[Segment] = field(default_factory=list)
    contexts: list[FrameContext] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "slug": self.slug,
            "title": self.title,
            "duration_s": self.duration_s,
            "transcript_model": self.transcript_model,
            "extracted_at": self.extracted_at,
            "segments": [seg.to_dict() for seg in self.segments],
            "frames": [_frame_to_dict(c, self.segments) for c in self.contexts],
        }


def _frame_to_dict(ctx: FrameContext, segments: list[Segment]) -> dict[str, Any]:
    index = ctx.segment_index
    aligned = segments[index].text if index is not None and 0 <= index < len(segments) else ""
    return {
        "index": ctx.frame.index,
        "timestamp_s": ctx.frame.timestamp,
        "path": ctx.frame.path,
        "ocr_text": ctx.ocr_text,
        "vlm_caption": ctx.caption,
        "segment_index": index,
        "aligned_text": aligned,  # informational copy; segment_index is authoritative
    }


def save_metadata(path: Path, metadata: VideoMetadata) -> None:
    """Validate, then write atomically (temp file in the same directory, then ``os.replace``)."""
    _validate_paths(metadata.source, [c.frame.path for c in metadata.contexts], metadata.slug)
    text = json.dumps(metadata.to_dict(), indent=2, ensure_ascii=False)
    atomic_write_text(path, text + "\n")


def load_metadata(path: Path) -> VideoMetadata:
    """Read and validate a metadata file. Raises ``MetadataError`` with a specific reason."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise MetadataError(f"metadata file not found: {path}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise MetadataError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise MetadataError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return parse_metadata(raw)
    except MetadataError as exc:
        raise MetadataError(f"{path}: {exc}") from exc


def parse_metadata(raw: object) -> VideoMetadata:
    if not isinstance(raw, dict):
        raise MetadataError("top level must be a JSON object")
    version = raw.get("schema_version")
    if version is None:
        raise MetadataError("missing schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise MetadataError(f"schema_version must be an integer, got {version!r}")
    if version != SCHEMA_VERSION:
        raise MetadataError(
            f"unsupported schema_version {version} (this version reads {SCHEMA_VERSION})"
        )
    source = _text(raw, "source")
    slug = _text(raw, "slug")
    duration = raw.get("duration_s")
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, int | float)
    ):
        raise MetadataError("duration_s must be a number or null")
    segments = [_segment(d, i) for i, d in enumerate(_items(raw, "segments"))]
    contexts = [_context(d, i, len(segments)) for i, d in enumerate(_items(raw, "frames"))]
    _validate_paths(source, [c.frame.path for c in contexts], slug)
    return VideoMetadata(
        source=source,
        slug=slug,
        title=_text(raw, "title"),
        duration_s=None if duration is None else float(duration),
        transcript_model=_text(raw, "transcript_model"),
        extracted_at=_text(raw, "extracted_at"),
        segments=segments,
        contexts=contexts,
    )


def _text(data: dict[str, Any], key: str, where: str = "") -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise MetadataError(f"{where + ': ' if where else ''}{key} is missing or not a string")
    return value


def _number(data: dict[str, Any], key: str, where: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise MetadataError(f"{where}: {key} is missing or not a number")
    return float(value)


def _items(raw: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise MetadataError(f"{key} is missing or not a list")
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            raise MetadataError(f"{key}[{i}] is not an object")
    return value


def _segment(data: dict[str, Any], i: int) -> Segment:
    where = f"segments[{i}]"
    return Segment(
        _number(data, "start", where), _number(data, "end", where), _text(data, "text", where)
    )


def _context(data: dict[str, Any], i: int, segment_count: int) -> FrameContext:
    where = f"frames[{i}]"
    index = data.get("index")
    if isinstance(index, bool) or not isinstance(index, int):
        raise MetadataError(f"{where}: index is missing or not an integer")
    seg = data.get("segment_index")
    if seg is not None and (isinstance(seg, bool) or not isinstance(seg, int)):
        raise MetadataError(f"{where}: segment_index must be an integer or null")
    if seg is not None and not 0 <= seg < segment_count:
        raise MetadataError(f"{where}: segment_index {seg} is outside the transcript")
    frame = Frame(index, _number(data, "timestamp_s", where), _text(data, "path", where))
    return FrameContext(
        frame, _text(data, "ocr_text", where), _text(data, "vlm_caption", where), seg
    )


def _is_portable(rel: str) -> bool:
    if not rel or rel.startswith(("~", "/", "\\")) or "\\" in rel:
        return False
    if PurePosixPath(rel).is_absolute() or PureWindowsPath(rel).drive:
        return False
    return ".." not in PurePosixPath(rel).parts


def _validate_paths(source: str, frame_paths: list[str], slug: str) -> None:
    """Reject anything that would tie the file to one machine or escape the notes folder."""
    if not is_valid_slug(slug):
        raise MetadataError(f"invalid slug {slug!r}")
    if not _is_portable(source):
        raise MetadataError(f"source must be a relative path, got {source!r}")
    prefix = f"{ASSETS_DIR}/{slug}/"
    for path in frame_paths:
        if not _is_portable(path) or not path.startswith(prefix):
            raise MetadataError(f"frame path must be relative and under {prefix}, got {path!r}")
