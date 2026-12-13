"""Plain data types shared across stages. All are JSON-serializable for ledger checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def format_timestamp(seconds: float) -> str:
    """``MM:SS`` with minutes unbounded (75 minutes renders as ``75:00``)."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        return cls(float(data["start"]), float(data["end"]), str(data["text"]))


@dataclass(frozen=True)
class Frame:
    """A kept keyframe. ``path`` is relative to the notes directory (POSIX separators)."""

    index: int
    timestamp: float
    path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Frame:
        return cls(int(data["index"]), float(data["timestamp"]), str(data["path"]))


@dataclass
class FrameContext:
    """A keyframe with the text read from it and the transcript segment it belongs to."""

    frame: Frame
    ocr_text: str = ""
    caption: str = ""
    segment_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame.to_dict(),
            "ocr_text": self.ocr_text,
            "caption": self.caption,
            "segment_index": self.segment_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameContext:
        return cls(
            Frame.from_dict(data["frame"]),
            str(data.get("ocr_text", "")),
            str(data.get("caption", "")),
            data.get("segment_index"),
        )


@dataclass
class Chunk:
    """A time- and token-bounded slice of the transcript with its visual context."""

    index: int
    start: float
    end: float
    segments: list[Segment] = field(default_factory=list)
    frames: list[FrameContext] = field(default_factory=list)


@dataclass
class Section:
    """One summarized chunk of the video."""

    start: float
    end: float
    title: str
    body: str


@dataclass
class Notes:
    """Everything the renderer needs besides metadata."""

    title: str
    summary: str
    sections: list[Section] = field(default_factory=list)
    takeaways: list[str] = field(default_factory=list)
    contexts: list[FrameContext] = field(default_factory=list)


@dataclass(frozen=True)
class NoteMeta:
    source: str  # path relative to the scanned root, never absolute
    slug: str
    duration_s: float | None
    generated_at: str  # ISO 8601 UTC, injected so output is reproducible
    transcript_model: str
    summary_model: str
    frame_count: int
