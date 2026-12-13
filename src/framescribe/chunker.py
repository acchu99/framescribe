"""Cut the transcript into time- and token-bounded chunks with their visual context."""

from __future__ import annotations

import math
from collections.abc import Sequence

from framescribe.align import group_by_segment
from framescribe.config import ChunkingSettings
from framescribe.models import Chunk, FrameContext, Segment


def estimate_tokens(text: str, chars_per_token: float = 4.0) -> int:
    return math.ceil(len(text) / chars_per_token) if text else 0


def _visual_text(contexts: Sequence[FrameContext]) -> str:
    return "\n".join(part for c in contexts for part in (c.ocr_text, c.caption) if part)


def chunk_timeline(
    segments: Sequence[Segment],
    contexts: Sequence[FrameContext],
    settings: ChunkingSettings,
) -> list[Chunk]:
    """Greedy chunking at segment boundaries.

    A chunk closes before a segment that would push it past ``max_tokens`` or make it span
    more than ``max_minutes``. A single oversized segment still forms its own chunk. Frames
    travel with the segment they are aligned to (see ``align.align_contexts``).
    """
    by_segment = group_by_segment(contexts)
    max_seconds = settings.max_minutes * 60
    chunks: list[Chunk] = []
    current: Chunk | None = None
    used = 0
    for i, seg in enumerate(segments):
        frames = by_segment.get(i, [])
        cost = estimate_tokens(seg.text, settings.chars_per_token) + estimate_tokens(
            _visual_text(frames), settings.chars_per_token
        )
        if current is not None and (
            used + cost > settings.max_tokens or seg.end - current.start > max_seconds
        ):
            chunks.append(current)
            current, used = None, 0
        if current is None:
            current = Chunk(index=len(chunks), start=seg.start, end=seg.end)
        current.segments.append(seg)
        current.frames.extend(frames)
        current.end = max(current.end, seg.end)
        used += cost
    if current is not None:
        chunks.append(current)
    return chunks
