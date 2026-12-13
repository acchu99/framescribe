"""Align visual context to transcript segments by timestamp."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence

from framescribe.models import FrameContext, Segment


def segment_index_at(segments: Sequence[Segment], timestamp: float) -> int | None:
    """Index of the segment a timestamp falls in.

    Inside ``[start, end)`` is a direct hit; in a gap the preceding segment owns the frame
    (the frame shows what was just being said); before the first segment it maps to 0.
    ``None`` only when there are no segments.
    """
    if not segments:
        return None
    starts = [s.start for s in segments]
    i = bisect_right(starts, timestamp) - 1
    return max(i, 0)


def align_contexts(contexts: Sequence[FrameContext], segments: Sequence[Segment]) -> None:
    """Set ``segment_index`` on every context (in place)."""
    for ctx in contexts:
        ctx.segment_index = segment_index_at(segments, ctx.frame.timestamp)


def group_by_segment(contexts: Sequence[FrameContext]) -> dict[int, list[FrameContext]]:
    grouped: dict[int, list[FrameContext]] = {}
    for ctx in contexts:
        if ctx.segment_index is not None:
            grouped.setdefault(ctx.segment_index, []).append(ctx)
    return grouped
