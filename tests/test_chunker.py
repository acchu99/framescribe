from __future__ import annotations

from framescribe.align import align_contexts
from framescribe.chunker import chunk_timeline, estimate_tokens
from framescribe.config import ChunkingSettings
from framescribe.models import Frame, FrameContext, Segment


def segs(n: int, length: float = 10.0, text: str = "word " * 8) -> list[Segment]:
    return [Segment(i * length, (i + 1) * length, text) for i in range(n)]


def test_estimate_tokens() -> None:
    assert estimate_tokens("", 4.0) == 0
    assert estimate_tokens("abcd", 4.0) == 1
    assert estimate_tokens("abcde", 4.0) == 2
    assert estimate_tokens("a" * 30, 3.0) == 10


def test_time_bound_splits_chunks() -> None:
    s = ChunkingSettings(max_minutes=1, max_tokens=100_000)
    chunks = chunk_timeline(segs(18), [], s)  # 180 seconds of speech
    assert len(chunks) == 3
    for c in chunks:
        assert c.end - c.start <= 60
    assert [c.index for c in chunks] == [0, 1, 2]
    assert sum(len(c.segments) for c in chunks) == 18


def test_token_bound_splits_chunks() -> None:
    # A 100-token budget: 400-char segments saturate it alone; 120-char ones fit three.
    s = ChunkingSettings(max_minutes=1000, max_tokens=100, chars_per_token=4.0)
    text = "x" * 400  # 100 tokens
    chunks = chunk_timeline(segs(5, text=text), [], s)
    assert len(chunks) == 5  # each segment alone saturates the budget

    small = "x" * 120  # 30 tokens -> 3 per 100-token chunk
    chunks = chunk_timeline(segs(7, text=small), [], s)
    assert [len(c.segments) for c in chunks] == [3, 3, 1]


def test_oversized_segment_still_forms_a_chunk() -> None:
    s = ChunkingSettings(max_tokens=100)
    giant = [Segment(0, 5, "y" * 4000)]
    chunks = chunk_timeline(giant, [], s)
    assert len(chunks) == 1 and chunks[0].segments == giant


def test_chunk_bounds_follow_segments() -> None:
    chunks = chunk_timeline(segs(3), [], ChunkingSettings())
    assert chunks[0].start == 0.0 and chunks[0].end == 30.0


def test_frames_travel_with_their_segment_and_count_toward_tokens() -> None:
    segments = segs(4, text="hello")
    frames = [
        FrameContext(Frame(1, 5.0, "a/1.png"), ocr_text="z" * 400),  # in segment 0
        FrameContext(Frame(2, 35.0, "a/2.png"), caption="diagram"),  # in segment 3
    ]
    align_contexts(frames, segments)
    s = ChunkingSettings(max_minutes=1000, max_tokens=150)
    chunks = chunk_timeline(segments, frames, s)
    # Segment 0 costs 2 + 100 tokens; segment 1 and 2 would overflow 150 only if added together
    assert [f.frame.index for c in chunks for f in c.frames] == [1, 2]
    assert chunks[0].frames[0].frame.index == 1
    assert chunks[-1].frames[-1].frame.index == 2


def test_empty_input() -> None:
    assert chunk_timeline([], [], ChunkingSettings()) == []
