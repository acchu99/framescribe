"""Map-reduce summarization: one section per chunk, then an overall summary and takeaways."""

from __future__ import annotations

import re
from collections.abc import Sequence

from framescribe.chunker import chunk_timeline
from framescribe.config import ChunkingSettings
from framescribe.errors import LlmError
from framescribe.llm import LlmClient
from framescribe.metadata import VideoMetadata
from framescribe.models import Chunk, NoteMeta, Notes, Section, format_timestamp
from framescribe.render import render_markdown

MAP_SYSTEM = (
    "You write concise study notes from one section of a video. Use only the transcript and "
    "on-screen context provided. Reply in exactly this format:\n"
    "TITLE: <a short descriptive title>\n"
    "<3-8 Markdown bullet points covering the key ideas, commands and terms>"
)
REDUCE_SYSTEM = (
    "You combine section notes from one video into a final summary. Reply in exactly this "
    "format:\n"
    "SUMMARY:\n<one or two short paragraphs>\n"
    "KEY TAKEAWAYS:\n<4-8 Markdown bullet points>"
)
_TITLE = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?title(?:\*\*)?\s*:\s*(.+?)\s*$", re.IGNORECASE)
_SUMMARY_HEADER = re.compile(r"^\s*(?:#+\s*)?\**summary\**\s*:?\s*\**\s*$", re.IGNORECASE)
_SUMMARY_INLINE = re.compile(r"^\s*\**summary\**\s*:\s*\**\s*(\S.*)$", re.IGNORECASE)
_TAKEAWAYS = re.compile(r"^\s*(?:#+\s*)?\**key takeaways\**\s*:?\s*\**\s*$", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*\S)\s*$")


def build_chunk_prompt(chunk: Chunk, video_title: str) -> str:
    """Transcript lines and visual context merged in time order, each with a ``[MM:SS]`` stamp."""
    events: list[tuple[float, int, str]] = []
    for seg in chunk.segments:
        events.append((seg.start, 0, f"[{format_timestamp(seg.start)}] {seg.text}"))
    for ctx in chunk.frames:
        stamp = format_timestamp(ctx.frame.timestamp)
        if ctx.ocr_text:
            events.append((ctx.frame.timestamp, 1, f"[{stamp}] ON-SCREEN TEXT: {ctx.ocr_text}"))
        if ctx.caption:
            events.append((ctx.frame.timestamp, 1, f"[{stamp}] DIAGRAM: {ctx.caption}"))
    body = "\n".join(text for _t, _o, text in sorted(events))
    span = f"{format_timestamp(chunk.start)}-{format_timestamp(chunk.end)}"
    return f"Video: {video_title}\nSection {chunk.index + 1}, {span}\n\n{body}"


def parse_section(text: str, fallback_title: str) -> tuple[str, str]:
    """Split a map reply into (title, body); tolerate a missing TITLE line."""
    lines = text.strip().splitlines()
    for i, line in enumerate(lines):
        match = _TITLE.match(line)
        if match:
            body = "\n".join(lines[:i] + lines[i + 1 :]).strip()
            return match.group(1).strip("*# "), body
    return fallback_title, "\n".join(lines).strip()


def parse_reduce(text: str, fallback_takeaways: Sequence[str]) -> tuple[str, list[str]]:
    """Split a reduce reply into (summary, takeaways); tolerate missing markers."""
    summary_lines: list[str] = []
    takeaways: list[str] = []
    in_takeaways = False
    for line in text.strip().splitlines():
        if _TAKEAWAYS.match(line):
            in_takeaways = True
        elif in_takeaways:
            bullet = _BULLET.match(line)
            if bullet:
                takeaways.append(bullet.group(1))
        elif not summary_lines and _SUMMARY_HEADER.match(line):
            continue
        elif not summary_lines and _SUMMARY_INLINE.match(line):
            summary_lines.append(_SUMMARY_INLINE.match(line).group(1))  # type: ignore[union-attr]
        else:
            summary_lines.append(line)
    return "\n".join(summary_lines).strip(), takeaways or list(fallback_takeaways)


def _fit_sections(sections: Sequence[Section], settings: ChunkingSettings) -> str:
    """Render section notes for the reduce step, trimming each to share the token budget."""
    budget_chars = int(settings.max_tokens * settings.chars_per_token)
    per_section = max(200, budget_chars // max(len(sections), 1))
    parts = []
    for s in sections:
        body = s.body if len(s.body) <= per_section else s.body[:per_section].rstrip() + " ..."
        parts.append(f"[{format_timestamp(s.start)}] {s.title}\n{body}")
    return "\n\n".join(parts)


_HINT = "raise llm.max_tokens or set ollama.think = false"


def summarize_video(
    client: LlmClient,
    video_title: str,
    chunks: Sequence[Chunk],
    settings: ChunkingSettings,
) -> Notes:
    """Summarize each chunk (map), then merge into one summary plus takeaways (reduce)."""
    sections: list[Section] = []
    for chunk in chunks:
        prompt = build_chunk_prompt(chunk, video_title)
        for _attempt in range(2):  # a reply that parses to no notes gets one retry
            title, body = parse_section(
                client.complete(MAP_SYSTEM, prompt), f"Section {chunk.index + 1}"
            )
            if body:
                break
        else:
            raise LlmError(f"section {chunk.index + 1} came back with no notes twice; {_HINT}")
        sections.append(Section(chunk.start, chunk.end, title, body))
    if not sections:
        return Notes(title=video_title, summary="No speech was detected in this video.")
    reduce_user = f"Video: {video_title}\n\n{_fit_sections(sections, settings)}"
    for _attempt in range(2):
        summary, takeaways = parse_reduce(
            client.complete(REDUCE_SYSTEM, reduce_user), [s.title for s in sections]
        )
        if summary:
            break
    else:
        raise LlmError(f"the Executive Summary came back empty twice; {_HINT}")
    return Notes(title=video_title, summary=summary, sections=sections, takeaways=takeaways)


def render_note(
    client: LlmClient,
    data: VideoMetadata,
    chunking: ChunkingSettings,
    min_block_chars: int,
    generated_at: str,
    summary_model: str,
) -> str:
    """Chunk, summarize and render one video's note from its extraction metadata."""
    chunks = chunk_timeline(data.segments, data.contexts, chunking)
    notes = summarize_video(client, data.title, chunks, chunking)
    notes.contexts = data.contexts
    meta = NoteMeta(
        source=data.source,
        slug=data.slug,
        duration_s=data.duration_s,
        generated_at=generated_at,
        transcript_model=data.transcript_model,
        summary_model=summary_model,
        frame_count=len(data.contexts),
    )
    return render_markdown(notes, meta, min_block_chars)
