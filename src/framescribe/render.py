"""Render Notes to Markdown: frontmatter, summary, timeline, takeaways, code and slide blocks."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from framescribe.models import FrameContext, NoteMeta, Notes, format_timestamp

_CODE_LINE = re.compile(
    r"[{}();=<>\[\]]|^(\t|\s{2,})\S|^\s*(def|class|import|from|function|const|let|var|return|"
    r"if|else|for|while|fn|func|public|private|\$|#include)\b"
)


def looks_like_code(text: str) -> bool:
    """Heuristic: at least two lines and at least 40% of them carry code-ish syntax."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    hits = sum(1 for ln in lines if _CODE_LINE.search(ln))
    return hits / len(lines) >= 0.4


def _fence(text: str) -> str:
    """Backtick fence longer than any backtick run inside the text."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _yaml(value: object) -> str:
    # JSON strings are valid YAML double-quoted scalars.
    return json.dumps(value, ensure_ascii=False)


def _frontmatter(notes: Notes, meta: NoteMeta) -> list[str]:
    lines = [
        "---",
        f"title: {_yaml(notes.title)}",
        f"source: {_yaml(meta.source)}",
        f"slug: {_yaml(meta.slug)}",
    ]
    if meta.duration_s is not None:
        lines.append(f"duration: {_yaml(format_timestamp(meta.duration_s))}")
    lines += [
        f"generated: {_yaml(meta.generated_at)}",
        f"transcript_model: {_yaml(meta.transcript_model)}",
        f"summary_model: {_yaml(meta.summary_model)}",
        f"frames: {meta.frame_count}",
        "tags: [framescribe, video-notes]",
        "---",
    ]
    return lines


def _visual_blocks(contexts: Sequence[FrameContext], min_chars: int) -> list[str]:
    out: list[str] = []
    for ctx in sorted(contexts, key=lambda c: c.frame.timestamp):
        text = ctx.ocr_text.strip()
        has_text = len(text) >= min_chars
        if not has_text and not ctx.caption:
            continue
        stamp = format_timestamp(ctx.frame.timestamp)
        kind = "Code" if has_text and looks_like_code(text) else "Slide" if has_text else "Diagram"
        out.append(f"### [{stamp}] {kind}")
        out.append("")
        out.append(f"![Frame at {stamp}](./{ctx.frame.path})")
        out.append("")
        if has_text:
            fence = _fence(text)
            out += [fence + ("text" if kind == "Slide" else ""), text, fence, ""]
        if ctx.caption:
            out += [f"*Diagram description:* {ctx.caption.strip()}", ""]
    return out


def render_markdown(notes: Notes, meta: NoteMeta, min_block_chars: int = 20) -> str:
    """Deterministic Markdown for one video. Image links are relative: ``./assets/<slug>/...``."""
    lines = _frontmatter(notes, meta)
    lines += ["", f"# {notes.title}", "", "## Executive Summary", "", notes.summary.strip(), ""]
    if notes.sections:
        lines += ["## Timeline", ""]
        for sec in notes.sections:
            lines += [f"### [{format_timestamp(sec.start)}] {sec.title}", "", sec.body.strip(), ""]
    if notes.takeaways:
        lines += ["## Key Takeaways", ""]
        lines += [f"- {t}" for t in notes.takeaways]
        lines.append("")
    blocks = _visual_blocks(notes.contexts, min_block_chars)
    if blocks:
        lines += ["## Extracted Code and Slides", "", *blocks]
    return "\n".join(lines).rstrip("\n") + "\n"
