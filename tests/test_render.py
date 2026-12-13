from __future__ import annotations

import os
from pathlib import Path

from framescribe.models import Frame, FrameContext, NoteMeta, Notes, Section
from framescribe.render import looks_like_code, render_markdown

GOLDEN = Path(__file__).parent / "golden" / "sample_note.md.golden"

META = NoteMeta(
    source="course/lesson-01.mp4",
    slug="course-lesson-01",
    duration_s=754.0,
    generated_at="2026-01-02T03:04:05Z",
    transcript_model="small",
    summary_model="local-model",
    frame_count=4,
)


def sample_notes() -> Notes:
    return Notes(
        title='Intro to "Build" Systems',
        summary="A short tour of how a build system turns sources into artifacts.",
        sections=[
            Section(
                0, 300, "Why build systems exist", "- Automates repeated steps\n- Tracks inputs"
            ),
            Section(300, 754, "Running the build", "- Run `make all`\n- Read the output"),
        ],
        takeaways=["Declare inputs and outputs", "Prefer incremental builds"],
        contexts=[
            FrameContext(
                Frame(1, 12.0, "assets/course-lesson-01/frame_0001.png"),
                ocr_text="Agenda\nWhy build systems\nMaking it incremental",
            ),
            FrameContext(
                Frame(2, 305.0, "assets/course-lesson-01/frame_0002.png"),
                ocr_text="all: main.o\n\tcc -o app main.o\nclean:\n\trm -f app *.o",
            ),
            FrameContext(
                Frame(3, 640.5, "assets/course-lesson-01/frame_0003.png"),
                ocr_text="",
                caption="Dependency graph from sources to the final binary.",
            ),
            FrameContext(Frame(4, 700.0, "assets/course-lesson-01/frame_0004.png"), "ok"),
        ],
    )


def test_golden_snapshot() -> None:
    rendered = render_markdown(sample_notes(), META)
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(rendered, encoding="utf-8")
    assert rendered == GOLDEN.read_text(encoding="utf-8")


def test_structure_and_relative_links() -> None:
    md = render_markdown(sample_notes(), META)
    assert md.startswith("---\n")
    order = [
        md.index("## Executive Summary"),
        md.index("## Timeline"),
        md.index("### [00:00] Why build systems exist"),
        md.index("### [05:00] Running the build"),
        md.index("## Key Takeaways"),
        md.index("## Extracted Code and Slides"),
    ]
    assert order == sorted(order)
    assert "![Frame at 00:12](./assets/course-lesson-01/frame_0001.png)" in md
    assert "](/" not in md and "](~" not in md  # links are never absolute
    assert "frame_0004" not in md  # too little text and no caption: not a block


def test_block_kinds() -> None:
    md = render_markdown(sample_notes(), META)
    assert "### [00:12] Slide" in md and "```text\nAgenda" in md
    assert "### [05:05] Code" in md and "```\nall: main.o" in md
    assert "### [10:40] Diagram" in md and "*Diagram description:* Dependency graph" in md


def test_frontmatter_is_valid_and_escaped() -> None:
    md = render_markdown(sample_notes(), META)
    front = md.split("---\n")[1]
    assert 'title: "Intro to \\"Build\\" Systems"' in front
    assert 'duration: "12:34"' in front
    assert "frames: 4" in front


def test_hour_long_timestamps_keep_counting_minutes() -> None:
    notes = Notes("T", "s", sections=[Section(4503, 4600, "Late", "- x")])
    md = render_markdown(notes, META)
    assert "### [75:03] Late" in md


def test_empty_sections_are_omitted() -> None:
    md = render_markdown(Notes("T", "Only a summary."), META)
    assert "## Timeline" not in md and "## Key Takeaways" not in md
    assert "## Extracted Code and Slides" not in md
    assert md.endswith("Only a summary.\n")


def test_code_containing_backticks_gets_a_longer_fence() -> None:
    ctx = FrameContext(Frame(1, 1, "assets/s/frame_0001.png"), "print(f(x))\nuse ``` here;\nend()")
    md = render_markdown(Notes("T", "s", contexts=[ctx]), META)
    assert "````\nprint(f(x))" in md


def test_looks_like_code() -> None:
    assert looks_like_code("def main():\n    run()\n    return 0")
    assert not looks_like_code("Agenda\nWhy builds matter\nQ and A")
    assert not looks_like_code("single line;")
