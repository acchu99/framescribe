from __future__ import annotations

from framescribe.config import ChunkingSettings
from framescribe.models import Chunk, Frame, FrameContext, Segment
from framescribe.summarize import (
    build_chunk_prompt,
    parse_reduce,
    parse_section,
    summarize_video,
)


class ScriptedLlm:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0)


def make_chunk(index: int = 0) -> Chunk:
    return Chunk(
        index=index,
        start=0,
        end=70,
        segments=[Segment(0, 10, "Welcome."), Segment(65, 70, "Now the build step.")],
        frames=[
            FrameContext(Frame(1, 30, "a/1.png"), ocr_text="make all", caption=""),
            FrameContext(Frame(2, 50, "a/2.png"), ocr_text="", caption="A pipeline diagram"),
        ],
    )


def test_prompt_merges_transcript_and_visuals_in_time_order() -> None:
    prompt = build_chunk_prompt(make_chunk(), "Build Systems")
    lines = prompt.splitlines()
    assert lines[0] == "Video: Build Systems"
    assert lines[1] == "Section 1, 00:00-01:10"
    body = lines[3:]
    assert body == [
        "[00:00] Welcome.",
        "[00:30] ON-SCREEN TEXT: make all",
        "[00:50] DIAGRAM: A pipeline diagram",
        "[01:05] Now the build step.",
    ]


def test_parse_section_variants() -> None:
    assert parse_section("TITLE: Intro\n- a\n- b", "Fallback") == ("Intro", "- a\n- b")
    assert parse_section("**Title:** Bold one\n- a", "F") == ("Bold one", "- a")
    assert parse_section("- just bullets", "Section 2") == ("Section 2", "- just bullets")


def test_parse_reduce_variants() -> None:
    text = "SUMMARY:\nFirst para.\n\nSecond para.\nKEY TAKEAWAYS:\n- one\n* two\n3. three\n"
    summary, takeaways = parse_reduce(text, ["fb"])
    assert summary == "First para.\n\nSecond para."
    assert takeaways == ["one", "two", "three"]

    inline, _ = parse_reduce("Summary: Same line.\nKey Takeaways:\n- x", [])
    assert inline == "Same line."

    plain, fallback = parse_reduce("Just prose, no markers.", ["from titles"])
    assert plain == "Just prose, no markers." and fallback == ["from titles"]

    sentence, _ = parse_reduce("Summary of the talk is short.\nKEY TAKEAWAYS:\n- a", [])
    assert sentence == "Summary of the talk is short."  # no colon, so not a marker


def test_summarize_video_is_map_then_reduce() -> None:
    llm = ScriptedLlm(
        [
            "TITLE: Setup\n- install tools",
            "TITLE: Building\n- run make",
            "SUMMARY:\nA tour of building software.\nKEY TAKEAWAYS:\n- Install first\n- Then build",
        ]
    )
    chunks = [make_chunk(0), make_chunk(1)]
    chunks[1].start, chunks[1].end = 600, 700
    notes = summarize_video(llm, "Build Systems", chunks, ChunkingSettings())
    assert len(llm.calls) == 3  # one map call per chunk plus one reduce call
    assert [s.title for s in notes.sections] == ["Setup", "Building"]
    assert notes.sections[1].start == 600
    assert notes.summary == "A tour of building software."
    assert notes.takeaways == ["Install first", "Then build"]
    reduce_user = llm.calls[2][1]
    assert "[00:00] Setup" in reduce_user and "[10:00] Building" in reduce_user


def test_reduce_input_is_trimmed_to_the_token_budget() -> None:
    long_body = "- point\n" * 2000
    llm = ScriptedLlm([f"TITLE: A\n{long_body}", "SUMMARY:\ns\nKEY TAKEAWAYS:\n- t"])
    summarize_video(llm, "V", [make_chunk()], ChunkingSettings(max_tokens=200, chars_per_token=4))
    assert len(llm.calls[1][1]) < 1500


def test_no_chunks_makes_no_llm_calls() -> None:
    llm = ScriptedLlm([])
    notes = summarize_video(llm, "Silent", [], ChunkingSettings())
    assert llm.calls == [] and "No speech" in notes.summary and notes.sections == []
