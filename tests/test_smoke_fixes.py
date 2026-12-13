"""Smoke-test fixes: PyAV cap, Ollama ``think``, empty-reply guard, whiteboard frame capture."""

from __future__ import annotations

import json
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from framescribe.config import (
    ChunkingSettings,
    FramesSettings,
    LlmSettings,
    OllamaSettings,
    VlmSettings,
    load_settings,
)
from framescribe.errors import LlmError
from framescribe.frames import Candidate, KeyframeExtractor, select_keyframes
from framescribe.llm import AnthropicClient, OllamaClient, OpenAIClient
from framescribe.metadata import VideoMetadata
from framescribe.models import Chunk, Segment
from framescribe.summarize import render_note, summarize_video
from framescribe.vlm import OllamaVlm

ROOT = Path(__file__).resolve().parents[1]


def http_with(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- packaging -------------------------------------------------------------------------------


def test_pyav_is_capped_wherever_faster_whisper_is_installed() -> None:
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"][
        "optional-dependencies"
    ]
    for name in ("whisper", "all"):
        assert any(d.startswith("faster-whisper") for d in extras[name])
        assert "av>=11,<17" in extras[name], f"extra '{name}' must cap PyAV"


# --- Ollama think + token default ------------------------------------------------------------


def chat_bodies(ollama: OllamaSettings) -> list[dict]:
    bodies: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    OllamaClient(LlmSettings(), ollama, http_with(handler)).complete("s", "u")
    return bodies


def test_think_defaults_to_false_and_is_sent() -> None:
    assert OllamaSettings().think is False
    assert chat_bodies(OllamaSettings())[0]["think"] is False


def test_think_true_is_sent() -> None:
    assert chat_bodies(OllamaSettings(think=True))[0]["think"] is True


def test_think_none_omits_the_key() -> None:
    assert "think" not in chat_bodies(OllamaSettings(think=None))[0]


@pytest.mark.parametrize("word", ["default", "DEFAULT", " none "])
def test_think_default_string_means_none(word: str) -> None:
    assert OllamaSettings(think=word).think is None


def test_think_from_toml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text('[ollama]\nthink = "default"\n', encoding="utf-8")
    assert load_settings(cfg).ollama.think is None
    cfg.write_text("[ollama]\nthink = true\n", encoding="utf-8")
    assert load_settings(cfg).ollama.think is True
    monkeypatch.setenv("FRAMESCRIBE_OLLAMA_THINK", "default")
    assert load_settings(cfg).ollama.think is None


def test_think_rejects_garbage() -> None:
    with pytest.raises(ValidationError):
        OllamaSettings(think="maybe")


def vlm_body(ollama: OllamaSettings, tmp_path: Path) -> dict:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"response": "cap"})

    img = tmp_path / "f.png"
    img.write_bytes(b"png")
    OllamaVlm(VlmSettings(model="v"), ollama, http_with(handler)).caption(img)
    return seen[0]


def test_vision_client_follows_ollama_think(tmp_path: Path) -> None:
    assert vlm_body(OllamaSettings(), tmp_path)["think"] is False
    assert vlm_body(OllamaSettings(think=True), tmp_path)["think"] is True
    assert "think" not in vlm_body(OllamaSettings(think=None), tmp_path)


def test_default_max_tokens_is_2048() -> None:
    assert LlmSettings().max_tokens == 2048


# --- empty-reply guard in the clients --------------------------------------------------------


def scripted_http(contents: list[str], shape: str) -> tuple[list[int], httpx.Client]:
    calls: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        text = contents[min(len(calls), len(contents) - 1)]
        calls.append(1)
        if shape == "ollama":
            return httpx.Response(200, json={"message": {"content": text}})
        if shape == "openai":
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
        return httpx.Response(200, json={"content": [{"type": "text", "text": text}]})

    return calls, http_with(handler)


def make_client(shape: str, http: httpx.Client):
    llm = LlmSettings(model="m", api_key=SecretStr("k"))
    if shape == "ollama":
        return OllamaClient(llm, OllamaSettings(), http)
    if shape == "openai":
        return OpenAIClient(llm, http)
    return AnthropicClient(llm, http)


SHAPES = ["ollama", "openai", "anthropic"]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("empty", ["", "  \n\t "])
def test_empty_or_whitespace_reply_retries_once_then_succeeds(shape: str, empty: str) -> None:
    calls, http = scripted_http([empty, " fine "], shape)
    assert make_client(shape, http).complete("s", "u") == "fine"
    assert len(calls) == 2


@pytest.mark.parametrize("shape", SHAPES)
def test_empty_twice_raises_with_actionable_message(shape: str) -> None:
    calls, http = scripted_http(["", "   "], shape)
    with pytest.raises(LlmError, match="empty reply twice.*llm.max_tokens"):
        make_client(shape, http).complete("s", "u")
    assert len(calls) == 2


def test_ollama_empty_message_suggests_think_false() -> None:
    _calls, http = scripted_http([""], "ollama")
    with pytest.raises(LlmError, match="ollama.think"):
        make_client("ollama", http).complete("s", "u")


def test_http_errors_are_not_retried() -> None:
    calls: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(500, text="boom")

    with pytest.raises(LlmError):
        OllamaClient(LlmSettings(), OllamaSettings(), http_with(handler)).complete("s", "u")
    assert len(calls) == 1


# --- empty-reply guard in the summarizer -----------------------------------------------------


class ScriptedLlm:
    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return self.replies.pop(0)


def chunk() -> Chunk:
    return Chunk(index=0, start=0, end=70, segments=[Segment(0, 10, "Hi.")], frames=[])


GOOD_REDUCE = "SUMMARY:\nGood.\nKEY TAKEAWAYS:\n- t"


def test_section_that_parses_empty_is_retried_once() -> None:
    llm = ScriptedLlm(["TITLE: Setup", "TITLE: Setup\n- install", GOOD_REDUCE])
    notes = summarize_video(llm, "V", [chunk()], ChunkingSettings())
    assert [s.body for s in notes.sections] == ["- install"]
    assert llm.calls == 3


def test_section_empty_twice_raises() -> None:
    llm = ScriptedLlm(["TITLE: A", "   "])
    with pytest.raises(LlmError, match="section 1.*twice"):
        summarize_video(llm, "V", [chunk()], ChunkingSettings())
    assert llm.calls == 2


def test_executive_summary_that_parses_empty_is_retried_once() -> None:
    llm = ScriptedLlm(["TITLE: A\n- x", "SUMMARY:\nKEY TAKEAWAYS:\n- t", GOOD_REDUCE])
    notes = summarize_video(llm, "V", [chunk()], ChunkingSettings())
    assert notes.summary == "Good."
    assert llm.calls == 3


@pytest.mark.parametrize("bad", ["", "  \n ", "SUMMARY:\n", "KEY TAKEAWAYS:\n- t"])
def test_executive_summary_empty_twice_raises(bad: str) -> None:
    llm = ScriptedLlm(["TITLE: A\n- x", bad, bad])
    with pytest.raises(LlmError, match="Executive Summary.*twice"):
        summarize_video(llm, "V", [chunk()], ChunkingSettings())
    assert llm.calls == 3


def test_failed_render_returns_nothing_to_write() -> None:
    data = VideoMetadata(
        source="v.mp4",
        slug="v",
        title="V",
        duration_s=70.0,
        transcript_model="m",
        extracted_at="2025-01-01T00:00:00Z",
        segments=[Segment(0, 10, "Hi.")],
    )
    # render_note raises before pipeline/resummarize reach atomic_write_text, so an existing
    # note is never replaced by a blank or partial one.
    with pytest.raises(LlmError):
        render_note(ScriptedLlm(["TITLE: A\n- x", "", ""]), data, ChunkingSettings(), 40, "t", "m")


# --- frame capture ---------------------------------------------------------------------------


def test_frame_defaults() -> None:
    s = FramesSettings()
    assert s.scene_threshold == 0.05
    assert s.fallback_interval_s == 60.0


def test_fallback_interval_validation() -> None:
    assert FramesSettings(fallback_interval_s=0).fallback_interval_s == 0
    with pytest.raises(ValidationError):
        FramesSettings(fallback_interval_s=-1)


SHOWINFO = "".join(
    f"[Parsed_showinfo_1 @ 0x1] n: {i} pts: {i} pts_time:{t} pos: 1\n"
    for i, t in enumerate([0, 60, 120, 180])
)


def runner_for(calls: list[list[str]]):
    def run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        out = Path(cmd[-1]).parent
        for i in range(1, 5):
            (out / f"raw_{i:05d}.png").write_bytes(f"img{i}".encode())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=SHOWINFO)

    return run


def extract(tmp_path: Path, settings: FramesSettings, hasher) -> tuple[list, list[list[str]]]:
    calls: list[list[str]] = []
    ext = KeyframeExtractor("ffmpeg", settings, runner=runner_for(calls), hasher=hasher)
    frames = ext.extract(Path("v.mp4"), tmp_path / "a", tmp_path / "w", "assets/v")
    return frames, calls


def test_extractor_passes_fallback_to_ffmpeg(tmp_path: Path) -> None:
    on = extract(tmp_path / "on", FramesSettings(), lambda p, s: hash(p.name))[1][0]
    off = extract(tmp_path / "off", FramesSettings(fallback_interval_s=0), lambda p, s: 1)[1][0]
    assert "+gte(t-prev_selected_t,60)" in on[on.index("-vf") + 1]
    assert on[on.index("-vf") + 1].count("gte(t-prev_selected_t") == 2
    assert off[off.index("-vf") + 1].count("gte(t-prev_selected_t") == 1


def test_fallback_frames_are_kept_in_timestamp_order(tmp_path: Path) -> None:
    frames, _ = extract(tmp_path, FramesSettings(dedup_hamming=0), lambda p, s: ord(p.stem[-1]))
    assert [f.timestamp for f in frames] == [0.0, 60.0, 120.0, 180.0]


def test_dedup_still_drops_identical_fallback_frames(tmp_path: Path) -> None:
    # a static whiteboard: every periodic frame hashes alike, so only the first survives
    frames, _ = extract(tmp_path, FramesSettings(dedup_hamming=2), lambda p, s: 0b1010)
    assert [f.timestamp for f in frames] == [0.0]


def test_max_frames_caps_fallback_frames_evenly(tmp_path: Path) -> None:
    s = FramesSettings(max_frames=2, dedup_hamming=0)
    frames, _ = extract(tmp_path, s, lambda p, s: ord(p.stem[-1]))
    assert [f.timestamp for f in frames] == [0.0, 180.0]


def test_min_interval_still_applies_to_fallback_frames() -> None:
    cands = [Candidate(t, Path(f"{t}.png")) for t in (0.0, 3.0, 63.0)]
    assert [c.timestamp for c in select_keyframes(cands, 5.0)] == [0.0, 63.0]
