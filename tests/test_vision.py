from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import httpx
import pytest

from framescribe.align import align_contexts, group_by_segment, segment_index_at
from framescribe.config import OcrSettings, OllamaSettings, VlmSettings
from framescribe.errors import ExtractionError, MissingDependencyError
from framescribe.models import Frame, FrameContext, Segment
from framescribe.ocr import OcrResult, RapidOcrEngine, result_from_rapidocr
from framescribe.vision import analyze_frames
from framescribe.vlm import OllamaVlm, should_caption

SEGMENTS = [Segment(0, 10, "intro"), Segment(10, 20, "setup"), Segment(30, 40, "after a gap")]


# ----------------------------------------------------------------------------- alignment


@pytest.mark.parametrize(
    ("t", "expected"),
    [(0.0, 0), (9.99, 0), (10.0, 1), (25.0, 1), (30.0, 2), (999.0, 2)],
)
def test_segment_index_at(t: float, expected: int) -> None:
    assert segment_index_at(SEGMENTS, t) == expected


def test_segment_index_before_first_and_empty() -> None:
    assert segment_index_at([Segment(5, 6, "x")], 1.0) == 0
    assert segment_index_at([], 3.0) is None


def test_align_and_group() -> None:
    ctxs = [FrameContext(Frame(i, t, f"a/{i}.png")) for i, t in enumerate([1, 12, 14, 35])]
    align_contexts(ctxs, SEGMENTS)
    assert [c.segment_index for c in ctxs] == [0, 1, 1, 2]
    grouped = group_by_segment(ctxs)
    assert sorted(grouped) == [0, 1, 2] and len(grouped[1]) == 2


# ----------------------------------------------------------------------------- OCR


def box(x: float, y: float, w: float = 50, h: float = 10) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_ocr_reading_order_and_line_grouping() -> None:
    raw = [
        [box(120, 41), "world", 0.9],  # same line as "hello", slightly lower
        [box(10, 40), "hello", 0.95],
        [box(10, 80), "second line", 0.8],
        [box(10, 5), "TITLE", 0.99],
    ]
    out = result_from_rapidocr(raw, min_confidence=0.5)
    assert out.text == "TITLE\nhello world\nsecond line"
    assert 0.85 < out.confidence < 0.95


def test_ocr_filters_low_confidence_and_handles_none() -> None:
    raw = [[box(0, 0), "noise", 0.2], [box(0, 20), "  ", 0.99], [box(0, 40), "keep", 0.7]]
    assert result_from_rapidocr(raw, 0.5).text == "keep"
    assert result_from_rapidocr(None, 0.5) == OcrResult("")


def test_rapidocr_adapter_is_lazy_and_reports_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = RapidOcrEngine(OcrSettings())  # constructing must not import anything
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    with pytest.raises(MissingDependencyError, match=r"framescribe\[ocr\]"):
        engine.read(Path("x.png"))

    class RapidOCR:
        def __call__(self, path: str):
            return [[box(0, 0), f"read {path}", 0.9]], 0.1

    module = types.ModuleType("rapidocr_onnxruntime")
    module.RapidOCR = RapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", module)
    assert engine.read(Path("x.png")).text == "read x.png"


# ----------------------------------------------------------------------------- VLM modes


@pytest.mark.parametrize(
    ("mode", "text", "expected"),
    [
        ("off", "", False),
        ("off", "lots of slide text " * 5, False),
        ("all", "lots of slide text " * 5, True),
        ("all", "", True),
        ("auto", "", True),
        ("auto", "short", True),
        ("auto", "x" * 40, False),  # at the threshold: enough text, leave it to OCR
        ("auto", "x" * 39, True),
        ("auto", "   \n  ", True),  # whitespace is not text
    ],
)
def test_should_caption(mode: str, text: str, expected: bool) -> None:
    assert should_caption(mode, text, auto_max_chars=40) is expected


def test_ollama_vlm_request_shape(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"response": "  A bar chart of sales.  ", "done": True})

    img = tmp_path / "f.png"
    img.write_bytes(b"\x89PNGdata")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    vlm = OllamaVlm(
        VlmSettings(model="vision-model", keep_alive="2m"),
        OllamaSettings(host="http://ollama.test:11434/"),
        client,
    )
    assert vlm.caption(img) == "A bar chart of sales."
    req = seen[0]
    assert str(req.url) == "http://ollama.test:11434/api/generate"
    body = json.loads(req.content)
    assert body["model"] == "vision-model"
    assert body["stream"] is False
    assert body["keep_alive"] == "2m"
    assert len(body["images"]) == 1 and body["prompt"]


def test_ollama_vlm_unload_and_errors(tmp_path: Path) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(500, text="boom") if len(seen) > 1 else httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    vlm = OllamaVlm(VlmSettings(model="m"), OllamaSettings(), client)
    vlm.unload()
    assert seen[0] == {"model": "m", "keep_alive": 0, "stream": False}
    img = tmp_path / "f.png"
    img.write_bytes(b"x")
    with pytest.raises(ExtractionError, match="VLM request failed"):
        vlm.caption(img)


# ----------------------------------------------------------------------------- vision stage


class FakeOcr:
    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.calls: list[str] = []

    def read(self, image_path: Path) -> OcrResult:
        self.calls.append(image_path.name)
        return OcrResult(self.texts[image_path.name])


class FakeVlm:
    def __init__(self) -> None:
        self.captioned: list[str] = []
        self.unloaded = 0

    def caption(self, image_path: Path) -> str:
        self.captioned.append(image_path.name)
        return f"caption of {image_path.name}"

    def unload(self) -> None:
        self.unloaded += 1


FRAMES = [
    Frame(1, 2.0, "assets/v/frame_0001.png"),  # slide with text
    Frame(2, 15.0, "assets/v/frame_0002.png"),  # diagram, no text
    Frame(3, 35.0, "assets/v/frame_0003.png"),  # code
]
TEXTS = {
    "frame_0001.png": "Agenda: intro to the build system and why it matters today",
    "frame_0002.png": "",
    "frame_0003.png": "def main():\n    run()\n" + "x" * 40,
}


def run_vision(mode: str, ocr_enabled: bool = True, unload_after: bool = True):
    vlm = FakeVlm()
    ocr = FakeOcr(TEXTS)
    ctxs = analyze_frames(
        FRAMES,
        Path("notes"),
        SEGMENTS,
        OcrSettings(enabled=ocr_enabled),
        VlmSettings(mode=mode, auto_max_chars=40, unload_after=unload_after),  # type: ignore[arg-type]
        ocr,
        vlm,
    )
    return ctxs, ocr, vlm


def test_vision_off_runs_ocr_only_and_aligns() -> None:
    ctxs, ocr, vlm = run_vision("off")
    assert vlm.captioned == [] and vlm.unloaded == 0
    assert len(ocr.calls) == 3
    assert [c.segment_index for c in ctxs] == [0, 1, 2]
    assert ctxs[0].ocr_text.startswith("Agenda")


def test_vision_auto_captions_only_low_text_frames_then_unloads() -> None:
    ctxs, _ocr, vlm = run_vision("auto")
    assert vlm.captioned == ["frame_0002.png"]
    assert ctxs[1].caption == "caption of frame_0002.png"
    assert ctxs[0].caption == "" and ctxs[2].caption == ""
    assert vlm.unloaded == 1


def test_vision_all_captions_everything() -> None:
    ctxs, _ocr, vlm = run_vision("all")
    assert len(vlm.captioned) == 3 and all(c.caption for c in ctxs)


def test_vision_without_ocr_auto_captions_every_frame() -> None:
    ctxs, ocr, vlm = run_vision("auto", ocr_enabled=False)
    assert ocr.calls == []
    assert len(vlm.captioned) == 3  # no OCR text, so every frame looks like a diagram
    assert all(c.ocr_text == "" for c in ctxs)


def test_vision_respects_unload_after_false() -> None:
    _ctxs, _ocr, vlm = run_vision("all", unload_after=False)
    assert vlm.unloaded == 0


def test_frame_context_round_trips() -> None:
    ctx = FrameContext(Frame(1, 2.5, "a/b.png"), "text", "cap", 3)
    assert FrameContext.from_dict(ctx.to_dict()) == ctx
