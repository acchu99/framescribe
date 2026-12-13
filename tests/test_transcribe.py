from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from framescribe.config import WhisperSettings
from framescribe.errors import MissingDependencyError
from framescribe.models import Segment
from framescribe.transcribe import FasterWhisperTranscriber, make_transcriber, parse_segments


@dataclass
class FakeSeg:
    start: float
    end: float
    text: str


def test_parse_segments_from_objects_and_dicts() -> None:
    raw = [FakeSeg(0.0, 2.5, " Hello there "), {"start": 2.5, "end": 4.0, "text": "world"}]
    assert parse_segments(raw) == [Segment(0.0, 2.5, "Hello there"), Segment(2.5, 4.0, "world")]


def test_parse_segments_drops_blank_sorts_and_clamps() -> None:
    raw = [FakeSeg(5.0, 6.0, "later"), FakeSeg(1.0, 0.5, "inverted"), FakeSeg(2.0, 3.0, "   ")]
    out = parse_segments(raw)
    assert [s.text for s in out] == ["inverted", "later"]
    assert out[0].end >= out[0].start


def test_segment_round_trips_through_json_dict() -> None:
    seg = Segment(1.25, 3.5, "text")
    assert Segment.from_dict(seg.to_dict()) == seg


def install_fake_whisper(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    calls: dict[str, object] = {}

    class WhisperModel:
        def __init__(self, name: str, **kwargs: object) -> None:
            calls["init"] = (name, kwargs)

        def transcribe(self, path: str, **kwargs: object):
            calls["transcribe"] = (path, kwargs)
            return iter([FakeSeg(0, 1, "one"), FakeSeg(1, 2, "two")]), object()

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return calls


def test_faster_whisper_adapter_passes_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_fake_whisper(monkeypatch)
    settings = WhisperSettings(
        model="base", device="cuda", compute_type="float16", cpu_threads=2, language="en"
    )
    out = FasterWhisperTranscriber(settings).transcribe(Path("a.wav"))
    assert [s.text for s in out] == ["one", "two"]
    name, kwargs = calls["init"]  # type: ignore[misc]
    assert name == "base"
    assert kwargs == {"device": "cuda", "compute_type": "float16", "cpu_threads": 2}
    path, tkwargs = calls["transcribe"]  # type: ignore[misc]
    assert path == "a.wav"
    assert tkwargs == {"beam_size": 5, "language": "en", "vad_filter": True}


def test_model_is_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_whisper(monkeypatch)
    t = make_transcriber(WhisperSettings())
    t.transcribe(Path("a.wav"))
    first = t._model  # type: ignore[attr-defined]
    t.transcribe(Path("b.wav"))
    assert t._model is first  # type: ignore[attr-defined]


def test_missing_dependency_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # forces ImportError
    with pytest.raises(MissingDependencyError, match=r"framescribe\[whisper\]"):
        FasterWhisperTranscriber(WhisperSettings()).transcribe(Path("a.wav"))
