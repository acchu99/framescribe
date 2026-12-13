"""Speech-to-text behind a small protocol; faster-whisper is imported lazily."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from framescribe.config import WhisperSettings
from framescribe.errors import FramescribeError, import_optional
from framescribe.models import Segment


class Transcriber(Protocol):
    def transcribe(self, audio_path: Path) -> list[Segment]: ...


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def parse_segments(raw: Iterable[Any]) -> list[Segment]:
    """Normalize engine output (objects or dicts with start/end/text) into Segments.

    Blank segments are dropped, ``end`` is never before ``start``, order is by start time.
    """
    segments: list[Segment] = []
    for item in raw:
        text = str(_field(item, "text") or "").strip()
        if not text:
            continue
        start = float(_field(item, "start") or 0.0)
        end = float(_field(item, "end") or start)
        segments.append(Segment(start=max(0.0, start), end=max(end, start, 0.0), text=text))
    segments.sort(key=lambda s: (s.start, s.end))
    return segments


class FasterWhisperTranscriber:
    """CPU/int8 by default; device, compute type, threads and model are all settings."""

    def __init__(self, settings: WhisperSettings) -> None:
        self._settings = settings
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            module = import_optional("faster_whisper", "whisper")
            s = self._settings
            kwargs: dict[str, Any] = {
                "device": s.device,
                "compute_type": s.compute_type,
                "cpu_threads": s.cpu_threads,
            }
            if s.model_dir is not None:
                kwargs["download_root"] = str(s.model_dir)
            self._model = module.WhisperModel(s.model, **kwargs)
        return self._model

    def transcribe(self, audio_path: Path) -> list[Segment]:
        s = self._settings
        model = self._load()
        raw, _info = model.transcribe(
            str(audio_path), beam_size=s.beam_size, language=s.language, vad_filter=s.vad_filter
        )
        return parse_segments(raw)


def make_transcriber(settings: WhisperSettings) -> Transcriber:
    if settings.backend == "faster-whisper":
        return FasterWhisperTranscriber(settings)
    raise FramescribeError(f"unknown whisper backend: {settings.backend}")
