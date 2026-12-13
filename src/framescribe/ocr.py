"""On-screen text via OCR; rapidocr is imported lazily (``ocr`` extra)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from framescribe.config import OcrSettings
from framescribe.errors import import_optional


@dataclass(frozen=True)
class OcrResult:
    text: str
    confidence: float = 0.0


class OcrEngine(Protocol):
    def read(self, image_path: Path) -> OcrResult: ...


def result_from_rapidocr(raw: list[Any] | None, min_confidence: float) -> OcrResult:
    """Turn rapidocr output ``[[box, text, score], ...]`` into reading-order text.

    Boxes whose tops are within about half a line height share a line, ordered left to right.
    """
    items: list[tuple[float, float, float, str, float]] = []
    for entry in raw or []:
        box, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
        if not text or score < min_confidence:
            continue
        top = min(p[1] for p in box)
        bottom = max(p[1] for p in box)
        left = min(p[0] for p in box)
        items.append((top, bottom - top, left, text, score))
    if not items:
        return OcrResult("")
    items.sort(key=lambda i: (i[0], i[2]))
    lines: list[list[tuple[float, float, float, str, float]]] = []
    for item in items:
        if lines and abs(item[0] - lines[-1][0][0]) <= 0.5 * max(item[1], lines[-1][0][1], 1.0):
            lines[-1].append(item)
        else:
            lines.append([item])
    text = "\n".join(" ".join(i[3] for i in sorted(line, key=lambda i: i[2])) for line in lines)
    return OcrResult(text, sum(i[4] for i in items) / len(items))


class RapidOcrEngine:
    def __init__(self, settings: OcrSettings) -> None:
        self._settings = settings
        self._engine: Any = None

    def read(self, image_path: Path) -> OcrResult:
        if self._engine is None:
            module = import_optional("rapidocr_onnxruntime", "ocr")
            self._engine = module.RapidOCR()
        raw, _elapsed = self._engine(str(image_path))
        return result_from_rapidocr(raw, self._settings.min_confidence)


def make_ocr_engine(settings: OcrSettings) -> OcrEngine:
    return RapidOcrEngine(settings)
