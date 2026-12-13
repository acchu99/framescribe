"""Optional vision-language captions through Ollama, plus the off/auto/all mode logic."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol

import httpx

from framescribe.config import OllamaSettings, VlmSettings
from framescribe.errors import ExtractionError


def should_caption(mode: str, ocr_text: str, auto_max_chars: int) -> bool:
    """``off`` never captions, ``all`` always does, ``auto`` captions frames with little text
    (diagrams, charts) and leaves text-heavy slides and code to OCR."""
    if mode == "all":
        return True
    if mode == "auto":
        return len(ocr_text.strip()) < auto_max_chars
    return False


class Captioner(Protocol):
    def caption(self, image_path: Path) -> str: ...

    def unload(self) -> None: ...


class OllamaVlm:
    def __init__(
        self,
        vlm: VlmSettings,
        ollama: OllamaSettings,
        client: httpx.Client | None = None,
    ) -> None:
        self._vlm = vlm
        self._think = ollama.think
        self._url = f"{ollama.host.rstrip('/')}/api/generate"
        self._client = client or httpx.Client(timeout=vlm.timeout_s)

    def _post(self, payload: dict[str, object]) -> dict[str, object]:
        try:
            response = self._client.post(self._url, json=payload)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ExtractionError(f"VLM request failed: {type(exc).__name__}: {exc}") from exc

    def caption(self, image_path: Path) -> str:
        image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload: dict[str, object] = {
            "model": self._vlm.model,
            "prompt": self._vlm.prompt,
            "images": [image],
            "stream": False,
            "keep_alive": self._vlm.keep_alive,
        }
        if self._think is not None:
            payload["think"] = self._think
        data = self._post(payload)
        return str(data.get("response", "")).strip()

    def unload(self) -> None:
        """Ask Ollama to free the model so a text model can load afterwards."""
        self._post({"model": self._vlm.model, "keep_alive": 0, "stream": False})
