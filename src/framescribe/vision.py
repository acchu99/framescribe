"""Visual-context stage: OCR every keyframe, caption some with a VLM, align to the transcript."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from framescribe.align import align_contexts
from framescribe.config import OcrSettings, VlmSettings
from framescribe.models import Frame, FrameContext, Segment
from framescribe.ocr import OcrEngine
from framescribe.vlm import Captioner, should_caption


def analyze_frames(
    frames: Sequence[Frame],
    notes_dir: Path,
    segments: Sequence[Segment],
    ocr_settings: OcrSettings,
    vlm_settings: VlmSettings,
    ocr: OcrEngine | None,
    vlm: Captioner | None,
) -> list[FrameContext]:
    """Build FrameContexts. OCR runs when enabled; the VLM only when the mode asks for it.

    The VLM is unloaded afterwards (if configured) so a text model can take its place.
    """
    contexts: list[FrameContext] = []
    used_vlm = False
    for frame in frames:
        image = notes_dir / frame.path
        text = ocr.read(image).text.strip() if ocr is not None and ocr_settings.enabled else ""
        caption = ""
        if vlm is not None and should_caption(vlm_settings.mode, text, vlm_settings.auto_max_chars):
            caption = vlm.caption(image)
            used_vlm = True
        contexts.append(FrameContext(frame=frame, ocr_text=text, caption=caption))
    if vlm is not None and used_vlm and vlm_settings.unload_after:
        vlm.unload()
    align_contexts(contexts, segments)
    return contexts
