"""Keyframe selection and perceptual de-duplication.

ffmpeg picks scene-change candidates (plus periodic fallback frames in long static stretches,
for whiteboard and handwriting lectures); this module re-applies the minimum interval, drops
near-duplicate frames with a difference hash (dHash) and a Hamming threshold, and caps the
count. The hash itself is pure Python; Pillow is only needed to read pixels from an image.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from framescribe.config import FramesSettings
from framescribe.errors import ExtractionError, import_optional
from framescribe.ffmpeg import Runner, build_scene_cmd, parse_showinfo, run_command
from framescribe.models import Frame

T = TypeVar("T")
Hasher = Callable[[Path, int], int]


def dhash_from_pixels(rows: Sequence[Sequence[int]]) -> int:
    """dHash from grayscale rows of width ``size + 1``: a bit is 1 when a pixel is darker
    than its right neighbour. ``size`` rows give a ``size * size`` bit hash."""
    bits = 0
    for row in rows:
        for x in range(len(row) - 1):
            bits = (bits << 1) | (1 if row[x] < row[x + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def dhash_image(path: Path, hash_size: int = 8) -> int:
    """dHash of an image file (requires the ``vision`` extra for Pillow)."""
    image_mod = import_optional("PIL.Image", "vision")
    with image_mod.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), image_mod.Resampling.LANCZOS)
        pixels = list(gray.tobytes())
    width = hash_size + 1
    return dhash_from_pixels([pixels[r * width : (r + 1) * width] for r in range(hash_size)])


@dataclass(frozen=True)
class Candidate:
    timestamp: float
    path: Path
    hash: int = 0


def select_keyframes(candidates: Sequence[Candidate], min_interval_s: float) -> list[Candidate]:
    """Time-order candidates and drop any closer than ``min_interval_s`` to the last kept one."""
    kept: list[Candidate] = []
    for cand in sorted(candidates, key=lambda c: c.timestamp):
        if not kept or cand.timestamp - kept[-1].timestamp >= min_interval_s:
            kept.append(cand)
    return kept


def dedup(candidates: Sequence[Candidate], max_hamming: int) -> list[Candidate]:
    """Drop a frame whose hash is within ``max_hamming`` bits of the last kept frame."""
    kept: list[Candidate] = []
    for cand in candidates:
        if kept and hamming(cand.hash, kept[-1].hash) <= max_hamming:
            continue
        kept.append(cand)
    return kept


def cap_evenly(items: Sequence[T], max_items: int) -> list[T]:
    """At most ``max_items`` items, spread evenly across the sequence (first item kept).

    Even spacing over the whole timeline means truncation never discards one end of the video,
    such as the periodic fallback frames from a long static stretch near the end."""
    if len(items) <= max_items:
        return list(items)
    if max_items == 1:
        return [items[0]]
    step = (len(items) - 1) / (max_items - 1)
    return [items[round(i * step)] for i in range(max_items)]


class KeyframeExtractor:
    """Run the ffmpeg scene filter, then select, dedup, cap and publish keyframes."""

    def __init__(
        self,
        ffmpeg_bin: str,
        settings: FramesSettings,
        runner: Runner = run_command,
        hasher: Hasher = dhash_image,
    ) -> None:
        self._ffmpeg = ffmpeg_bin
        self._settings = settings
        self._runner = runner
        self._hasher = hasher

    def extract(
        self, video: Path, assets_dir: Path, work_dir: Path, rel_prefix: str
    ) -> list[Frame]:
        """Write kept frames to ``assets_dir`` as ``frame_XXXX.png``; ``rel_prefix`` is the
        notes-relative directory used in the returned Frame paths."""
        s = self._settings
        raw_dir = work_dir / "frames_raw"
        shutil.rmtree(raw_dir, ignore_errors=True)
        raw_dir.mkdir(parents=True)
        cmd = build_scene_cmd(
            self._ffmpeg,
            video,
            raw_dir / "raw_%05d.png",
            s.scene_threshold,
            s.min_interval_s,
            s.ffmpeg_threads,
            s.fallback_interval_s,
        )
        result = self._runner(cmd)
        times = parse_showinfo(result.stderr)
        files = sorted(raw_dir.glob("raw_*.png"))
        if not files:
            raise ExtractionError("ffmpeg produced no keyframes")
        pairs = list(zip(times, files, strict=False))
        if not pairs:
            raise ExtractionError("could not read keyframe timestamps from ffmpeg output")

        selected = select_keyframes([Candidate(t, f) for t, f in pairs], s.min_interval_s)
        hashed = [
            Candidate(c.timestamp, c.path, self._hasher(c.path, s.hash_size)) for c in selected
        ]
        kept = cap_evenly(dedup(hashed, s.dedup_hamming), s.max_frames)

        assets_dir.mkdir(parents=True, exist_ok=True)
        for stale in assets_dir.glob("frame_*.png"):
            stale.unlink()
        frames: list[Frame] = []
        for i, cand in enumerate(kept, start=1):
            name = f"frame_{i:04d}.png"
            shutil.copyfile(cand.path, assets_dir / name)
            frames.append(Frame(i, round(cand.timestamp, 3), f"{rel_prefix}/{name}"))
        shutil.rmtree(raw_dir, ignore_errors=True)
        return frames
