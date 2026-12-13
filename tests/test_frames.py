from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from framescribe.config import FramesSettings
from framescribe.errors import ExtractionError
from framescribe.frames import (
    Candidate,
    KeyframeExtractor,
    cap_evenly,
    dedup,
    dhash_from_pixels,
    dhash_image,
    hamming,
    select_keyframes,
)


def test_dhash_from_pixels_bits() -> None:
    # 2 rows x (3 cols -> 2 comparisons): bit is 1 when left < right.
    assert dhash_from_pixels([[1, 2, 3], [3, 2, 1]]) == 0b1100
    assert dhash_from_pixels([[5, 5, 5], [9, 1, 0]]) == 0


def test_dhash_is_stable_under_brightness_shift() -> None:
    base = [[10, 20, 15, 40], [5, 5, 9, 1]]
    brighter = [[v + 30 for v in row] for row in base]
    assert dhash_from_pixels(base) == dhash_from_pixels(brighter)


def test_hamming_distance() -> None:
    assert hamming(0b1010, 0b1010) == 0
    assert hamming(0b1010, 0b0101) == 4
    assert hamming(0, (1 << 64) - 1) == 64


def cands(*pairs: tuple[float, int]) -> list[Candidate]:
    return [Candidate(t, Path(f"f{i}.png"), h) for i, (t, h) in enumerate(pairs)]


def test_select_keyframes_enforces_min_interval_and_order() -> None:
    items = cands((10.0, 0), (0.0, 0), (3.0, 0), (6.5, 0), (11.0, 0), (16.0, 0))
    kept = select_keyframes(items, min_interval_s=5.0)
    assert [c.timestamp for c in kept] == [0.0, 6.5, 16.0]  # 11.0 is only 4.5s after 6.5


def test_select_keyframes_zero_interval_keeps_all() -> None:
    items = cands((0.0, 0), (0.1, 0), (0.2, 0))
    assert len(select_keyframes(items, 0.0)) == 3


def test_dedup_drops_near_duplicates_within_threshold() -> None:
    h = 0b1111_0000_1111_0000
    items = cands(
        (0, h),
        (5, h ^ 0b11),  # 2 bits away: duplicate
        (10, h ^ 0b111111),  # 6 bits away vs kept frame at t=0: still duplicate at threshold 6
        (15, ~h & 0xFFFF),  # 16 bits away: new slide
        (20, ~h & 0xFFFF),  # identical to previous kept
    )
    kept = dedup(items, max_hamming=6)
    assert [c.timestamp for c in kept] == [0, 15]


def test_dedup_threshold_is_inclusive_and_zero_means_exact() -> None:
    items = cands((0, 0b0000), (5, 0b0011))
    assert len(dedup(items, 1)) == 2  # 2 bits away > 1
    assert len(dedup(items, 2)) == 1  # distance == threshold counts as duplicate
    assert len(dedup(cands((0, 7), (5, 7)), 0)) == 1


def test_dedup_compares_against_last_kept_not_first() -> None:
    # A slow drift: each step is small but the total exceeds the threshold.
    items = cands((0, 0b0000), (5, 0b0011), (10, 0b1111))
    assert [c.timestamp for c in dedup(items, 2)] == [0, 10]


def test_cap_evenly() -> None:
    seq = list(range(10))
    assert cap_evenly(seq, 20) == seq
    assert cap_evenly(seq, 1) == [0]
    out = cap_evenly(seq, 4)
    assert len(out) == 4 and out[0] == 0 and out[-1] == 9


def test_dhash_image_with_pillow(tmp_path: Path) -> None:
    pil = pytest.importorskip("PIL.Image")
    left_dark = pil.new("L", (32, 32), 0)
    for x in range(16, 32):
        for y in range(32):
            left_dark.putpixel((x, y), 255)
    a = tmp_path / "a.png"
    left_dark.save(a)
    same = tmp_path / "b.png"
    left_dark.save(same)
    inverted = tmp_path / "c.png"
    left_dark.transpose(pil.Transpose.FLIP_LEFT_RIGHT).save(inverted)
    assert dhash_image(a, 8) == dhash_image(same, 8)
    assert hamming(dhash_image(a, 8), dhash_image(inverted, 8)) > 0


SHOWINFO = (
    "[Parsed_showinfo_1 @ 0x1] n: 0 pts: 0 pts_time:0 pos: 1\n"
    "[Parsed_showinfo_1 @ 0x1] n: 1 pts: 1 pts_time:6.0 pos: 1\n"
    "[Parsed_showinfo_1 @ 0x1] n: 2 pts: 2 pts_time:12.0 pos: 1\n"
    "[Parsed_showinfo_1 @ 0x1] n: 3 pts: 3 pts_time:30.0 pos: 1\n"
)


def fake_runner(calls: list[Sequence[str]], files: int = 4):
    def run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        out_dir = Path(cmd[-1]).parent
        for i in range(1, files + 1):
            (out_dir / f"raw_{i:05d}.png").write_bytes(f"img{i}".encode())
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=SHOWINFO)

    return run


def test_extractor_selects_dedups_and_publishes(tmp_path: Path) -> None:
    calls: list[Sequence[str]] = []
    # raw_00001 and raw_00002 hash alike (duplicate slide); 3 and 4 are distinct.
    hashes = {"raw_00001.png": 0b0000, "raw_00002.png": 0b0001, "raw_00003.png": 0xFFFF}
    hashes["raw_00004.png"] = 0x0F0F

    ext = KeyframeExtractor(
        "ffmpeg",
        FramesSettings(min_interval_s=5, dedup_hamming=2),
        runner=fake_runner(calls),
        hasher=lambda p, size: hashes[p.name],
    )
    assets = tmp_path / "notes" / "assets" / "vid"
    frames = ext.extract(Path("vid.mp4"), assets, tmp_path / "work", "assets/vid")

    assert [(f.index, f.timestamp, f.path) for f in frames] == [
        (1, 0.0, "assets/vid/frame_0001.png"),
        (2, 12.0, "assets/vid/frame_0002.png"),
        (3, 30.0, "assets/vid/frame_0003.png"),
    ]
    assert (assets / "frame_0002.png").read_bytes() == b"img3"
    assert not (tmp_path / "work" / "frames_raw").exists()  # raw frames are cleaned up
    assert len(calls) == 1 and calls[0][0] == "ffmpeg"


def test_extractor_replaces_stale_frames(tmp_path: Path) -> None:
    assets = tmp_path / "assets" / "vid"
    assets.mkdir(parents=True)
    (assets / "frame_0099.png").write_bytes(b"stale")
    ext = KeyframeExtractor(
        "ffmpeg", FramesSettings(), runner=fake_runner([]), hasher=lambda p, s: hash(p.name)
    )
    ext.extract(Path("v.mp4"), assets, tmp_path / "work", "assets/vid")
    assert not (assets / "frame_0099.png").exists()


def test_extractor_applies_max_frames(tmp_path: Path) -> None:
    ext = KeyframeExtractor(
        "ffmpeg",
        FramesSettings(max_frames=2, dedup_hamming=0, min_interval_s=0),
        runner=fake_runner([]),
        hasher=lambda p, s: int(p.stem[-1]) << 8,
    )
    frames = ext.extract(Path("v.mp4"), tmp_path / "a", tmp_path / "w", "assets/v")
    assert len(frames) == 2
    assert [f.timestamp for f in frames] == [0.0, 30.0]


def test_extractor_errors_when_ffmpeg_yields_nothing(tmp_path: Path) -> None:
    ext = KeyframeExtractor("ffmpeg", FramesSettings(), runner=fake_runner([], files=0))
    with pytest.raises(ExtractionError, match="no keyframes"):
        ext.extract(Path("v.mp4"), tmp_path / "a", tmp_path / "w", "assets/v")
