from __future__ import annotations

from pathlib import Path

import pytest

from framescribe.ledger import CORE_STAGES, Ledger, compute_fingerprint


def make_video(root: Path, name: str = "a.mp4", payload: bytes = b"x" * 5000) -> Path:
    path = root / name
    path.write_bytes(payload)
    return path


def test_fingerprint_uses_relative_path_size_and_partial_hash(tmp_path: Path) -> None:
    video = make_video(tmp_path, "sub.mp4")
    (tmp_path / "d").mkdir()
    nested = make_video(tmp_path / "d", "n.mp4", b"y" * 100)
    fp = compute_fingerprint(video, tmp_path)
    assert (fp.rel_path, fp.size) == ("sub.mp4", 5000)
    assert compute_fingerprint(nested, tmp_path).rel_path == "d/n.mp4"
    assert len(fp.partial_sha256) == 64
    assert compute_fingerprint(video, tmp_path) == fp


def test_fingerprint_detects_tail_and_middle_changes_in_large_files(tmp_path: Path) -> None:
    size = 5 * (1 << 20)
    video = make_video(tmp_path, "big.mp4", b"\0" * size)
    base = compute_fingerprint(video, tmp_path).partial_sha256
    data = bytearray(video.read_bytes())
    data[-10] = 1
    video.write_bytes(bytes(data))
    assert compute_fingerprint(video, tmp_path).partial_sha256 != base
    data[-10] = 0
    data[size // 2] = 1
    video.write_bytes(bytes(data))
    assert compute_fingerprint(video, tmp_path).partial_sha256 != base


def test_register_new_changed_and_touched(tmp_path: Path) -> None:
    video = make_video(tmp_path)
    ledger = Ledger(":memory:")
    fp = compute_fingerprint(video, tmp_path)
    row, changed = ledger.register(tmp_path, fp, "a")
    assert changed and row.slug == "a" and row.stages == set()

    ledger.mark_stage(row.id, "audio", {"wav": "x"})
    ledger.set_owui(row.id, "file-1", "hash-1")
    same, changed = ledger.register(tmp_path, fp, "a")
    assert not changed and same.stages == {"audio"}

    touched = type(fp)(fp.rel_path, fp.size, fp.mtime_ns + 5, fp.partial_sha256)
    again, changed = ledger.register(tmp_path, touched, "a")
    assert not changed and again.mtime_ns == fp.mtime_ns + 5 and again.stages == {"audio"}

    edited = type(fp)(fp.rel_path, fp.size + 1, fp.mtime_ns, "different")
    row2, changed = ledger.register(tmp_path, edited, "a")
    assert changed and row2.stages == set()
    assert row2.owui_file_id == "file-1"  # kept so the old upload can be replaced


def test_stage_checkpoints_round_trip_and_clear() -> None:
    ledger = Ledger(":memory:")
    from framescribe.ledger import Fingerprint

    row, _ = ledger.register("/r", Fingerprint("a.mp4", 1, 1, "h"), "a")
    assert ledger.stage_data(row.id, "transcript") is None
    ledger.mark_stage(row.id, "transcript", {"segments": [1, 2]})
    ledger.mark_stage(row.id, "transcript", {"segments": [3]})  # upsert
    assert ledger.stage_data(row.id, "transcript") == {"segments": [3]}
    ledger.clear_stage(row.id, "transcript")
    assert ledger.get(row.id).stages == set()  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="unknown stage"):
        ledger.mark_stage(row.id, "bogus")


def test_completeness_and_reset() -> None:
    from framescribe.ledger import Fingerprint

    ledger = Ledger(":memory:")
    row, _ = ledger.register("/r", Fingerprint("a.mp4", 1, 1, "h"), "a")
    for stage in CORE_STAGES:
        ledger.mark_stage(row.id, stage)
    done = ledger.get(row.id)
    assert done is not None and done.is_complete() and not done.is_complete(with_sync=True)
    ledger.mark_stage(row.id, "owui_sync")
    assert ledger.get(row.id).is_complete(with_sync=True)  # type: ignore[union-attr]
    ledger.reset_stages(row.id)
    assert ledger.get(row.id).stages == set()  # type: ignore[union-attr]


def test_unique_slug_per_root() -> None:
    from framescribe.ledger import Fingerprint

    ledger = Ledger(":memory:")
    a, _ = ledger.register("/root-a", Fingerprint("lesson.mp4", 1, 1, "h"), "lesson")
    b, _ = ledger.register("/root-b", Fingerprint("lesson.mp4", 1, 1, "h"), "lesson")
    assert a.slug == "lesson" and b.slug != "lesson" and b.slug.startswith("lesson-")
    again, _ = ledger.register("/root-a", Fingerprint("lesson.mp4", 1, 1, "h"), "lesson")
    assert again.slug == "lesson"  # an existing video keeps its slug


def test_persists_on_disk_and_readonly_mode(tmp_path: Path) -> None:
    from framescribe.ledger import Fingerprint

    path = tmp_path / "deep" / "state" / "ledger.db"
    with Ledger(path) as ledger:
        row, _ = ledger.register("/r", Fingerprint("a.mp4", 1, 1, "h"), "a")
        ledger.mark_stage(row.id, "audio")
    with Ledger(path, readonly=True) as ro:
        assert [v.rel_path for v in ro.all_videos()] == ["a.mp4"]
        with pytest.raises(Exception, match="readonly"):
            ro.mark_stage(1, "frames")
    with Ledger(tmp_path / "missing.db", readonly=True) as empty:
        assert empty.all_videos() == []
    assert not (tmp_path / "missing.db").exists()
