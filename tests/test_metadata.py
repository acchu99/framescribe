from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from fakes import (
    SEGMENTS,
    FakeLlm,
    FakeTranscriber,
    FfmpegFake,
    make_backends,
    make_settings,
    make_source,
)
from framescribe.errors import MetadataError
from framescribe.ledger import Ledger
from framescribe.metadata import (
    SCHEMA_VERSION,
    VideoMetadata,
    load_metadata,
    metadata_path,
    parse_metadata,
    save_metadata,
)
from framescribe.models import Frame, FrameContext, Segment
from framescribe.pipeline import Pipeline


def sample(**overrides: Any) -> VideoMetadata:
    data: dict[str, Any] = {
        "source": "course/Lesson 01.mp4",
        "slug": "course-lesson-01",
        "title": "Lesson 01",
        "duration_s": 40.0,
        "transcript_model": "small",
        "extracted_at": "2026-01-02T03:04:05Z",
        "segments": [Segment(0, 8, "Welcome."), Segment(8, 20, "Install the tools.")],
        "contexts": [
            FrameContext(Frame(1, 0.0, "assets/course-lesson-01/frame_0001.png"), "ls -la", "", 0),
            FrameContext(
                Frame(2, 12.5, "assets/course-lesson-01/frame_0002.png"), "", "A diagram", 1
            ),
            FrameContext(Frame(3, 30.0, "assets/course-lesson-01/frame_0003.png")),
        ],
    }
    data.update(overrides)
    return VideoMetadata(**data)


def raw_of(meta: VideoMetadata) -> dict[str, Any]:
    return json.loads(json.dumps(meta.to_dict()))


# ---------------------------------------------------------------- schema and validation


def test_round_trip_is_lossless(tmp_path: Path) -> None:
    meta = sample()
    path = tmp_path / "metadata.json"
    save_metadata(path, meta)
    assert load_metadata(path) == meta


def test_file_layout_and_keys(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    save_metadata(path, sample())
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION == 1
    assert list(data) == [
        "schema_version",
        "source",
        "slug",
        "title",
        "duration_s",
        "transcript_model",
        "extracted_at",
        "segments",
        "frames",
    ]
    assert data["segments"][0] == {"start": 0.0, "end": 8.0, "text": "Welcome."}
    assert data["frames"][1] == {
        "index": 2,
        "timestamp_s": 12.5,
        "path": "assets/course-lesson-01/frame_0002.png",
        "ocr_text": "",
        "vlm_caption": "A diagram",
        "segment_index": 1,
        "aligned_text": "Install the tools.",
    }
    assert data["frames"][2]["segment_index"] is None and data["frames"][2]["aligned_text"] == ""
    assert path.read_text(encoding="utf-8").endswith("}\n")


def test_unknown_duration_and_no_frames_round_trip(tmp_path: Path) -> None:
    meta = sample(duration_s=None, contexts=[])
    path = tmp_path / "m.json"
    save_metadata(path, meta)
    assert load_metadata(path) == meta


def test_unsupported_missing_and_bad_versions_are_rejected() -> None:
    raw = raw_of(sample())
    raw["schema_version"] = 2
    with pytest.raises(MetadataError, match="unsupported schema_version 2"):
        parse_metadata(raw)
    del raw["schema_version"]
    with pytest.raises(MetadataError, match="missing schema_version"):
        parse_metadata(raw)
    for bad in ("1", 1.0, True):
        raw["schema_version"] = bad
        with pytest.raises(MetadataError, match="must be an integer"):
            parse_metadata(raw)


def test_load_reports_missing_unreadable_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="not found"):
        load_metadata(tmp_path / "absent.json")
    junk = tmp_path / "junk.json"
    junk.write_text("{not json", encoding="utf-8")
    with pytest.raises(MetadataError, match="not valid JSON"):
        load_metadata(junk)
    listing = tmp_path / "list.json"
    listing.write_text("[]", encoding="utf-8")
    with pytest.raises(MetadataError, match="JSON object"):
        load_metadata(listing)
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(MetadataError, match="cannot read"):
        load_metadata(binary)


def test_error_messages_name_the_file(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    raw = raw_of(sample())
    raw["schema_version"] = 7
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(MetadataError, match="metadata.json: unsupported schema_version 7"):
        load_metadata(path)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r.pop("slug"), "slug is missing"),
        (lambda r: r.update(title=3), "title is missing"),
        (lambda r: r.update(duration_s="long"), "duration_s"),
        (lambda r: r.update(segments={}), "segments is missing or not a list"),
        (lambda r: r.update(frames=[1]), r"frames\[0\] is not an object"),
        (lambda r: r["segments"][0].pop("end"), r"segments\[0\]: end"),
        (lambda r: r["segments"][0].update(text=None), r"segments\[0\]: text"),
        (lambda r: r["frames"][0].pop("timestamp_s"), r"frames\[0\]: timestamp_s"),
        (lambda r: r["frames"][0].update(vlm_caption=None), r"frames\[0\]: vlm_caption"),
        (lambda r: r["frames"][0].update(index="1"), r"frames\[0\]: index"),
        (lambda r: r["frames"][0].update(segment_index="0"), "segment_index must be"),
        (lambda r: r["frames"][0].update(segment_index=9), "outside the transcript"),
        (lambda r: r.update(slug="Not A Slug"), "invalid slug"),
    ],
)
def test_malformed_content_is_rejected(edit: Any, message: str) -> None:
    raw = raw_of(sample())
    edit(raw)
    with pytest.raises(MetadataError, match=message):
        parse_metadata(raw)


@pytest.mark.parametrize(
    "source",
    ["/home/someone/video.mp4", "~/video.mp4", "C:/videos/a.mp4", "..\\a.mp4", "../a.mp4", ""],
)
def test_non_portable_source_is_rejected(source: str, tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="source must be a relative path"):
        save_metadata(tmp_path / "m.json", sample(source=source))
    raw = raw_of(sample())
    raw["source"] = source
    with pytest.raises(MetadataError, match="source must be a relative path"):
        parse_metadata(raw)


@pytest.mark.parametrize(
    "path",
    [
        "/abs/assets/course-lesson-01/frame_0001.png",
        "assets/course-lesson-01/../../escape.png",
        "assets/other-slug/frame_0001.png",
        "frame_0001.png",
    ],
)
def test_non_portable_frame_paths_are_rejected(path: str, tmp_path: Path) -> None:
    bad = sample(contexts=[FrameContext(Frame(1, 0.0, path))])
    with pytest.raises(MetadataError, match="frame path must be relative"):
        save_metadata(tmp_path / "m.json", bad)
    assert not (tmp_path / "m.json").exists()


# ---------------------------------------------------------------- atomic writes


def test_save_writes_a_temp_file_next_to_the_target_then_replaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path]] = []
    real = os.replace

    def spy(src: Any, dst: Any) -> None:
        calls.append((Path(src), Path(dst)))
        assert Path(src).exists()
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    target = tmp_path / "assets" / "x" / "metadata.json"
    save_metadata(target, sample())
    [(src, dst)] = calls
    assert dst == target and src.parent == target.parent and src != target
    assert sorted(p.name for p in target.parent.iterdir()) == ["metadata.json"]


def test_failed_replace_keeps_the_previous_file_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metadata.json"
    save_metadata(path, sample(title="Old"))
    before = path.read_bytes()

    def boom(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        save_metadata(path, sample(title="New"))
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metadata.json"]


# ---------------------------------------------------------------- pipeline integration


def source_file(tmp_path: Path) -> Path:
    """The file make_source created; rerunning it keeps the same ledger root and rel_path."""
    return tmp_path / "source" / "course" / "Lesson 01.mp4"


def run_pipeline(tmp_path: Path, **opts: bool) -> tuple[Any, Any, Any]:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends(**opts)
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(source)
    return settings, backends, parts


def test_pipeline_writes_portable_metadata(tmp_path: Path) -> None:
    settings, _, _ = run_pipeline(tmp_path)
    path = metadata_path(settings.notes_dir, "lesson-01")
    meta = load_metadata(path)
    assert meta.source == "Lesson 01.mp4" and meta.slug == "lesson-01"
    assert meta.title == "Lesson 01" and meta.duration_s == 40.0
    assert meta.transcript_model == "small" and meta.extracted_at == "2026-01-02T03:04:05Z"
    assert meta.segments == SEGMENTS
    assert [c.frame.path for c in meta.contexts] == [
        f"assets/lesson-01/frame_{i:04d}.png" for i in range(1, 5)
    ]
    assert "def build()" in meta.contexts[0].ocr_text
    assert [c.segment_index for c in meta.contexts] == [0, 0, 1, 2]
    raw = path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw and str(Path.home()) not in raw
    for frame in json.loads(raw)["frames"]:
        assert not Path(frame["path"]).is_absolute()
        assert (settings.notes_dir / frame["path"]).exists()
    names = sorted(p.name for p in path.parent.iterdir())
    assert names == [f"frame_{i:04d}.png" for i in range(1, 5)] + ["metadata.json"]


def test_pipeline_writes_metadata_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path]] = []
    real = os.replace

    def spy(src: Any, dst: Any) -> None:
        calls.append((Path(src), Path(dst)))
        real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    run_pipeline(tmp_path)
    [(src, dst)] = [c for c in calls if c[1].name == "metadata.json"]
    assert src.parent == dst.parent and src.name != "metadata.json"


def test_metadata_is_written_before_the_notes_stage(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    llm: FakeLlm = parts["llm"]  # type: ignore[assignment]
    llm.fail_reduce = True
    with Ledger(settings.ledger_path) as ledger:
        [crashed] = Pipeline(settings, ledger, backends).process_path(source)
    assert crashed.status == "failed"
    assert not (settings.notes_dir / "lesson-01.md").exists()
    assert load_metadata(metadata_path(settings.notes_dir, "lesson-01")).segments == SEGMENTS


def test_missing_metadata_is_backfilled_when_notes_rerun(tmp_path: Path) -> None:
    settings, backends, parts = run_pipeline(tmp_path)
    path = metadata_path(settings.notes_dir, "lesson-01")
    path.unlink()  # a video checkpointed before metadata.json existed
    (settings.notes_dir / "lesson-01.md").unlink()
    runner: FfmpegFake = parts["runner"]  # type: ignore[assignment]
    transcriber: FakeTranscriber = parts["transcriber"]  # type: ignore[assignment]
    commands = len(runner.commands)
    with Ledger(settings.ledger_path) as ledger:
        [result] = Pipeline(settings, ledger, backends).process_path(source_file(tmp_path))
    assert result.ran == ["notes"] and result.cached[-1] == "vision"
    assert load_metadata(path).segments == SEGMENTS
    assert len(runner.commands) == commands and transcriber.calls == 1


def test_finished_video_gets_metadata_backfilled_from_the_ledger(tmp_path: Path) -> None:
    settings, backends, parts = run_pipeline(tmp_path)
    path = metadata_path(settings.notes_dir, "lesson-01")
    original = load_metadata(path)
    path.unlink()
    runner: FfmpegFake = parts["runner"]  # type: ignore[assignment]
    llm: FakeLlm = parts["llm"]  # type: ignore[assignment]
    commands = len(runner.commands)
    with Ledger(settings.ledger_path) as ledger:
        [result] = Pipeline(settings, ledger, backends).process_path(source_file(tmp_path))
    assert result.status == "skipped"
    assert load_metadata(path) == original
    assert len(runner.commands) == commands and llm.calls == 2


def test_existing_metadata_is_left_alone_when_only_notes_rerun(tmp_path: Path) -> None:
    settings, backends, _ = run_pipeline(tmp_path)
    path = metadata_path(settings.notes_dir, "lesson-01")
    before = path.stat().st_mtime_ns
    (settings.notes_dir / "lesson-01.md").unlink()
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(source_file(tmp_path))
    assert path.stat().st_mtime_ns == before


def test_force_rerun_rewrites_metadata(tmp_path: Path) -> None:
    settings, backends, _ = run_pipeline(tmp_path)
    path = metadata_path(settings.notes_dir, "lesson-01")
    path.write_text("stale", encoding="utf-8")
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(source_file(tmp_path), force=True)
    assert load_metadata(path).segments == SEGMENTS


def test_dry_run_writes_no_metadata(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    with Ledger(settings.ledger_path, readonly=True) as ledger:
        Pipeline(settings, ledger, None).process_path(source, dry_run=True)
    assert not settings.notes_dir.exists()
