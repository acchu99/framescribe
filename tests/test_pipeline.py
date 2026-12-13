from __future__ import annotations

import os
from pathlib import Path

import pytest

from fakes import (
    FakeLlm,
    FakeSync,
    FakeTranscriber,
    FfmpegFake,
    make_backends,
    make_settings,
    make_source,
)
from framescribe.config import ConfigError
from framescribe.ledger import Ledger
from framescribe.pipeline import Pipeline, sync_pending


def snapshot(root: Path) -> dict[str, tuple[int, int, bytes]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_full_run_writes_note_frames_and_checkpoints(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, _ = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        [result] = Pipeline(settings, ledger, backends).process_path(source)
        assert result.status == "processed"
        assert result.ran == ["audio", "transcript", "frames", "vision", "notes"]
        row = ledger.lookup(source.parent, "Lesson 01.mp4")
        assert row is not None and row.is_complete()
        assert row.slug == "lesson-01" and row.note_file == "lesson-01.md"
    note = (settings.notes_dir / "lesson-01.md").read_text(encoding="utf-8")
    assert note.startswith("---\n")
    assert 'title: "Lesson 01"' in note
    assert 'source: "Lesson 01.mp4"' in note
    assert 'duration: "00:40"' in note
    assert "## Executive Summary" in note and "A short overview." in note
    assert "### [00:00] Part 1" in note and "## Key Takeaways" in note
    assert "![Frame at 00:00](./assets/lesson-01/frame_0001.png)" in note
    assert "def build():" in note  # OCR text became a code block
    assert (settings.notes_dir / "assets" / "lesson-01" / "frame_0004.png").exists()
    assert not (settings.work_dir / "lesson-01").exists()  # scratch space cleaned up


def test_second_run_skips_completed_videos(tmp_path: Path) -> None:
    make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(tmp_path / "source")
        runner: FfmpegFake = parts["runner"]  # type: ignore[assignment]
        before = len(runner.commands)
        [again] = pipe.process_path(tmp_path / "source")
    assert again.status == "skipped"
    assert len(runner.commands) == before  # no ffmpeg at all
    assert parts["transcriber"].calls == 1  # type: ignore[attr-defined]
    assert parts["llm"].calls == 2  # type: ignore[attr-defined]  # 1 map + 1 reduce, once


def test_crash_mid_run_resumes_without_retranscribing(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    llm: FakeLlm = parts["llm"]  # type: ignore[assignment]
    transcriber: FakeTranscriber = parts["transcriber"]  # type: ignore[assignment]
    runner: FfmpegFake = parts["runner"]  # type: ignore[assignment]
    llm.fail_reduce = True
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        [crashed] = pipe.process_path(source)
        assert crashed.status == "failed" and "simulated crash" in (crashed.error or "")
        row = ledger.lookup(source.parent, "Lesson 01.mp4")
        assert row is not None
        assert {"audio", "transcript", "frames", "vision"} <= row.stages
        assert "notes" not in row.stages and "simulated crash" in (row.last_error or "")
        assert not (settings.notes_dir / "lesson-01.md").exists()

        llm.fail_reduce = False
        [resumed] = pipe.process_path(source)
    assert resumed.status == "processed"
    assert resumed.ran == ["notes"]
    assert resumed.cached == ["audio", "transcript", "frames", "vision"]
    assert transcriber.calls == 1  # never transcribed twice
    assert (runner.audio, runner.scene) == (1, 1)  # nor re-extracted
    assert (settings.notes_dir / "lesson-01.md").exists()


def test_crash_during_transcription_keeps_audio_and_retries_only_transcription(
    tmp_path: Path,
) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()

    class Flaky(FakeTranscriber):
        def transcribe(self, audio_path: Path):  # type: ignore[no-untyped-def]
            if self.calls == 0:
                self.calls += 1
                raise MemoryError("out of memory")
            return super().transcribe(audio_path)

    flaky = Flaky()
    backends.transcriber = flaky
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        [first] = pipe.process_path(source)
        assert first.status == "failed"
        [second] = pipe.process_path(source)
    assert second.status == "processed"
    assert "audio" in second.cached and "transcript" in second.ran
    assert parts["runner"].audio == 1  # type: ignore[attr-defined]  # the WAV survived the crash


def test_force_redoes_everything(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(source)
        [forced] = pipe.process_path(source, force=True)
    assert forced.status == "processed" and "transcript" in forced.ran
    assert parts["transcriber"].calls == 2  # type: ignore[attr-defined]


def test_changed_source_is_reprocessed(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(source)
        source.write_bytes(b"a different recording" * 50)
        [result] = pipe.process_path(source)
    assert result.status == "processed"
    assert parts["transcriber"].calls == 2  # type: ignore[attr-defined]


def test_missing_note_is_regenerated_from_checkpoints(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(source)
        (settings.notes_dir / "lesson-01.md").unlink()
        [result] = pipe.process_path(source)
    assert result.status == "processed" and result.ran == ["notes"]
    assert parts["transcriber"].calls == 1  # type: ignore[attr-defined]


def test_source_folder_is_never_written(tmp_path: Path) -> None:
    make_source(tmp_path)
    make_source(tmp_path, "other.mkv")
    source_root = tmp_path / "source"
    before = snapshot(source_root)
    settings = make_settings(tmp_path)
    backends, parts = make_backends()
    parts["llm"].fail_reduce = True  # type: ignore[attr-defined]
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(source_root)  # includes failures
        parts["llm"].fail_reduce = False  # type: ignore[attr-defined]
        pipe.process_path(source_root)
        pipe.process_path(source_root, force=True)
        pipe.process_path(source_root, dry_run=True)
    assert snapshot(source_root) == before
    assert not (source_root / "notes").exists()


def test_notes_dir_inside_source_is_refused(tmp_path: Path) -> None:
    make_source(tmp_path)
    settings = make_settings(tmp_path, notes_dir=tmp_path / "source" / "notes")
    backends, _ = make_backends()
    with Ledger(settings.ledger_path) as ledger, pytest.raises(ConfigError, match="read-only"):
        Pipeline(settings, ledger, backends).process_path(tmp_path / "source")
    assert not (tmp_path / "source" / "notes").exists()


def test_dry_run_changes_nothing_and_reports_the_plan(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    with Ledger(settings.ledger_path, readonly=True) as ledger:
        [plan] = Pipeline(settings, ledger, None).process_path(source, dry_run=True)
    assert plan.status == "dry-run"
    assert plan.ran == ["audio", "transcript", "frames", "vision", "notes"] and plan.cached == []
    assert not settings.notes_dir.exists() and not settings.ledger_path.exists()
    assert not settings.work_dir.exists()

    backends, _ = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        pipe.process_path(source)
        [after] = pipe.process_path(source, dry_run=True)
        [forced] = pipe.process_path(source, dry_run=True, force=True)
    assert after.ran == [] and "notes" in after.cached
    assert forced.ran[0] == "audio"


@pytest.mark.parametrize(("mode", "expected"), [("off", 0), ("auto", 3), ("all", 4)])
def test_vlm_mode_reaches_the_pipeline(tmp_path: Path, mode: str, expected: int) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path, vlm={"mode": mode})
    backends, parts = make_backends(vlm=True)
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(source)
    assert len(parts["vlm"].captioned) == expected  # type: ignore[attr-defined]
    note = (settings.notes_dir / "lesson-01.md").read_text(encoding="utf-8")
    assert ("*Diagram description:*" in note) == (expected > 0)


def test_ocr_can_be_disabled(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path, ocr={"enabled": False})
    backends, parts = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(source)
    assert parts["ocr"].calls == 0  # type: ignore[attr-defined]


def test_sync_uploads_then_skips_then_replaces(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends(sync=True)
    sync: FakeSync = parts["sync"]  # type: ignore[assignment]
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        [first] = pipe.process_path(source, sync=True)
        assert first.sync_action == "uploaded" and "owui_sync" in first.ran
        row = ledger.lookup(source.parent, "Lesson 01.mp4")
        assert row is not None and row.owui_file_id == "file-1"
        assert row.owui_note_sha256 == row.note_sha256

        [second] = pipe.process_path(source, sync=True)
        assert second.status == "skipped" and len(sync.calls) == 1

        [forced] = pipe.process_path(source, sync=True, force=True)
        assert forced.sync_action == "replaced"
        assert sync.calls[-1][1] == "file-1"  # the previous id is handed over to be removed
        row = ledger.lookup(source.parent, "Lesson 01.mp4")
        assert row is not None and row.owui_file_id == "file-2"


def test_sync_is_off_unless_requested(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends(sync=True)
    with Ledger(settings.ledger_path) as ledger:
        [result] = Pipeline(settings, ledger, backends).process_path(source)
    assert result.sync_action is None and parts["sync"].calls == []  # type: ignore[attr-defined]


def test_sync_failure_marks_video_failed_but_keeps_the_note(tmp_path: Path) -> None:
    from framescribe.errors import SyncError

    source = make_source(tmp_path)
    settings = make_settings(tmp_path)
    backends, parts = make_backends(sync=True)

    def boom(*args: object, **kwargs: object) -> None:
        raise SyncError("upload failed with HTTP 500")

    parts["sync"].sync = boom  # type: ignore[attr-defined,method-assign]
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        [result] = pipe.process_path(source, sync=True)
        assert result.status == "failed" and "HTTP 500" in (result.error or "")
        assert (settings.notes_dir / "lesson-01.md").exists()
        parts["sync"].sync = FakeSync().sync  # type: ignore[attr-defined,method-assign]
        [retry] = pipe.process_path(source, sync=True)
    assert retry.status == "processed" and retry.ran == ["owui_sync"]


def test_sync_pending_pushes_only_changed_notes(tmp_path: Path) -> None:
    make_source(tmp_path)
    make_source(tmp_path, "b.mp4")
    settings = make_settings(tmp_path)
    backends, _ = make_backends()
    client = FakeSync()
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_path(tmp_path / "source")
        dry = sync_pending(settings, ledger, None, dry_run=True)
        assert [o.action for o in dry] == ["would-sync", "would-sync"]
        out = sync_pending(settings, ledger, client)
        assert [o.action for o in out] == ["uploaded", "uploaded"]
        again = sync_pending(settings, ledger, client)
        assert [o.action for o in again] == ["unchanged", "unchanged"]
        forced = sync_pending(settings, ledger, client, force=True)
        assert [o.action for o in forced] == ["replaced", "replaced"]


def test_nested_folders_get_distinct_slugs(tmp_path: Path) -> None:
    make_source(tmp_path, "week1/intro.mp4")
    make_source(tmp_path, "week2/intro.mp4")
    settings = make_settings(tmp_path)
    backends, _ = make_backends()
    with Ledger(settings.ledger_path) as ledger:
        results = Pipeline(settings, ledger, backends).process_path(tmp_path / "source")
    assert [r.note_file for r in results] == ["week1-intro.md", "week2-intro.md"]
    assert os.path.exists(settings.notes_dir / "week2-intro.md")
