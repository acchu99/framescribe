from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fakes import FakeSync, make_backends, make_source
from framescribe import cli
from framescribe.config import Settings
from framescribe.pipeline import build_sync as real_build_sync

runner = CliRunner()


class Harness:
    """Config file plus fake backends wired into the CLI."""

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **backend_opts: bool
    ) -> None:
        self.tmp = tmp_path
        self.config = tmp_path / "config.toml"
        self.config.write_text(
            f'notes_dir = "{tmp_path / "notes"}"\n'
            f'ledger_path = "{tmp_path / "state" / "ledger.db"}"\n'
            f'work_dir = "{tmp_path / "state" / "work"}"\n'
            "output = { pdf = false }\n"
            "[watch]\nstable_seconds = 0\npoll_interval_s = 0.01\n",
            encoding="utf-8",
        )
        self.backends, self.parts = make_backends(**backend_opts)
        self.build_calls: list[tuple[Settings, bool]] = []
        monkeypatch.setattr(cli, "build_backends", self._build)
        self.sync_client = FakeSync()
        monkeypatch.setattr(cli, "build_sync", lambda settings: self.sync_client)

    def _build(self, settings: Settings, with_sync: bool = False):  # type: ignore[no-untyped-def]
        self.build_calls.append((settings, with_sync))
        return self.backends

    def run(self, *args: str):  # type: ignore[no-untyped-def]
        return runner.invoke(cli.app, [*args, "--config", str(self.config)])


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    return Harness(tmp_path, monkeypatch)


def test_process_file_then_skip(harness: Harness) -> None:
    source = make_source(harness.tmp)
    first = harness.run("process", str(source))
    assert first.exit_code == 0, first.output
    assert "[processed] Lesson 01.mp4 -> lesson-01.md" in first.output
    assert (harness.tmp / "notes" / "lesson-01.md").exists()

    second = harness.run("process", str(source))
    assert second.exit_code == 0
    assert "[skipped]   Lesson 01.mp4" in second.output
    assert harness.parts["transcriber"].calls == 1  # type: ignore[attr-defined]


def test_process_directory_with_several_videos(harness: Harness) -> None:
    make_source(harness.tmp, "a.mp4")
    make_source(harness.tmp, "week/b.mkv")
    make_source(harness.tmp, "readme.txt")
    result = harness.run("process", str(harness.tmp / "source"))
    assert result.exit_code == 0
    assert "2 video(s): 0 failed" in result.output
    assert (harness.tmp / "notes" / "a.md").exists() and (
        harness.tmp / "notes" / "week-b.md"
    ).exists()


def test_dry_run_writes_nothing(harness: Harness) -> None:
    source = make_source(harness.tmp)
    result = harness.run("process", str(source), "--dry-run")
    assert result.exit_code == 0
    assert (
        "[dry-run]   Lesson 01.mp4  would run: audio, transcript, frames, vision, notes"
        in result.output
    )
    assert not (harness.tmp / "notes").exists()
    assert not (harness.tmp / "state").exists()
    assert harness.build_calls == []  # dry-run never builds heavy backends


def test_force_reruns_all_stages(harness: Harness) -> None:
    source = make_source(harness.tmp)
    harness.run("process", str(source))
    result = harness.run("process", str(source), "--force")
    assert "[processed]" in result.output and "transcript" in result.output
    assert harness.parts["transcriber"].calls == 2  # type: ignore[attr-defined]


def test_vlm_mode_flag_overrides_config(harness: Harness) -> None:
    source = make_source(harness.tmp)
    result = harness.run("process", str(source), "--vlm-mode", "all")
    assert result.exit_code == 0
    assert harness.build_calls[0][0].vlm.mode == "all"
    bad = harness.run("process", str(source), "--vlm-mode", "sometimes")
    assert bad.exit_code == 2


def test_sync_flag_enables_sync_for_this_run(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.backends.sync = harness.sync_client  # type: ignore[assignment]
    source = make_source(harness.tmp)
    result = harness.run("process", str(source), "--sync")
    assert result.exit_code == 0 and "(sync: uploaded)" in result.output
    assert harness.build_calls[0][1] is True
    assert len(harness.sync_client.calls) == 1

    skipped = harness.run("process", str(source), "--sync")
    assert "[skipped]" in skipped.output and len(harness.sync_client.calls) == 1


def test_no_sync_by_default(harness: Harness) -> None:
    source = make_source(harness.tmp)
    harness.run("process", str(source))
    assert harness.build_calls[0][1] is False


def test_failure_exits_nonzero_and_status_shows_it(harness: Harness) -> None:
    source = make_source(harness.tmp)
    harness.parts["llm"].fail_reduce = True  # type: ignore[attr-defined]
    result = harness.run("process", str(source))
    assert result.exit_code == 1
    assert "[failed]    Lesson 01.mp4: simulated crash" in result.output
    status = harness.run("status")
    assert status.exit_code == 0
    assert "failed" in status.output and "4/5 stages" in status.output

    harness.parts["llm"].fail_reduce = False  # type: ignore[attr-defined]
    assert harness.run("process", str(source)).exit_code == 0
    assert "complete  5/5 stages" in harness.run("status").output


def test_status_empty_and_after_sync(harness: Harness) -> None:
    assert "no videos recorded yet" in harness.run("status").output
    source = make_source(harness.tmp)
    harness.run("process", str(source))
    assert "not synced" in harness.run("status").output
    synced = harness.run("sync")
    assert synced.exit_code == 0 and "[uploaded] Lesson 01.mp4" in synced.output
    assert "complete  5/5 stages  synced" in harness.run("status").output
    assert "[unchanged]" in harness.run("sync").output
    assert "[replaced]" in harness.run("sync", "--force").output


def test_sync_dry_run_does_not_contact_the_server(harness: Harness) -> None:
    harness.run("process", str(make_source(harness.tmp)))
    result = harness.run("sync", "--dry-run")
    assert result.exit_code == 0 and "[would-sync] Lesson 01.mp4" in result.output
    assert harness.sync_client.calls == []


def test_sync_reports_errors_from_the_server(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from framescribe.errors import SyncError

    harness.run("process", str(make_source(harness.tmp)))

    def boom(*a: object, **k: object) -> None:
        raise SyncError("HTTP 500")

    harness.sync_client.sync = boom  # type: ignore[method-assign]
    result = harness.run("sync")
    assert result.exit_code == 1 and "[failed] Lesson 01.mp4: HTTP 500" in result.output


def test_sync_without_openwebui_config_is_a_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = Harness(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "build_sync", real_build_sync)  # needs a knowledge id and key
    harness.run("process", "--dry-run", str(make_source(tmp_path)))
    result = harness.run("sync")
    assert result.exit_code == 2 and "knowledge_id" in result.output


def test_watch_once_processes_stable_files(harness: Harness) -> None:
    make_source(harness.tmp, "incoming/a.mp4")
    result = harness.run("watch", str(harness.tmp / "source"), "--once")
    assert result.exit_code == 0, result.output
    assert "watching" in result.output and "[processed] incoming/a.mp4" in result.output
    assert (harness.tmp / "notes" / "incoming-a.md").exists()
    again = harness.run("watch", str(harness.tmp / "source"), "--once")
    assert "[skipped]   incoming/a.mp4" in again.output


def test_watch_refuses_unsafe_notes_dir_and_missing_folder(
    harness: Harness, tmp_path: Path
) -> None:
    assert harness.run("watch", str(tmp_path / "nope"), "--once").exit_code == 2
    (tmp_path / "source").mkdir()
    unsafe = tmp_path / "unsafe.toml"
    unsafe.write_text(f'notes_dir = "{tmp_path / "source" / "notes"}"\n', encoding="utf-8")
    result = runner.invoke(
        cli.app, ["watch", str(tmp_path / "source"), "--once", "--config", str(unsafe)]
    )
    assert result.exit_code == 2 and "read-only" in result.output


def test_missing_input_and_bad_config(harness: Harness, tmp_path: Path) -> None:
    missing = harness.run("process", str(tmp_path / "nothing.mp4"))
    assert missing.exit_code == 2 and "no such file" in missing.output
    bad = runner.invoke(cli.app, ["process", str(tmp_path), "--config", str(tmp_path / "x.toml")])
    assert bad.exit_code == 2 and "config file not found" in bad.output


def test_empty_folder_reports_no_videos(harness: Harness) -> None:
    (harness.tmp / "empty").mkdir()
    result = harness.run("process", str(harness.tmp / "empty"))
    assert result.exit_code == 0 and "no videos found" in result.output


def test_help_lists_every_command() -> None:
    result = runner.invoke(cli.app, ["--help"])
    for name in ("process", "watch", "status", "sync", "config", "version"):
        assert name in result.output
    process_help = runner.invoke(cli.app, ["process", "--help"])
    for flag in ("--config", "--force", "--vlm-mode", "--sync", "--dry-run"):
        assert flag in process_help.output
