from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from fakes import FakeLlm, FakeSync, make_backends, make_settings, make_source
from framescribe import cli
from framescribe.config import LlmSettings, OllamaSettings
from framescribe.errors import SyncError
from framescribe.ledger import Ledger, VideoRow
from framescribe.metadata import metadata_path
from framescribe.pipeline import Pipeline
from framescribe.util import sha256_bytes

runner = CliRunner()
SLUG = "lesson-01"


def forbidden(*args: object, **kwargs: object) -> None:
    raise AssertionError("resummarize must not build extraction backends")


class Env:
    """A processed video, plus fakes for the only backends resummarize may build."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extra_config: str = "",
        pdf: bool = False,
    ) -> None:
        self.tmp = tmp_path
        self.settings = make_settings(tmp_path)
        self.notes = self.settings.notes_dir
        self.config = tmp_path / "config.toml"
        self.config.write_text(
            f'notes_dir = "{self.notes}"\n'
            f'ledger_path = "{self.settings.ledger_path}"\n'
            f'work_dir = "{self.settings.work_dir}"\n'
            'ffmpeg_bin = "ffmpeg-that-does-not-exist"\n'
            f"output = {{ pdf = {str(pdf).lower()} }}\n"
            f"{extra_config}",
            encoding="utf-8",
        )
        self.llm = FakeLlm()
        self.llm_settings: list[tuple[LlmSettings, OllamaSettings]] = []
        self.sync_client = FakeSync()
        self.sync_built = 0
        monkeypatch.setattr(cli, "make_llm_client", self._make_llm)
        monkeypatch.setattr(cli, "build_sync", self._build_sync)
        monkeypatch.setattr(cli, "build_backends", forbidden)
        self.parts: dict[str, Any] = {}

    def _make_llm(self, llm: LlmSettings, ollama: OllamaSettings) -> FakeLlm:
        self.llm_settings.append((llm, ollama))
        return self.llm

    def _build_sync(self, settings: Any) -> FakeSync:
        self.sync_built += 1
        return self.sync_client

    def process(self, name: str = "Lesson 01.mp4", sync: bool = False) -> None:
        make_source(self.tmp, name)
        backends, self.parts = make_backends(sync=sync)
        backends.sync = self.sync_client if sync else None  # type: ignore[assignment]
        with Ledger(self.settings.ledger_path) as ledger:
            Pipeline(self.settings, ledger, backends).process_path(self.tmp / "source", sync=sync)

    def run(self, *args: str, config: bool = True) -> Any:
        extra = ["--config", str(self.config)] if config else []
        return runner.invoke(cli.app, ["resummarize", *args, *extra])

    def note(self, slug: str = SLUG, notes: Path | None = None) -> str:
        return ((notes or self.notes) / f"{slug}.md").read_text(encoding="utf-8")

    def meta(self, slug: str = SLUG, notes: Path | None = None) -> Path:
        return metadata_path(notes or self.notes, slug)

    def row(self) -> VideoRow:
        with Ledger(self.settings.ledger_path, readonly=True) as ledger:
            [row] = ledger.all_videos()
        return row


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    e = Env(tmp_path, monkeypatch)
    e.process("Lesson 01.mp4")
    return e


# ---------------------------------------------------------------- target resolution


def test_resummarize_by_slug(env: Env) -> None:
    before = env.note()
    result = env.run(SLUG, "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert f"[resummarized] {SLUG} -> " in result.output and "1 note(s): 0 failed" in result.output
    after = env.note()
    assert after != before
    assert 'summary_model: "alt-model"' in after and 'summary_model: "alt-model"' not in before
    assert "A short overview." in after and "def build():" in after  # visual blocks survive
    assert 'source: "Lesson 01.mp4"' in after and 'duration: "00:40"' in after


def test_resummarize_by_explicit_metadata_path(env: Env) -> None:
    result = env.run(str(env.meta()), "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert 'summary_model: "alt-model"' in env.note()


def test_explicit_path_resolves_the_note_next_to_its_own_notes_dir(env: Env) -> None:
    copied = env.tmp / "elsewhere" / "my-notes"
    shutil.copytree(env.notes / "assets", copied / "assets")
    result = env.run(str(env.meta(notes=copied)), "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert 'summary_model: "alt-model"' in env.note(notes=copied)
    assert 'summary_model: "alt-model"' not in env.note()  # the configured notes dir is untouched
    assert "ledger: untracked" in result.output


def test_unknown_slug_and_bad_paths_fail_clearly(env: Env) -> None:
    unknown = env.run("no-such-video")
    assert unknown.exit_code == 2 and "no metadata for slug 'no-such-video'" in unknown.output
    missing = env.run(str(env.tmp / "nope" / "assets" / "x" / "metadata.json"))
    assert missing.exit_code == 2 and "metadata file not found" in missing.output
    stray = env.tmp / "metadata.json"
    stray.write_text("{}", encoding="utf-8")
    misplaced = env.run(str(stray))
    assert misplaced.exit_code == 2 and "not laid out as" in misplaced.output
    assert env.run().exit_code == 2
    assert "--all" in env.run().output


def test_invalid_metadata_exits_nonzero_without_touching_the_note(env: Env) -> None:
    before = env.note()
    env.meta().write_text("{broken", encoding="utf-8")
    result = env.run(SLUG)
    assert result.exit_code == 1
    assert f"[failed]       {SLUG}:" in result.output and "not valid JSON" in result.output
    assert env.note() == before and env.llm.calls == 0


def test_unsupported_schema_version_is_reported(env: Env) -> None:
    path = env.meta()
    path.write_text(
        path.read_text(encoding="utf-8").replace('"schema_version": 1', '"schema_version": 99'),
        encoding="utf-8",
    )
    result = env.run(SLUG)
    assert result.exit_code == 1 and "unsupported schema_version 99" in result.output


def test_all_processes_every_metadata_file_in_sorted_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    e.process("week/b.mkv")
    e.process("a.mp4")
    result = e.run("--all", "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert result.output.index("[resummarized] a ") < result.output.index("[resummarized] week-b ")
    assert "2 note(s): 0 failed" in result.output
    assert 'summary_model: "alt-model"' in e.note("a")
    assert 'summary_model: "alt-model"' in e.note("week-b")


def test_all_ignores_the_target_argument(env: Env) -> None:
    result = env.run("anything-at-all", "--all")
    assert result.exit_code == 0 and "1 note(s): 0 failed" in result.output


def test_all_reports_each_failure_and_still_processes_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    e.process("a.mp4")
    e.process("b.mp4")
    e.meta("a").write_text("[]", encoding="utf-8")
    result = e.run("--all", "--model", "alt-model")
    assert result.exit_code == 1
    assert "[failed]       a:" in result.output and "[resummarized] b ->" in result.output
    assert "2 note(s): 1 failed" in result.output
    assert 'summary_model: "alt-model"' in e.note("b")
    assert 'summary_model: "alt-model"' not in e.note("a")


def test_all_with_nothing_to_do_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    result = e.run("--all")
    assert result.exit_code == 0 and "no metadata.json files found" in result.output


def test_llm_failure_is_reported_per_item(env: Env) -> None:
    env.llm.fail_reduce = True
    before = env.note()
    result = env.run(SLUG)
    assert result.exit_code == 1 and "simulated crash" in result.output
    assert env.note() == before


# ---------------------------------------------------------------- provider, model, dry run


def test_provider_and_model_flags_override_the_config(env: Env) -> None:
    result = env.run(SLUG, "--provider", "anthropic", "--model", "frontier-model")
    assert result.exit_code == 0, result.output
    [(llm, _)] = env.llm_settings
    assert llm.provider == "anthropic" and llm.model == "frontier-model"
    assert 'summary_model: "frontier-model"' in env.note()


def test_default_model_comes_from_the_configuration(env: Env) -> None:
    assert env.run(SLUG).exit_code == 0
    [(llm, _)] = env.llm_settings
    assert llm.provider == "ollama" and llm.model == "llama3.2:3b"


def test_bad_provider_and_missing_model_are_usage_errors(env: Env) -> None:
    assert env.run(SLUG, "--provider", "nonsense").exit_code == 2
    result = env.run(SLUG, "--provider", "openai")
    assert result.exit_code == 2 and "llm.model is required" in result.output
    assert env.llm_settings == []


def test_dry_run_changes_nothing_and_calls_no_backend(env: Env) -> None:
    note_before = env.note()
    meta_before = env.meta().read_bytes()
    row_before = env.row()
    result = env.run(SLUG, "--dry-run", "--provider", "openai", "--model", "big", "--sync")
    assert result.exit_code == 0, result.output
    assert f"[dry-run]      {SLUG}  would write " in result.output
    assert f"{SLUG}.md" in result.output and "provider: openai, model: big" in result.output
    assert env.llm_settings == [] and env.llm.calls == 0
    assert env.sync_built == 0 and env.sync_client.calls == []
    assert env.note() == note_before and env.meta().read_bytes() == meta_before
    assert env.row() == row_before


def test_dry_run_with_all_lists_every_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    e.process("a.mp4")
    e.process("b.mp4")
    result = e.run("--all", "--dry-run")
    assert "[dry-run]      a " in result.output and "[dry-run]      b " in result.output
    assert "2 note(s): 0 failed" in result.output


def test_dry_run_still_validates_the_metadata(env: Env) -> None:
    env.meta().write_text("{}", encoding="utf-8")
    result = env.run(SLUG, "--dry-run")
    assert result.exit_code == 1 and "missing schema_version" in result.output


# ---------------------------------------------------------------- no extraction needed


def test_works_without_the_video_or_any_extraction_backend(env: Env) -> None:
    shutil.rmtree(env.tmp / "source")
    runner_fake = env.parts["runner"]
    calls = (
        len(runner_fake.commands),
        env.parts["transcriber"].calls,
        env.parts["ocr"].calls,
    )
    result = env.run(SLUG, "--model", "alt-model")  # ffmpeg_bin points at a missing binary
    assert result.exit_code == 0, result.output
    assert 'summary_model: "alt-model"' in env.note()
    assert (
        len(runner_fake.commands),
        env.parts["transcriber"].calls,
        env.parts["ocr"].calls,
    ) == calls


def test_keyframe_images_are_not_needed_either(env: Env) -> None:
    for png in (env.notes / "assets" / SLUG).glob("*.png"):
        png.unlink()
    result = env.run(SLUG)
    assert result.exit_code == 0, result.output
    assert "![Frame at 00:00](./assets/lesson-01/frame_0001.png)" in env.note()


# ---------------------------------------------------------------- ledger


def test_tracked_video_updates_note_hash_and_clears_the_sync_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    e.process(sync=True)
    before = e.row()
    assert "owui_sync" in before.stages and before.owui_file_id == "file-1"
    result = e.run(SLUG, "--model", "alt-model")
    assert result.exit_code == 0 and "ledger: updated" in result.output
    after = e.row()
    assert after.note_file == f"{SLUG}.md"
    assert after.note_sha256 == sha256_bytes((e.notes / f"{SLUG}.md").read_bytes())
    assert after.note_sha256 != before.note_sha256
    assert "owui_sync" not in after.stages and "notes" in after.stages
    # the old upload is remembered so the next sync replaces it
    assert after.owui_file_id == "file-1" and after.owui_note_sha256 == before.note_sha256
    assert len(e.sync_client.calls) == 1  # only the original sync: no --sync, no new upload

    pushed = runner.invoke(cli.app, ["sync", "--config", str(e.config)])
    assert "[replaced] Lesson 01.mp4" in pushed.output
    assert e.sync_client.calls[-1][1] == "file-1"


def test_without_a_ledger_file_it_works_and_creates_nothing(env: Env) -> None:
    shutil.rmtree(env.settings.ledger_path.parent)
    result = env.run(SLUG, "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert "ledger: untracked" in result.output
    assert 'summary_model: "alt-model"' in env.note()
    assert not env.settings.ledger_path.exists()
    assert not env.settings.ledger_path.parent.exists()


def test_video_missing_from_the_ledger_gets_no_row(env: Env) -> None:
    with Ledger(env.settings.ledger_path) as ledger:
        ledger._db.execute("DELETE FROM videos")  # a ledger that has never seen this video
        ledger._db.commit()
    result = env.run(SLUG)
    assert result.exit_code == 0 and "ledger: untracked" in result.output
    with Ledger(env.settings.ledger_path, readonly=True) as ledger:
        assert ledger.all_videos() == []


def test_same_slug_for_a_different_source_is_not_matched(env: Env) -> None:
    before = env.row()
    path = env.meta()
    path.write_text(
        path.read_text(encoding="utf-8").replace('"Lesson 01.mp4"', '"other/Lesson 01.mp4"'),
        encoding="utf-8",
    )
    result = env.run(SLUG, "--model", "alt-model")
    assert result.exit_code == 0 and "ledger: untracked" in result.output
    assert env.row() == before


def test_copied_folder_never_touches_the_local_ledger(env: Env) -> None:
    before = env.row()
    copied = env.tmp / "other-machine"
    shutil.copytree(env.notes / "assets", copied / "assets")
    result = env.run(str(env.meta(notes=copied)), "--model", "alt-model")
    assert result.exit_code == 0 and "ledger: untracked" in result.output
    assert env.row() == before
    assert (copied / f"{SLUG}.md").exists()


# ---------------------------------------------------------------- sync


def test_sync_flag_pushes_and_records_for_a_tracked_video(env: Env) -> None:
    result = env.run(SLUG, "--sync", "--model", "alt-model")
    assert result.exit_code == 0, result.output
    assert "sync: uploaded" in result.output and env.sync_built == 1
    [(name, previous_id, previous_sha, force)] = env.sync_client.calls
    assert (name, previous_id, previous_sha, force) == (f"{SLUG}.md", None, None, False)
    row = env.row()
    assert row.owui_file_id == "file-1" and "owui_sync" in row.stages
    assert row.owui_note_sha256 == row.note_sha256


def test_sync_replaces_the_previous_upload_of_a_tracked_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(tmp_path, monkeypatch)
    e.process(sync=True)
    previous = e.row()
    result = e.run(SLUG, "--sync", "--model", "alt-model")
    assert "sync: replaced" in result.output
    assert e.sync_client.calls[-1] == (f"{SLUG}.md", "file-1", previous.note_sha256, False)
    row = e.row()
    assert row.owui_file_id == "file-2" and row.owui_note_sha256 == row.note_sha256
    assert row.note_sha256 != previous.note_sha256 and "owui_sync" in row.stages


def test_sync_for_an_untracked_note_leaves_the_ledger_alone(env: Env) -> None:
    shutil.rmtree(env.settings.ledger_path.parent)
    result = env.run(SLUG, "--sync")
    assert result.exit_code == 0 and "sync: uploaded" in result.output
    assert not env.settings.ledger_path.exists()


def test_sync_is_off_by_default_even_when_openwebui_is_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = Env(
        tmp_path,
        monkeypatch,
        extra_config='[openwebui]\nenabled = true\nknowledge_id = "kb"\napi_key = "k"\n',
    )
    e.process()
    result = e.run(SLUG)
    assert result.exit_code == 0 and "sync:" not in result.output
    assert e.sync_built == 0 and e.sync_client.calls == []


def test_sync_failure_is_reported_after_the_note_is_written(env: Env) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise SyncError("HTTP 500")

    env.sync_client.sync = boom  # type: ignore[method-assign]
    result = env.run(SLUG, "--sync", "--model", "alt-model")
    assert result.exit_code == 1
    assert "note written to" in result.output and "sync failed: HTTP 500" in result.output
    assert 'summary_model: "alt-model"' in env.note()
    assert "owui_sync" not in env.row().stages


def test_sync_client_configuration_errors_stop_before_any_summarizing(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(settings: Any) -> None:
        raise SyncError("openwebui.knowledge_id is not set")

    monkeypatch.setattr(cli, "build_sync", broken)
    before = env.note()
    result = env.run(SLUG, "--sync")
    assert result.exit_code == 2 and "knowledge_id" in result.output
    assert env.llm.calls == 0 and env.note() == before


# ---------------------------------------------------------------- help


def test_help_lists_the_command_and_its_flags() -> None:
    top = runner.invoke(cli.app, ["--help"])
    assert "resummarize" in top.output
    result = runner.invoke(cli.app, ["resummarize", "--help"])
    for flag in ("--all", "--provider", "--model", "--sync", "--dry-run", "--config"):
        assert flag in result.output
