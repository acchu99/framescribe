"""PDF export, verification, and cleanup of per-video artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import make_backends, make_settings, make_source
from framescribe.config import Settings
from framescribe.export import PdfExportError, export_pdf, verify_pdf
from framescribe.ledger import Ledger
from framescribe.pipeline import Pipeline
from framescribe.watcher import Watcher
from test_resummarize import Env

FAKE_PDF = b"%PDF-1.7\n% fake renderer output\n"


class Renderer:
    """Records what it was asked to render and checks images exist at render time."""

    def __init__(self, payload: bytes = FAKE_PDF) -> None:
        self.payload = payload
        self.calls: list[tuple[str, Path]] = []
        self.images_seen: list[Path] = []

    def __call__(self, text: str, base_dir: Path, out: Path) -> None:
        self.calls.append((text, base_dir))
        for line in text.splitlines():
            if line.startswith("![") and "](./" in line:
                image = base_dir / line.split("](./", 1)[1].rstrip(")")
                assert image.is_file(), f"image missing at render time: {image}"
                self.images_seen.append(image)
        out.write_bytes(self.payload)


def failing(text: str, base_dir: Path, out: Path) -> None:
    raise RuntimeError("renderer exploded")


def settings_for(tmp_path: Path, **output: bool) -> Settings:
    return make_settings(tmp_path, output={"pdf": True, **output})


def run(tmp_path: Path, settings: Settings, renderer, names: tuple[str, ...] = ("Lesson 01.mp4",)):
    for name in names:
        make_source(tmp_path, name)
    backends, _ = make_backends()
    backends.pdf_renderer = renderer
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        return pipe.process_path(tmp_path / "source"), pipe, backends


def tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


# ----------------------------------------------------------------- renderer + verification


def test_verify_pdf_accepts_valid_and_rejects_bad(tmp_path: Path) -> None:
    good = tmp_path / "a.pdf"
    good.write_bytes(FAKE_PDF)
    verify_pdf(good)
    empty = tmp_path / "b.pdf"
    empty.write_bytes(b"")
    junk = tmp_path / "c.pdf"
    junk.write_bytes(b"<html>")
    for bad in (empty, junk, tmp_path / "missing.pdf"):
        with pytest.raises(PdfExportError):
            verify_pdf(bad)


def test_export_pdf_does_not_clobber_existing_pdf_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "x.pdf"
    target.write_bytes(FAKE_PDF + b"old")
    with pytest.raises(PdfExportError):
        export_pdf("t", tmp_path, target, failing)
    assert target.read_bytes() == FAKE_PDF + b"old"
    assert tree(tmp_path) == {"x.pdf"}  # no temp file left behind
    with pytest.raises(PdfExportError):
        export_pdf("t", tmp_path, target, Renderer(payload=b""))
    assert target.read_bytes() == FAKE_PDF + b"old"


def test_real_weasyprint_renders_a_verified_pdf(tmp_path: Path) -> None:
    pytest.importorskip("markdown")
    try:
        import weasyprint  # noqa: F401
    except (ImportError, OSError):
        pytest.skip("WeasyPrint or Pango is not available")
    png = tmp_path / "assets" / "s"
    png.mkdir(parents=True)
    # 1x1 PNG
    (png / "frame_0001.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d4944415478da63f8ffff3f0005fe02fea7d6a6ab0000000049454e44ae426082"
        )
    )
    text = (
        '---\ntitle: "T"\n---\n\n# T\n\n## S\n\n![f](./assets/s/frame_0001.png)\n\n'
        "```text\ncode\n```\n"
    )
    out = tmp_path / "s.pdf"
    export_pdf(text, tmp_path, out)
    data = out.read_bytes()
    assert data.startswith(b"%PDF-") and len(data) > 500


# ----------------------------------------------------------------- pipeline cleanup


def test_pdf_only_remains_and_markdown_is_removed_after_verification(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    renderer = Renderer()
    [result], _, _ = run(tmp_path, settings, renderer)
    assert result.status == "processed" and "pdf" in result.ran
    assert result.note_file == "lesson-01.pdf"
    assert tree(settings.notes_dir) == {"lesson-01.pdf"}
    assert (settings.notes_dir / "lesson-01.pdf").read_bytes().startswith(b"%PDF-")
    assert renderer.images_seen, "slide images must be present when rendering"
    assert not settings.work_dir.joinpath("lesson-01").exists()


def test_keep_markdown_preserves_note_and_its_images(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, keep_markdown=True)
    run(tmp_path, settings, Renderer())
    files = tree(settings.notes_dir)
    assert "lesson-01.md" in files and "lesson-01.pdf" in files
    assert any(f.startswith("assets/lesson-01/frame_") for f in files)  # links stay valid
    assert "assets/lesson-01/metadata.json" not in files


def test_keep_artifacts_preserves_everything_but_markdown(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, keep_artifacts=True)
    run(tmp_path, settings, Renderer())
    files = tree(settings.notes_dir)
    assert "lesson-01.md" not in files and "lesson-01.pdf" in files
    assert "assets/lesson-01/metadata.json" in files
    assert any(f.startswith("assets/lesson-01/frame_") for f in files)


def test_keep_both_keeps_everything(tmp_path: Path) -> None:
    settings = settings_for(tmp_path, keep_markdown=True, keep_artifacts=True)
    run(tmp_path, settings, Renderer())
    files = tree(settings.notes_dir)
    assert {"lesson-01.md", "lesson-01.pdf", "assets/lesson-01/metadata.json"} <= files


@pytest.mark.parametrize("renderer", [failing, Renderer(payload=b""), Renderer(payload=b"nope")])
def test_failed_pdf_keeps_markdown_and_all_artifacts(
    tmp_path: Path, renderer, caplog: pytest.LogCaptureFixture
) -> None:
    settings = settings_for(tmp_path)
    with caplog.at_level("WARNING"):
        [result], _, _ = run(tmp_path, settings, renderer)
    assert result.status == "processed" and "pdf" not in result.ran
    assert result.note_file == "lesson-01.md"
    files = tree(settings.notes_dir)
    assert "lesson-01.md" in files and "assets/lesson-01/metadata.json" in files
    assert any(f.startswith("assets/lesson-01/frame_") for f in files)
    assert "lesson-01.pdf" not in files and not [f for f in files if f.endswith(".tmp")]
    assert "PDF export failed" in caplog.text
    assert not (settings.archive_dir / "assets" / "lesson-01").exists()


def test_pdf_disabled_keeps_legacy_markdown_output(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)  # output.pdf is off in test settings
    run(tmp_path, settings, Renderer())
    files = tree(settings.notes_dir)
    assert "lesson-01.md" in files and "lesson-01.pdf" not in files


def test_other_videos_and_foreign_files_are_untouched(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    # First video kept as markdown + artifacts, so there is another video's output on disk.
    keep = settings_for(tmp_path, keep_markdown=True, keep_artifacts=True)
    run(tmp_path, keep, Renderer(), names=("Other Video.mp4",))
    foreign = {
        settings.notes_dir / "mine.txt": b"mine",
        settings.notes_dir / "assets" / "lesson-01-extra" / "frame_0001.png": b"x",
        settings.notes_dir / "assets" / "lesson-011" / "metadata.json": b"{}",
    }
    for path, data in foreign.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    before = {f: tree(settings.notes_dir) for f in ("other",)}
    other_files = {f for f in before["other"] if "other-video" in f}
    video = make_source(tmp_path, "Lesson 01.mp4")
    backends, _ = make_backends()
    backends.pdf_renderer = Renderer()
    with Ledger(settings.ledger_path) as ledger:
        Pipeline(settings, ledger, backends).process_video(video, video.parent)
    after = tree(settings.notes_dir)
    assert other_files <= after
    for path, data in foreign.items():
        assert path.read_bytes() == data
    assert "lesson-01.pdf" in after and "lesson-01.md" not in after
    assert not [f for f in after if f.startswith("assets/lesson-01/")]
    assert (tmp_path / "source" / "Lesson 01.mp4").exists()


def test_pdf_only_video_is_not_reprocessed(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    _, pipe, backends = run(tmp_path, settings, Renderer())
    transcriber = backends.transcriber
    calls = transcriber.calls  # type: ignore[attr-defined]
    with Ledger(settings.ledger_path) as ledger:
        pipe2 = Pipeline(settings, ledger, backends)
        [again] = pipe2.process_path(tmp_path / "source")
        [dry] = pipe2.process_path(tmp_path / "source", dry_run=True)
        row = ledger.all_videos()[0]
    assert again.status == "skipped" and again.note_file == "lesson-01.pdf"
    assert dry.ran == [] and row.is_complete()
    assert transcriber.calls == calls  # type: ignore[attr-defined]
    assert tree(settings.notes_dir) == {"lesson-01.pdf"}


def test_sync_runs_before_the_note_is_removed(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, output={"pdf": True}, openwebui={"enabled": True})
    make_source(tmp_path, "Lesson 01.mp4")
    backends, parts = make_backends(sync=True)
    backends.pdf_renderer = Renderer()
    seen: list[bool] = []
    real = parts["sync"].sync  # type: ignore[attr-defined]

    def spy(note_path: Path, *a: object, **k: object):
        seen.append(note_path.exists())
        return real(note_path, *a, **k)

    parts["sync"].sync = spy  # type: ignore[attr-defined,method-assign]
    with Ledger(settings.ledger_path) as ledger:
        pipe = Pipeline(settings, ledger, backends)
        [first] = pipe.process_path(tmp_path / "source", sync=True)
        [second] = pipe.process_path(tmp_path / "source", sync=True)
    assert seen == [True] and first.status == "processed"
    assert second.status == "skipped"
    assert tree(settings.notes_dir) == {"lesson-01.pdf"}


def test_watcher_ignores_pdf_outputs(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    root = tmp_path / "watched"
    root.mkdir()
    (root / "lesson-01.pdf").write_bytes(FAKE_PDF)
    (root / "lesson-01.md").write_text("x")
    handed: list[Path] = []
    clock = iter(range(0, 1000, 100))
    watcher = Watcher(
        root, settings, handed.append, clock=lambda: next(clock), sleep=lambda s: None
    )
    watcher.tick()
    watcher.tick()
    assert handed == []


# ----------------------------------------------------------------- resummarize


def test_resummarize_works_for_pdf_only_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, monkeypatch, pdf=True)
    env.settings = settings_for(tmp_path)
    renderer = Renderer()
    monkeypatch.setattr("framescribe.export.render_pdf", renderer)
    make_source(tmp_path, "Lesson 01.mp4")
    backends, _ = make_backends()
    backends.pdf_renderer = renderer
    with Ledger(env.settings.ledger_path) as ledger:
        Pipeline(env.settings, ledger, backends).process_path(tmp_path / "source")
    assert tree(env.notes) == {"lesson-01.pdf"}
    old_pdf = (env.notes / "lesson-01.pdf").stat().st_mtime_ns

    result = env.run("lesson-01")
    assert result.exit_code == 0, result.output
    assert "[resummarized] lesson-01" in result.output and "lesson-01.pdf" in result.output
    assert tree(env.notes) == {"lesson-01.pdf"}
    assert (env.notes / "lesson-01.pdf").stat().st_mtime_ns >= old_pdf
    assert renderer.calls[-1][1] == env.settings.archive_dir  # images came from the archive
    assert renderer.images_seen[-1].is_relative_to(env.settings.archive_dir)

    everything = env.run("--all")
    assert everything.exit_code == 0 and "1 note(s): 0 failed" in everything.output
    assert tree(env.notes) == {"lesson-01.pdf"}


def test_resummarize_failure_keeps_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, monkeypatch, pdf=True)
    env.settings = settings_for(tmp_path)
    make_source(tmp_path, "Lesson 01.mp4")
    backends, _ = make_backends()
    backends.pdf_renderer = Renderer()
    with Ledger(env.settings.ledger_path) as ledger:
        Pipeline(env.settings, ledger, backends).process_path(tmp_path / "source")
    monkeypatch.setattr("framescribe.export.render_pdf", failing)
    result = env.run("lesson-01")
    assert result.exit_code == 0
    assert tree(env.notes) == {"lesson-01.pdf", "lesson-01.md"}  # note kept, old PDF intact


def test_html_drops_frontmatter_unsafe_tags_and_remote_images() -> None:
    from framescribe.export import markdown_to_html

    html = markdown_to_html(
        '---\ntitle: "SecretFM"\n---\n# Hi\n\n<script>x()</script>\n\n'
        "![a](https://example.com/a.png) ![b](../../etc/x.png) ![c](./assets/s/f.png)\n"
    )
    assert "SecretFM" not in html and "<script" not in html
    assert "example.com" not in html and "etc/x.png" not in html
    assert 'src="./assets/s/f.png"' in html


def test_cli_flags_override_output_settings(tmp_path: Path) -> None:
    from framescribe.cli import _load

    cfg = tmp_path / "c.toml"
    cfg.write_text(f'notes_dir = "{tmp_path / "n"}"\n', encoding="utf-8")
    default = _load(cfg)
    assert (default.output.pdf, default.output.keep_markdown, default.output.keep_artifacts) == (
        True,
        False,
        False,
    )
    flagged = _load(cfg, output={"pdf": False, "keep_markdown": True, "keep_artifacts": None})
    assert (flagged.output.pdf, flagged.output.keep_markdown, flagged.output.keep_artifacts) == (
        False,
        True,
        False,
    )
