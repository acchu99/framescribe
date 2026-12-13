# Acceptance criteria

One home for what "done" means. Stages cite these by number.

1. **AC1 - scaffold.** Package installs with `uv pip install -e ".[dev]"`; config loads from TOML with `FRAMESCRIBE_*` environment overrides (defaults < file < environment < command line); `pytest`, `ruff check` and `ruff format --check` pass; the public-repo audit in [ground rules](ground-rules.md) is clean.
2. **AC2 - extraction.** `ffmpeg` command construction, transcript parsing, scene-change selection, perceptual dedup with a Hamming threshold, and OCR/VLM-to-transcript timestamp alignment are covered by mocked unit tests; VLM modes `off`, `auto`, `all` behave as specified. Tests need no `ffmpeg`, models or GPU.
3. **AC3 - summarization and notes.** Chunks respect time and token bounds; Ollama, OpenAI-compatible and Anthropic clients send and parse the right request shapes; a golden Markdown snapshot pins the note layout (frontmatter, Executive Summary, `[MM:SS]` sections, Key Takeaways, code and slide blocks, relative image links).
4. **AC4 - Open WebUI sync.** Upload, replace (remove the old file id, then add), unchanged-skip, `400 Duplicate content` and processing-error handling are covered with a mocked HTTP transport. Sync is off by default.
5. **AC5 - CLI and resilience.** `process`, `watch`, `status`, `sync` work through the typer test runner including `--dry-run`, `--force`, `--vlm-mode`, `--sync`, `--config`; a simulated mid-run crash resumes without re-transcribing; a second run skips completed files; the source folder is never written; the watcher waits for file-size stability.
6. **AC6 - verification.** Full suite and lint pass; the public-repo audit is clean; one read-only smoke test on a real machine confirms the source is untouched, the note and images are valid, and optional sync succeeds. This criterion is manual and stays pending until a maintainer runs it.
