# CLI and sync summary (M4)

What stage 04 delivered. Inputs come from [the summarization summary](../../03_summarize/output/summarize-summary.md).

## Modules (`src/framescribe/`)

| Module | Job |
|---|---|
| `ledger.py` | SQLite ledger: `videos` (fingerprint, slug, note hash, Open WebUI id and hash, last error) and `stages` (`audio`, `transcript`, `frames`, `vision`, `notes`, `owui_sync`, each with a JSON checkpoint); partial SHA-256 fingerprint; read-only mode |
| `pipeline.py` | `Backends` (everything with side effects, injectable), `Pipeline.process_path` / `process_video` with per-stage resume, `--force`, dry-run planning, read-only-source guard, `sync_pending` |
| `watcher.py` | polling watcher with size-and-mtime debounce; clock and sleep injected |
| `metadata.py` | portable `assets/<slug>/metadata.json` (schema version 1): `save_metadata` writes atomically, `load_metadata` validates the version, content and relative paths |
| `resummarize.py` | target resolution (slug, explicit path, `--all`), regenerates a note from `metadata.json` only, updates the ledger and optionally syncs |
| `cli.py` | typer commands `process`, `resummarize`, `watch`, `status`, `sync`, `config`, `version` |

## Files outside the package

- `systemd/user/framescribe-watch.service`: user unit using `%h`, an optional `EnvironmentFile=-%h/.config/framescribe/env`, and an editable `Nice=`.
- `examples/config.example.toml`: every setting documented; a test asserts it loads and equals the defaults and covers every field.
- `README.md`: install, quickstart, configuration, optional cloud and Open WebUI, watcher and service setup, low-VRAM tips, development.

## Behaviour proven by tests

- A simulated crash during summarization resumes at `notes` with transcription and extraction counted once; a crash during transcription reuses the extracted audio.
- A second run skips completed videos without calling `ffmpeg`; `--force` redoes everything; a changed source is reprocessed; a deleted note is rebuilt from checkpoints.
- The source folder's file contents, sizes and mtimes are identical after runs that include failures, `--force` and `--dry-run`; an output folder inside the source folder is refused.
- The watcher hands a file over only after its size and mtime stay unchanged for `stable_seconds` on the injected clock, and only once per version of the file.
- CLI: `process`, `watch --once`, `status`, `sync` with `--dry-run`, `--force`, `--vlm-mode`, `--sync`, `--config`, exit codes 0, 1 and 2.
- `metadata.json` is written atomically before the notes stage, backfilled from ledger checkpoints for older videos, round-trips losslessly, and rejects unsupported versions and absolute paths.
- `resummarize` by slug, by explicit path, with `--all`, `--provider`, `--model`, `--dry-run` and `--sync`; works with the video deleted and extraction backends unavailable; updates the ledger note hash and clears the sync marker only for tracked videos; works without a ledger file.
