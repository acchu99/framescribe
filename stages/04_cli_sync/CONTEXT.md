# 04_cli_sync - CLI, ledger, watcher, service unit

One job: wire the stages into a resumable command-line tool with a background watcher.

## Inputs
- Working (this run): `../03_summarize/output/summarize-summary.md`
- Reference (every run): `../../_shared/ground-rules.md`
- Reference (every run): `../../_shared/acceptance-criteria.md`

Do NOT load: extraction internals beyond their public functions.

## Process
1. If an input is missing or empty, stop and say which.
2. Implement the SQLite ledger with per-stage checkpoints, the resumable pipeline, the debounced watcher, the `process`, `resummarize`, `watch`, `status` and `sync` commands (`resummarize` reads only `metadata.json`: no video, ffmpeg, Whisper or OCR), the user-level service template, the example config and the README.
3. Prove crash-resume, skip-completed and read-only-source behaviour with tests.
4. Record the modules and tests in `output/cli-sync-summary.md`.

## Outputs
- `cli-sync-summary.md` -> `output/`
- `check.md` -> `output/` (first line `pass` or `fail: <why>`)

## Check
Run the test suite, `ruff check .`, `ruff format --check .` and `python3 _tools/links.py` from the workspace root. All must pass; write `pass` or `fail: <why>` as the first line of `output/check.md`.
