# 02_extract - audio, frames, OCR, optional VLM

One job: turn a video file into transcript segments and timestamp-aligned visual context.

## Inputs
- Working (this run): `../01_design/output/design.md`
- Reference (every run): `../../_shared/ground-rules.md`
- Reference (every run): `../../_shared/acceptance-criteria.md`

Do NOT load: summarization, CLI or sync code; other stages' outputs.

## Process
1. If an input is missing or empty, stop and say which.
2. Implement `ffmpeg` command builders, the `Transcriber` protocol with a lazy faster-whisper adapter, scene-change keyframe selection, perceptual dedup, OCR and the optional Ollama VLM, plus timestamp alignment.
2a. Persist the stage's result as the portable `assets/<slug>/metadata.json` (`metadata.py`, schema version 1, relative paths only, atomic write) so notes can be regenerated without re-extracting.
3. Cover them with mocked tests (no `ffmpeg`, models or GPU needed). Run `python -m pytest -q` from the workspace root with the project virtual environment.
4. Record the modules and tests in `output/extract-summary.md`.

## Outputs
- `extract-summary.md` -> `output/`
- `check.md` -> `output/` (first line `pass` or `fail: <why>`)

## Check
Run the test suite, `ruff check .`, `ruff format --check .` and `python3 _tools/links.py` from the workspace root. All must pass; write `pass` or `fail: <why>` as the first line of `output/check.md`.
