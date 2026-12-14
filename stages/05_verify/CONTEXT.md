# 05_verify - tests, audits, manual smoke test

One job: confirm the finished tool meets every acceptance criterion.

## Inputs
- Working (this run): `../04_cli_sync/output/cli-sync-summary.md`
- Reference (every run): `../../_shared/acceptance-criteria.md`
- Reference (every run): `../../_shared/ground-rules.md`

Do NOT load: stage reference material beyond the summaries.

## Process
1. If an input is missing or empty, stop and say which.
2. Run, from the workspace root with the project virtual environment: `python -m pytest -q`, `ruff check .`, `ruff format --check .`, `python3 _tools/links.py`.
3. Run the public-repo audit from the ground rules (a `git grep` of tracked and staged files for the maintainer's private deny-list); it must print nothing.
4. Record results in `output/verification.md`.
5. Manual step (done, passed; never automated, M5): a maintainer ran the tool read-only against one real video on a real machine, then confirmed the source folder is unchanged, the note and keyframe images are valid, memory and VRAM stay within limits, and optional Open WebUI sync succeeds.

## Outputs
- `verification.md` -> `output/`
- `check.md` -> `output/` (first line `pass` or `fail: <why>`)

## Check
Steps 2 and 3 are scripted and must pass. The manual smoke test is a person's act; if it has not been done, `check.md` stays `fail: manual smoke test pending` even when the automated steps pass. The manual smoke test (M5) has now been done and passed, so `check.md` is `pass`.
