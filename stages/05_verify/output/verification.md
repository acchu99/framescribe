# Verification record

Inputs: [the CLI and sync summary](../../04_cli_sync/output/cli-sync-summary.md), checked against [the acceptance criteria](../../../_shared/acceptance-criteria.md).

## Automated (done)

| Check | Command (workspace root) | Result |
|---|---|---|
| unit tests | `.venv/bin/pytest -q` | pass; needs no extras, `ffmpeg`, GPU or network |
| lint | `.venv/bin/ruff check .` | pass |
| format | `.venv/bin/ruff format --check .` | pass |
| links | `python3 _tools/links.py` | pass, 0 broken |
| public-repo audit | `git grep` over tracked and staged files for the maintainer's private deny-list | prints nothing |

## Manual smoke test (M5): passed (done), intentionally not automated

A maintainer performed this once on a real machine with the extras and `ffmpeg` installed:

1. Pick one real tutorial video in a folder that is mounted read-only or snapshotted beforehand.
2. Run `framescribe process <video> --dry-run`, then `framescribe process <video>`.
3. Confirm the source folder is unchanged (compare a listing or checksums taken before and after).
4. Open the note and check frontmatter, `[MM:SS]` sections, takeaways, code and slide blocks, and that every `./assets/<slug>/frame_XXXX.png` link opens.
5. Watch memory and GPU usage during the run; it should stay within the machine's limits with the default CPU/int8 transcription.
6. Optional: set `[openwebui]` and run `framescribe process <video> --sync`, then confirm the note appears in the Knowledge base and that a second run changes nothing.
7. Record the outcome here and change `check.md` to `pass` (done, see below).

Outcome: the manual smoke test was performed read-only on a real machine and passed; issues found during it were fixed, and `check.md` is now `pass`.
