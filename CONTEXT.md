# framescribe - the pipeline

The flow in one line: design it, build extraction, build summarization and rendering, build the CLI with sync, then verify it end to end.

| Stage | Job |
|---|---|
| `01_design` | architecture, config, ledger, template |
| `02_extract` | audio, frames, OCR, optional VLM |
| `03_summarize` | chunk, summarize, render, sync client |
| `04_cli_sync` | CLI, ledger, watcher, service unit |
| `05_verify` | tests, audits, manual smoke test |

Each stage's own `CONTEXT.md` holds its inputs, outputs and check.

Factory (stable, every run): `_shared/{plan.md, acceptance-criteria.md, ground-rules.md}`
Product (new each run): each stage's `output/`

The runtime product of the finished tool (notes and keyframe images) is written outside this repository, to a user-configured notes folder.

Status is whatever exists: a stage is complete when its `output/` holds an artifact and the `check.md` there says `pass`. A placeholder that only keeps the empty folder in git does not count.
