# 03_summarize - chunk, summarize, render, sync client

One job: turn aligned transcript and visual context into a Markdown note and (optionally) sync it to Open WebUI.

## Inputs
- Working (this run): `../02_extract/output/extract-summary.md`
- Reference (every run): `../../_shared/ground-rules.md`
- Reference (every run): `../../_shared/acceptance-criteria.md`

Do NOT load: CLI, ledger or watcher code.

## Process
1. If an input is missing or empty, stop and say which.
2. Implement the time- and token-bounded chunker, the Ollama, OpenAI-compatible and Anthropic clients, the map-reduce summarizer, the Markdown renderer and the Open WebUI sync client.
2a. Expose note generation as one function over `metadata.json` data (`render_note`), shared by the pipeline and by `resummarize`.
3. Pin the note layout with a golden snapshot test; mock all HTTP with `httpx.MockTransport`.
4. Record the modules and tests in `output/summarize-summary.md`.

## Outputs
- `summarize-summary.md` -> `output/`
- `check.md` -> `output/` (first line `pass` or `fail: <why>`)

## Check
Run the test suite, `ruff check .`, `ruff format --check .` and `python3 _tools/links.py` from the workspace root. All must pass; write `pass` or `fail: <why>` as the first line of `output/check.md`.
