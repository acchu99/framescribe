# Design summary

The decisions stages 02 to 04 implement. Source of truth for intent is [the plan](../../../_shared/plan.md).

## Module map (`src/framescribe/`)

| Module | Job |
|---|---|
| `config.py` | settings models, TOML loading, `FRAMESCRIBE_*` overrides, XDG default paths |
| `ffmpeg.py` | command builders and a thin runner (audio, scene frames, probe) |
| `transcribe.py` | `Transcriber` protocol, lazy faster-whisper adapter, segment parsing |
| `frames.py` | keyframe selection, pure-Python dHash, Hamming dedup |
| `ocr.py`, `vlm.py` | OCR engine protocol with lazy adapter; Ollama captioning and mode logic |
| `align.py`, `vision.py` | map frames to transcript segments by timestamp; the OCR plus VLM stage |
| `models.py`, `errors.py` | shared data types; exception types and the lazy optional-import helper |
| `chunker.py` | time- and token-bounded chunks |
| `llm.py` | Ollama, OpenAI-compatible and Anthropic clients behind one protocol |
| `summarize.py`, `render.py` | map-reduce summary; Markdown note renderer |
| `util.py` | slugs, hashing, atomic writes |
| `owui.py` | idempotent Open WebUI Knowledge sync |
| `ledger.py`, `pipeline.py`, `watcher.py`, `cli.py` | resumable state, orchestration, debounced watcher, commands |

## Configuration

Precedence, lowest to highest: built-in defaults, `config.toml`, `FRAMESCRIBE_*` environment variables, command-line flags. Sections: top level (`notes_dir`, `ledger_path`, `work_dir`, `nice`), `whisper`, `frames`, `ocr`, `vlm`, `ollama`, `llm`, `chunking`, `openwebui`, `watch`. Environment names are `FRAMESCRIBE_<SECTION>_<KEY>`, plus the aliases `FRAMESCRIBE_MODEL` and `FRAMESCRIBE_API_KEY` for the summarizer. Secrets are wrapped so they never print.

## Ledger (SQLite, default `$XDG_STATE_HOME/framescribe/ledger.db`)

- `videos`: root, relative path, size, mtime, partial SHA-256, slug, note path, note hash, Open WebUI file id and synced hash, last error.
- `stages`: one row per video and stage (`audio`, `transcript`, `frames`, `vision`, `notes`, `owui_sync`) holding a JSON checkpoint payload.
- A changed fingerprint resets the video's stages; an unchanged one is skipped.

## Note template

YAML frontmatter, `## Executive Summary`, `## Timeline` with `### [MM:SS] Title` sections, `## Key Takeaways`, `## Extracted Code and Slides` with fenced text and `./assets/<slug>/frame_XXXX.png` links.

## Implemented (M1)

`pyproject.toml` (hatchling, optional extras `whisper`, `ocr`, `vision`, `all`, `dev`), `src/framescribe/config.py` (settings models, TOML plus `FRAMESCRIBE_*` loader, XDG default paths, secret masking), `src/framescribe/cli.py` (`version` and `config` commands), and `tests/` (hermetic fixtures, config precedence tests).
