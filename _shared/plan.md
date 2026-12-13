# Plan - local video-to-Markdown study notes pipeline

The specification every stage builds against. It is hardware-agnostic: the default profile must run on a machine with a low-VRAM GPU (about 4 GB) and 16 GB of RAM, and scale up purely through configuration.

## 1. Architecture and stack

Python 3.11+ package in a `src/` layout, built with hatchling. Dependencies: typer (CLI), pydantic (settings), httpx (HTTP), stdlib `sqlite3` (ledger). The only required system binary is `ffmpeg`. Heavy ML dependencies (faster-whisper, rapidocr, Pillow) are optional extras imported lazily, so the core package and the unit tests run without them.

The pipeline is strictly sequential so a small GPU never has to hold a speech model, a vision model and a text model at once:

1. **Ingest and state ledger.** Fingerprint each video (relative path, size, mtime, plus a fast partial SHA-256) in a SQLite ledger that tracks per-stage checkpoints: `audio`, `transcript`, `frames`, `vision`, `notes`, `owui_sync`. The source folder is read-only. Completed videos are skipped; a crash resumes from the last finished stage.
2. **Audio and transcription.** `ffmpeg` extracts 16 kHz mono WAV, then faster-whisper (CPU and int8 by default, so VRAM stays free) emits timestamped segments. A thin `Transcriber` protocol leaves room for other engines.
3. **Keyframes and dedup.** The `ffmpeg` scene-change filter with a minimum interval and a frame cap selects candidates; a perceptual difference hash with a Hamming threshold drops near-duplicates; kept frames are written under the notes folder as `assets/<slug>/frame_XXXX.png`.
4. **Visual context.** OCR (always on, no VRAM) reads slide, terminal and code text per keyframe and aligns it to transcript segments by timestamp. An optional vision-language model (via Ollama) captions frames; modes are `off`, `auto` (only frames with little OCR text, such as diagrams) and `all`. The model is unloaded afterwards so the text model can load.
5. **Chunked summarization.** Transcript plus aligned visual context is cut into time- and token-bounded chunks (about 10-15 minutes or 3-4k tokens, configurable) and summarized map-reduce style. Default provider: local Ollama. Optional: an OpenAI-compatible endpoint or the Anthropic Messages API, selected by configuration or environment.
6. **Markdown and optional Open WebUI sync.** Write `<notes_dir>/<slug>.md` with YAML frontmatter, Executive Summary, `[MM:SS]` sections, Key Takeaways, extracted code and slide blocks, and relative image links. If enabled, sync idempotently to an Open WebUI Knowledge base: compare the note hash to the ledger, remove the previously uploaded file, upload, attach, record the new file id and hash, and tolerate a `400 Duplicate content` response.

7. **Portable metadata and re-summarization.** When the visual stage finishes, write `assets/<slug>/metadata.json` atomically: schema version, relative source path, transcript segments and every kept frame with OCR text, caption and aligned segment, with relative paths only so the folder can be copied to another machine. `resummarize` reads only this file to regenerate a note with another provider or model, without the video, `ffmpeg`, Whisper or OCR; it updates the ledger note hash and sync marker when the video is tracked and tolerates an absent ledger.

CLI: `process <file|dir>` (`--config`, `--force`, `--vlm-mode`, `--sync`, `--dry-run`), `resummarize [target]` (`--all`, `--provider`, `--model`, `--sync`, `--dry-run`), `watch <dir>` (waits for file-size stability, ledger-backed), `status`, `sync`. A generic `systemd --user` unit template uses `%h` and an optional `EnvironmentFile`.

## 2. Trade-offs and risks

1. faster-whisper is the default over whisper.cpp because it installs through pip or uv on Linux and macOS and runs int8 on CPU without touching the GPU.
2. A vision model on every frame of a long video is slow and hot on a low-VRAM GPU. OCR by default plus `vlm.mode = auto` (or `off` for batch runs) limits the VLM to diagrams.
3. Open WebUI Knowledge indexes the Markdown text, not images, so OCR text and VLM captions are embedded inline in the note; image links stay for Markdown readers.
4. Hardware friendliness without hardcoding: threads, device, compute type, chunk size, keep-alive and nice level are all settings (config file and environment), never constants in code.

## 3. Milestones

- **M1** scaffold: package, config loader (TOML plus environment overrides), lint and test harness.
- **M2** extraction: audio, transcript, keyframes, dedup, OCR, optional VLM, timestamp alignment.
- **M3** summarization: chunker, provider clients, Markdown renderer, Open WebUI sync.
- **M4** CLI, ledger, watcher, service unit, example config, README.
- **M5** manual end-to-end smoke test on a real machine with a real video (not automated; see stage 05).
