<div align="center">

# 🎬 framescribe

### Turn tutorial videos into searchable study notes.

Timestamped Markdown and PDF notes from lecture videos: transcript, on-screen text and diagram captions, entirely on your own machine.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![macOS | Linux](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey)
![Local-first](https://img.shields.io/badge/Local--first-Ollama%20%2B%20faster--whisper-brightgreen)
![MIT License](https://img.shields.io/badge/License-MIT-blue)

</div>

---

## ✨ What it does

Turn tutorial and lecture videos into timestamped study notes (one PDF per video), entirely on your own machine.

framescribe transcribes the audio, picks out keyframes, reads on-screen text (slides, terminals, code) with OCR, optionally describes diagrams with a local vision model, summarizes everything in time-bounded chunks, and writes one Markdown note per video with relative links to the keyframe images, then renders it to a Letter-size PDF with the slides embedded. Notes can optionally be synced into an Open WebUI Knowledge base so you can search them with RAG.

## 🌟 Key features

- **Local by default.** Speech-to-text runs on the CPU (faster-whisper, int8) and summaries come from a local [Ollama](https://ollama.com) model. Nothing leaves your machine unless you opt in.
- **Resumable.** A SQLite ledger checkpoints every stage. Finished videos are skipped, and a crash resumes where it stopped without re-transcribing.
- **Read-only sources.** Your video folders are never written to.
- **Small-GPU friendly.** Stages run one at a time, models are unloaded between stages, and every resource knob is a setting.

## 📝 What a note looks like

```markdown
---
title: "Lesson 01"
source: "course/lesson-01.mp4"
duration: "12:34"
---

# Lesson 01

## Executive Summary
...

## Timeline
### [00:00] Why build systems exist
- ...

## Key Takeaways
- ...

## Extracted Code and Slides
### [05:05] Code
![Frame at 05:05](./assets/course-lesson-01/frame_0002.png)
```

OCR text and diagram captions are embedded in the note itself, so they stay searchable when the note is indexed by Open WebUI; the image links are for Markdown readers.

## 📦 Install

Requirements: Python 3.11 or newer and **ffmpeg** (with `ffprobe`) on your `PATH`, version 5.1 or newer.

```bash
# macOS
brew install ffmpeg
# Debian / Ubuntu
sudo apt install ffmpeg
# Arch-based distributions
sudo pacman -S ffmpeg
```

PDF export uses [WeasyPrint](https://weasyprint.org), which needs the **Pango** system library:

```bash
# macOS
brew install pango
# Debian / Ubuntu
sudo apt install libpango-1.0-0 libpangoft2-1.0-0
# Arch-based distributions
sudo pacman -S pango
```

If WeasyPrint or Pango is missing, framescribe logs a warning and keeps the Markdown note instead (see [PDF export](#-pdf-export-and-artifact-cleanup)).

Install framescribe with [uv](https://docs.astral.sh/uv/) (or plain pip). Heavy dependencies are optional extras, so install only what you use:

```bash
git clone https://github.com/<owner>/framescribe.git
cd framescribe

uv venv
uv pip install -e ".[all]"          # everything: whisper + ocr + vision
# or pick extras:
uv pip install -e ".[whisper]"      # faster-whisper (speech to text)
uv pip install -e ".[ocr]"          # rapidocr (on-screen text)
uv pip install -e ".[vision]"       # Pillow (keyframe de-duplication)

# as a standalone command:
uv tool install ".[all]"
```

| Extra | Provides | Needed for |
|---|---|---|
| `whisper` | faster-whisper (with PyAV below 17, which it needs) | transcription |
| `ocr` | rapidocr-onnxruntime | reading slides and code from frames |
| `vision` | Pillow | perceptual de-duplication of keyframes |
| `all` | all of the above | the full pipeline |
| `dev` | pytest, ruff | development |

Missing extras fail with a message naming the extra to install.

For the default local summarizer, install [Ollama](https://ollama.com) and pull a text model (the default is `llama3.2:3b`):

```bash
ollama pull llama3.2:3b
```

## 🚀 Quickstart

```bash
# See what would happen, changing nothing:
framescribe process ~/Videos/tutorials --dry-run

# Process one video or a whole folder (recursive):
framescribe process ~/Videos/tutorials/lesson-01.mp4
framescribe process ~/Videos/tutorials

# What has been done?
framescribe status

# Redo everything for a video:
framescribe process ~/Videos/tutorials/lesson-01.mp4 --force
```

Each video ends up as `~/framescribe-notes/<slug>.pdf`. While it is processed, framescribe also writes `<slug>.md` and images plus a portable `metadata.json` under `~/framescribe-notes/assets/<slug>/`; by default they are removed once the PDF is verified (see below). The notes folder must not be inside the folder you scan.

| Command | What it does |
|---|---|
| `process PATH...` | Process files or folders. Flags: `--config`, `--force`, `--vlm-mode off\|auto\|all`, `--sync/--no-sync`, `--dry-run`, `--pdf/--no-pdf`, `--keep-markdown`, `--keep-artifacts` |
| `resummarize [TARGET]` | Regenerate notes (and the PDF) from saved metadata alone, e.g. with a different model; no video, ffmpeg, Whisper or OCR needed. Flags: `--all`, `--provider`, `--model`, `--sync`, `--dry-run`, `--pdf/--no-pdf`, `--keep-markdown`, `--keep-artifacts`, `--config` |
| `watch DIR` | Keep running; process each video once its size has stopped changing. `--once` processes what is there and exits |
| `status` | List videos in the ledger with their progress, errors and sync state |
| `sync` | Push new or changed notes to Open WebUI. Flags: `--force`, `--dry-run` |
| `config` | Print the effective configuration (secrets masked) |
| `version` | Print the version |

Exit codes: `0` success, `1` at least one video or note failed, `2` bad usage or configuration.

## 📄 PDF export and artifact cleanup

After the Markdown note is written, framescribe renders it to `<slug>.pdf` (US Letter, headings, code blocks, every slide image embedded) using Python-Markdown and WeasyPrint. The PDF is written to a temp file and checked (exists, non-empty, starts with `%PDF-`) before it replaces anything.

```toml
[output]
pdf = true              # render a PDF per video
keep_markdown = false   # delete <slug>.md once the PDF is verified
keep_artifacts = false  # delete assets/<slug>/ (frames, metadata.json) and temp files
```

Command-line equivalents: `--pdf/--no-pdf`, `--keep-markdown/--no-keep-markdown`, `--keep-artifacts/--no-keep-artifacts` (on `process`, `watch` and `resummarize`); environment: `FRAMESCRIBE_OUTPUT_PDF`, `FRAMESCRIBE_OUTPUT_KEEP_MARKDOWN`, `FRAMESCRIBE_OUTPUT_KEEP_ARTIFACTS`.

- **Only the PDF remains.** With the defaults the notes folder holds just `<slug>.pdf` per video. Cleanup touches only that video's own files (`<slug>.md`, `assets/<slug>/`, leftover temp files); other videos' files and your source videos are never touched.
- **Failure is safe.** If the PDF cannot be produced or fails verification (WeasyPrint or Pango missing, a render error, an empty file), a warning is logged and the Markdown note and every artifact are kept. Nothing is deleted.
- **`keep_markdown = true`** keeps `<slug>.md`. Its slide images are kept as well so the links keep working; only `metadata.json` is removed.
- **`keep_artifacts = true`** keeps `assets/<slug>/` (frames and `metadata.json`), useful for debugging.
- **Open WebUI sync** uploads the Markdown note, so it runs before the note is removed. Later `framescribe sync` runs treat a PDF-only video as nothing to upload; use `framescribe resummarize <slug> --sync` to push a fresh note.
- **Completeness.** A video whose ledger stages are done and whose PDF exists counts as finished: it is skipped, not redone. The watcher only reacts to video files, and the notes folder may not be inside the watched folder.
- **`resummarize` keeps working.** Before artifacts are removed, `metadata.json` and the slide images are copied to a private archive, `archive/assets/<slug>/` next to the ledger (default `~/.local/state/framescribe/archive`), outside the notes folder. `resummarize <slug>` and `--all` read from the notes folder when the metadata is still there and from the archive otherwise, then write the PDF again and clean up as configured. The archive only exists on this machine; copy it if you want to re-summarize elsewhere.

## 🔁 Portable extraction data and `resummarize`

Alongside each note, framescribe writes `<notes_dir>/assets/<slug>/metadata.json`: the full timestamped transcript and every kept keyframe with its OCR text, optional diagram caption and the transcript segment it aligns to. It is written atomically (a temp file in the same directory, then a rename) once the `vision` stage finishes, before the note is summarized. Videos processed before this file existed get it written the next time they run through the notes stage (for example after `--force`), or on the next plain `process` run, which rebuilds a missing file from the ledger checkpoints without running any extraction. Every path in it is relative, never an absolute path on your machine, so the `assets/<slug>/` folder (the PNGs plus `metadata.json`) can be copied to another machine as-is.

```json
{
  "schema_version": 1,
  "source": "course/lesson-01.mp4",
  "slug": "course-lesson-01",
  "title": "Lesson 01",
  "duration_s": 754.2,
  "transcript_model": "small",
  "extracted_at": "2026-01-02T03:04:05Z",
  "segments": [{"start": 0.0, "end": 8.4, "text": "Welcome to the lesson."}],
  "frames": [
    {
      "index": 1,
      "timestamp_s": 305.0,
      "path": "assets/course-lesson-01/frame_0001.png",
      "ocr_text": "def build(): ...",
      "vlm_caption": "",
      "segment_index": 0,
      "aligned_text": "Welcome to the lesson."
    }
  ]
}
```

`segment_index` is the authoritative link into `segments`; `aligned_text` is a convenience copy. Loading validates the file: a missing or unsupported `schema_version`, malformed content, an absolute path or a frame path outside `assets/<slug>/` is rejected with a specific message.

`resummarize` re-runs only the chunking, LLM summarization and Markdown rendering from that file. It never needs the original video, ffmpeg, Whisper, OCR or a vision model, so you can regenerate notes with a stronger model later, or on a different machine:

```bash
framescribe resummarize lesson-01 --provider anthropic --model <model-name>   # by slug
framescribe resummarize ./copied/assets/lesson-01/metadata.json               # by path
framescribe resummarize --all --model <model-name>                            # every note
framescribe resummarize lesson-01 --dry-run                                   # preview only
framescribe resummarize lesson-01 --sync                                      # then push to Open WebUI
```

- **Targets.** `TARGET` is a video slug (`<notes_dir>/assets/<slug>/metadata.json`, with `notes_dir` from your settings) or a path to a `metadata.json`. With `--all` the target is ignored and every `<notes_dir>/assets/*/metadata.json` is processed in sorted order.
- **Where the note goes.** For a slug or `--all`: `<notes_dir>/<slug>.md`. For an explicit path laid out as `<dir>/assets/<slug>/metadata.json`: `<dir>/<slug>.md`, so a copied `assets/<slug>/` folder re-summarizes next to its own notes folder. The note is replaced atomically, and its front matter records the model actually used (`summary_model`).
- **Provider and model.** `--provider` (`ollama`, `openai`, `anthropic`) and `--model` override `llm.provider` and `llm.model`; the usual `FRAMESCRIBE_*` variables and API key rules apply. Only the summarizer is built.
- **Ledger.** If the video is tracked in the local ledger (same slug and source path, and the note lives in your configured notes folder), the stored note hash is updated and its Open WebUI sync marker is cleared, so the next `sync` replaces the old upload. A copied folder, a note in another notes folder, or a missing ledger file work without error and never add a ledger row.
- **Sync.** Off unless you pass `--sync`, even when `openwebui.enabled` is true. With `--sync` the note is pushed right away and the ledger sync marker is updated for tracked videos. An untracked note has no previous upload to replace, so re-syncing it adds a new file to the Knowledge base.
- **Dry run.** `--dry-run` validates the metadata and lists each note that would be written with the provider and model, without building a summarizer, calling any service or changing any file.
- **Failures.** An unknown slug, a missing file or a path that is not laid out as `assets/<slug>/metadata.json` exits `2`. Invalid metadata, a summarizer error or a failed sync is reported for that note and exits `1` at the end; with `--all` the remaining notes are still processed.

## ⚙️ Configuration

Settings come from, lowest to highest precedence: built-in defaults, a TOML file, `FRAMESCRIBE_*` environment variables, command-line flags.

The file is read from `--config`, else `$FRAMESCRIBE_CONFIG`, else `$XDG_CONFIG_HOME/framescribe/config.toml` (default `~/.config/framescribe/config.toml`). Start from [examples/config.example.toml](examples/config.example.toml), which documents every setting.

Environment variables are `FRAMESCRIBE_<KEY>` for top-level keys and `FRAMESCRIBE_<SECTION>_<KEY>` inside a section, for example `FRAMESCRIBE_WHISPER_MODEL=base` or `FRAMESCRIBE_CHUNKING_MAX_MINUTES=8`. Two shortcuts exist for the summarizer: `FRAMESCRIBE_MODEL` and `FRAMESCRIBE_API_KEY`. Lists are comma-separated.

| Section | Controls |
|---|---|
| top level | `notes_dir`, `ledger_path` (default `$XDG_STATE_HOME/framescribe/ledger.db`), `work_dir`, `nice`, `ffmpeg_bin`, `video_extensions` |
| `[whisper]` | model, `device`, `compute_type`, `cpu_threads`, language, beam size, VAD |
| `[frames]` | `scene_threshold`, `min_interval_s`, `max_frames`, `fallback_interval_s` (periodic frames for whiteboard and handwriting lectures; 0 disables), `dedup_hamming` |
| `[ocr]` | on/off, confidence and minimum text length |
| `[vlm]` | `mode` (`off`, `auto`, `all`), model, `keep_alive`, unload behaviour |
| `[ollama]` | `host`, `keep_alive`, `num_ctx`, `think` (default `false`; `"default"` uses the model's own setting), timeout |
| `[llm]` | `provider`, `model`, `base_url`, `api_key`, temperature, `max_tokens` |
| `[chunking]` | `max_minutes`, `max_tokens` |
| `[openwebui]` | `enabled`, `base_url`, `api_key`, `knowledge_id` |
| `[watch]` | `poll_interval_s`, `stable_seconds`, `recursive` |

### Local by default, cloud optionally

The default summarizer is a local Ollama model. To use a hosted model instead, set the provider, a model name, and an API key **in the environment** (not in a file you might commit):

```bash
export FRAMESCRIBE_LLM_PROVIDER=openai        # any OpenAI-compatible /chat/completions server
# or: FRAMESCRIBE_LLM_PROVIDER=anthropic      # the Anthropic Messages API
export FRAMESCRIBE_MODEL=<model-name>
export FRAMESCRIBE_API_KEY=<your-key>
# Compatible servers other than the default host:
export FRAMESCRIBE_LLM_BASE_URL=http://localhost:8000/v1
```

When a cloud provider is selected, transcript text and on-screen text are sent to that provider. Transcription, OCR and the optional vision model always stay local. Keys are never logged or printed (`framescribe config` masks them).

### Optional: Open WebUI Knowledge sync

Off by default. Create a Knowledge base in Open WebUI, create an API key in your account settings, then:

```toml
[openwebui]
enabled = true
base_url = "http://localhost:3000"
knowledge_id = "<knowledge-base-id>"
```

```bash
export FRAMESCRIBE_OPENWEBUI_API_KEY=<your-key>
framescribe process ~/Videos/tutorials --sync    # sync as notes are written
framescribe sync                                  # or push everything pending later
```

Sync is idempotent. The ledger remembers each note's SHA-256 and the uploaded file's id: an unchanged note makes no requests; a changed note removes the old file from the Knowledge base, uploads the new one (waiting for processing and checking for errors) and attaches it. A `400 Duplicate content` answer is treated as already synced.

## 🛰️ Run it in the background

`framescribe watch DIR` polls a folder and waits until each file has stopped growing (`watch.stable_seconds`) before processing it, so half-copied recordings are never touched. Already-processed files are skipped through the ledger.

To run it as a systemd **user** service:

```bash
mkdir -p ~/.config/systemd/user ~/.config/framescribe
cp systemd/user/framescribe-watch.service ~/.config/systemd/user/
$EDITOR ~/.config/systemd/user/framescribe-watch.service   # set the folder to watch
# optional secrets and overrides, kept private:
printf 'FRAMESCRIBE_API_KEY=...\n' > ~/.config/framescribe/env && chmod 600 ~/.config/framescribe/env
systemctl --user daemon-reload
systemctl --user enable --now framescribe-watch.service
journalctl --user -u framescribe-watch -f
```

The unit uses `%h` for your home directory, reads the optional `EnvironmentFile=-%h/.config/framescribe/env`, and sets `Nice=10` (editable). To keep it running when you are logged out: `loginctl enable-linger "$USER"`.

## 🎮 Tips for low-VRAM GPUs (about 4 GB)

- Leave `whisper.device = "cpu"` and `compute_type = "int8"` (the defaults). Speech recognition then never competes with the language model for VRAM. Use `base` instead of `small` if you want it faster.
- Pick a small text model (roughly 3B parameters, 4-bit) and keep `ollama.num_ctx` modest; raise `chunking.max_tokens` only together with `num_ctx`.
- Vision models are the heavy part. Keep `vlm.mode = "off"` for batch runs, or use `auto` so only text-poor frames (diagrams, charts) are captioned. The vision model is unloaded when its stage ends, so the text model can load.
- Set `ollama.keep_alive = "0"` to free the model after every request if other programs need the GPU.
- Lower `frames.max_frames` and raise `frames.min_interval_s` to cut OCR and vision work; set `nice` and `whisper.cpu_threads` to keep the machine responsive.

## 🧩 How it works

Stages run strictly in sequence, per video, each writing a ledger checkpoint:

```mermaid
flowchart LR
    A[audio] --> B[transcript] --> C[frames] --> D[vision] --> E[notes] --> F[owui_sync<br/>optional] --> G[pdf]
```

1. **audio**: `ffmpeg` extracts 16 kHz mono WAV into a scratch directory.
2. **transcript**: faster-whisper produces timestamped segments.
3. **frames**: the `ffmpeg` scene-change filter picks candidates (with a minimum interval); a perceptual difference hash drops near-duplicates; survivors become `assets/<slug>/frame_XXXX.png`.
4. **vision**: OCR on each frame (and optional VLM captions), aligned to transcript segments by timestamp. The result is also saved as `assets/<slug>/metadata.json`.
5. **notes**: chunks are summarized map-reduce style and rendered to Markdown. `framescribe resummarize` re-runs just this stage from `metadata.json`.
6. **owui_sync** (optional): upload to Open WebUI.
7. **pdf**: render and verify `<slug>.pdf`, then remove the note and artifacts as configured.

## 🛠️ Development

```bash
uv venv
uv pip install -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
python3 _tools/links.py          # checks relative links in the Markdown docs
```

The test suite needs none of the optional extras, no `ffmpeg`, no GPU and no network: subprocess calls, speech and OCR engines, Ollama, OpenAI-compatible and Anthropic endpoints, and Open WebUI are all faked (HTTP via `httpx.MockTransport`). One test reads real pixels and is skipped when Pillow is absent. The golden note layout in `tests/golden/` can be regenerated with `UPDATE_GOLDEN=1 pytest tests/test_render.py` after an intentional change.

The repository is also an ICM (Interpretable Context Methodology) workspace: [AGENTS.md](AGENTS.md) and [CONTEXT.md](CONTEXT.md) describe the build pipeline under `stages/`, and [_shared/ground-rules.md](_shared/ground-rules.md) holds the rules for contributors, including the public-repository rules (no personal data, nothing hardware-specific hardcoded).

## 📜 License

MIT, see [LICENSE](LICENSE).
