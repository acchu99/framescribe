# Extraction summary (M2)

What stage 02 delivered. Design intent lives in [the design summary](../../01_design/output/design.md).

## Modules (`src/framescribe/`)

| Module | Job |
|---|---|
| `models.py` | `Segment`, `Frame`, `FrameContext`, `Chunk`; `format_timestamp` (`MM:SS`) |
| `errors.py` | exception types; `import_optional` names the extra to install |
| `ffmpeg.py` | argv builders for audio (16 kHz mono WAV), scene-change frames (`select` plus `showinfo`) and duration probe; `showinfo` and duration parsers; injectable runner |
| `transcribe.py` | `Transcriber` protocol, lazy faster-whisper adapter (device, compute type, threads, model from settings), `parse_segments` |
| `frames.py` | pure-Python dHash, Hamming distance, minimum-interval selection, dedup against the last kept frame, even capping, `KeyframeExtractor` |
| `ocr.py` | `OcrEngine` protocol, lazy rapidocr adapter, reading-order line grouping with a confidence filter |
| `vlm.py` | `should_caption` (`off`, `auto`, `all`), Ollama `/api/generate` captioner with explicit unload |
| `align.py`, `vision.py` | timestamp-to-segment alignment; the OCR plus optional VLM stage |

## Tests (`tests/`)

`test_ffmpeg.py`, `test_transcribe.py`, `test_frames.py`, `test_vision.py`. `ffmpeg`, faster-whisper, rapidocr and Ollama are faked; the suite needs none of them. The one test that reads real pixels is skipped when Pillow is absent.
