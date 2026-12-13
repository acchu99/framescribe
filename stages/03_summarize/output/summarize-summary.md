# Summarization summary (M3)

What stage 03 delivered. Inputs come from [the extraction summary](../../02_extract/output/extract-summary.md).

## Modules (`src/framescribe/`)

| Module | Job |
|---|---|
| `chunker.py` | greedy chunking at segment boundaries, bounded by `chunking.max_minutes` and `chunking.max_tokens` (token estimate from `chars_per_token`); frames travel with their aligned segment |
| `llm.py` | `LlmClient` protocol; `OllamaClient` (`/api/chat`, `keep_alive`, `num_ctx`), `OpenAIClient` (`/chat/completions`, also local compatible servers), `AnthropicClient` (`/v1/messages`, top-level `system`); keys sent as headers only and never put in errors |
| `summarize.py` | map step per chunk (`TITLE:` plus bullets), reduce step (`SUMMARY:` and `KEY TAKEAWAYS:`) with tolerant parsing and a token-trimmed reduce input |
| `render.py` | deterministic Markdown: frontmatter, Executive Summary, `[MM:SS]` Timeline, Key Takeaways, Code and Slides blocks with `./assets/<slug>/frame_XXXX.png` links |
| `owui.py` | Open WebUI Knowledge sync: unchanged-skip, remove old id, upload with `process_in_background=false`, attach, duplicate and processing-error handling |
| `util.py` | slugs, hashing, atomic writes |

## Tests (`tests/`)

`test_chunker.py`, `test_llm.py`, `test_summarize.py`, `test_render.py` (golden snapshot in `tests/golden/sample_note.md.golden`; regenerate with `UPDATE_GOLDEN=1`), `test_owui.py`. All HTTP goes through `httpx.MockTransport`.
