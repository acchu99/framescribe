# Ground rules

Apply to every stage and every commit. This repository is public.

## Public repo, no personal data, no hardcoded hardware

- No personal names, usernames, handles or emails anywhere: code, docs, tests, comments, package metadata, commit messages. Author metadata is "framescribe contributors" with no email. Clone URLs are generic (`https://github.com/<owner>/framescribe.git`).
- No absolute or home-directory paths, no machine, host or network names. Defaults use `~` and XDG locations (`XDG_CONFIG_HOME`, `XDG_STATE_HOME`).
- No named laptop, GPU or rig specifications. Say "a low-VRAM GPU (about 4 GB)" instead.
- No tool, agent or bot names in repository content.
- Nothing hardware-specific is hardcoded. Threads, device, compute type, model names, chunk sizes, frame thresholds, keep-alive, nice level, provider, endpoints and API keys come from `config.toml` or `FRAMESCRIBE_*` environment variables, with neutral defaults.
- API keys are read only from the environment or config, wrapped so they never appear in logs or `repr`.

## Behaviour rules

- 100% local by default (Ollama and faster-whisper on CPU with int8). Cloud LLM providers and Open WebUI sync are optional and off by default.
- Source video folders are read-only. All writes go to the notes folder, the ledger, or the work directory.
- Stages run strictly one at a time so a small GPU never holds two models.
- Heavy ML dependencies are optional extras imported lazily; the core and the unit tests must work without them and without `ffmpeg`.

## Process rules

- Work on `main`, one commit per milestone, no history rewrites.
- Every commit leaves the tree passing `pytest -q`, `ruff check .`, `ruff format --check .` and `python3 _tools/links.py`, and passing the public-repo audit: a `git grep` over tracked and staged files for the maintainer's private deny-list of names, handles, hosts, paths and hardware models, which must print nothing. The deny-list itself is not stored in the repository.
- Do not weaken a check to make it pass; fix the cause.
