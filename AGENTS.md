# framescribe

A local-first CLI that turns tutorial and lecture videos into timestamped Markdown study notes (transcript, on-screen text, optional diagram captions), with an optional sync into an Open WebUI Knowledge base.

## Where things live

| Folder | What it holds |
|---|---|
| `stages/` | the build pipeline, in execution order (design, extract, summarize, CLI and sync, verify) |
| `_shared/` | factory: plan, acceptance criteria and ground rules that apply to every stage |
| `_tools/` | scripts the stages call; `links.py` checks every link and input path |
| `src/framescribe/` | the Python package (appears when stage 01 hands over to stage 02) |
| `tests/` | the pytest suite; all external systems are mocked |
| `examples/`, `systemd/` | sample config and the user-level service template (stage 04) |

## Route by what just happened

| If | Go to | Then stop at |
|---|---|---|
| starting or resuming the build | [01_design](stages/01_design/CONTEXT.md) | the stage's `check.md` |
| a stage passed its check | the next numbered stage's `CONTEXT.md` | that stage's `check.md` |
| asked for status | scan `stages/*/output/` and each `check.md` | report what exists |
| unsure what is allowed in this repo | [ground rules](_shared/ground-rules.md) | read, then continue |
| unsure what "done" means | [acceptance criteria](_shared/acceptance-criteria.md) | read, then continue |

## The one rule

Nothing moves to the next stage until the last one's check passes. The repository is public: [ground rules](_shared/ground-rules.md) forbid personal data and hardware-specific values everywhere.
