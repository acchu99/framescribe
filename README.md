# framescribe

Turn tutorial and lecture videos into timestamped Markdown study notes, entirely on your own machine.

framescribe transcribes the audio, picks out keyframes, reads on-screen text with OCR, optionally captions diagrams with a local vision model, summarizes everything in chunks, and writes one Markdown note per video with relative links to the keyframe images. Notes can optionally be synced to an Open WebUI Knowledge base.

**Status:** under construction. The repository currently holds the planning workspace; the package lands milestone by milestone.

## Repository layout

This repository is organized as an ICM (Interpretable Context Methodology) workspace: folders are the architecture and every stage has a contract. Start at [AGENTS.md](AGENTS.md), then [CONTEXT.md](CONTEXT.md).

## License

MIT, see [LICENSE](LICENSE).
