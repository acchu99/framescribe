"""Fakes for every external system, so pipeline and CLI tests run offline."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from framescribe.config import Settings
from framescribe.models import Segment
from framescribe.ocr import OcrResult
from framescribe.owui import SyncResult
from framescribe.pipeline import Backends
from framescribe.summarize import MAP_SYSTEM
from framescribe.util import sha256_bytes

SHOWINFO = "".join(
    f"[Parsed_showinfo_1 @ 0x1] n: {i} pts: {i} pts_time:{t} pos: 1\n"
    for i, t in enumerate([0, 6, 12, 30])
)
SEGMENTS = [
    Segment(0, 8, "Welcome to the lesson."),
    Segment(8, 20, "First we install the tools."),
    Segment(28, 40, "Then we run the build."),
]


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio_path: Path) -> list[Segment]:
        assert audio_path.exists(), "audio must be extracted before transcription"
        self.calls += 1
        return list(SEGMENTS)


class FakeLlm:
    """Answers map and reduce prompts; ``fail_reduce`` simulates a crash late in the run."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail_reduce = False

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        if system == MAP_SYSTEM:
            return f"TITLE: Part {self.calls}\n- a key point\n- another point"
        if self.fail_reduce:
            raise RuntimeError("simulated crash during summarization")
        return "SUMMARY:\nA short overview.\nKEY TAKEAWAYS:\n- Install first\n- Then build"


class FakeOcr:
    def __init__(self) -> None:
        self.calls = 0

    def read(self, image_path: Path) -> OcrResult:
        self.calls += 1
        return OcrResult(
            "def build():\n    run('make')\n    return 0" if "0001" in image_path.name else ""
        )


class FakeVlm:
    def __init__(self) -> None:
        self.captioned: list[str] = []
        self.unloaded = 0

    def caption(self, image_path: Path) -> str:
        self.captioned.append(image_path.name)
        return "A diagram"

    def unload(self) -> None:
        self.unloaded += 1


class FakeSync:
    """Stands in for OpenWebUISync; mirrors its replace/skip semantics."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None, str | None, bool]] = []
        self.counter = 0

    def sync(
        self,
        note_path: Path,
        previous_file_id: str | None = None,
        previous_sha256: str | None = None,
        force: bool = False,
    ) -> SyncResult:
        self.calls.append((note_path.name, previous_file_id, previous_sha256, force))
        sha = sha256_bytes(note_path.read_bytes())
        if not force and previous_sha256 == sha:
            return SyncResult("unchanged", previous_file_id, sha)
        self.counter += 1
        return SyncResult(
            "replaced" if previous_file_id else "uploaded", f"file-{self.counter}", sha
        )


class FfmpegFake:
    """Fake command runner: creates the files ffmpeg would, and counts invocations."""

    def __init__(self) -> None:
        self.audio = 0
        self.scene = 0
        self.probe = 0
        self.commands: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        cmd = list(cmd)
        self.commands.append(cmd)
        if cmd[0].endswith("ffprobe"):
            self.probe += 1
            return subprocess.CompletedProcess(cmd, 0, stdout="40.0\n", stderr="")
        if "-vf" in cmd:
            self.scene += 1
            out_dir = Path(cmd[-1]).parent
            for i in range(1, 5):
                (out_dir / f"raw_{i:05d}.png").write_bytes(f"image-{i}".encode())
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=SHOWINFO)
        self.audio += 1
        Path(cmd[-1]).write_bytes(b"RIFF fake wav")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def fake_hasher(path: Path, size: int) -> int:
    return int.from_bytes(hashlib.sha256(path.read_bytes()).digest()[:8], "big")


def make_settings(root: Path, **overrides: object) -> Settings:
    data = {
        "notes_dir": root / "notes",
        "ledger_path": root / "state" / "ledger.db",
        "work_dir": root / "state" / "work",
        # Existing tests exercise the Markdown pipeline; PDF export has its own tests.
        "output": {"pdf": False},
    }
    data.update(overrides)
    return Settings(**data)  # type: ignore[arg-type]


def make_backends(
    ocr: bool = True, vlm: bool = False, sync: bool = False
) -> tuple[Backends, dict[str, object]]:
    parts: dict[str, object] = {
        "transcriber": FakeTranscriber(),
        "llm": FakeLlm(),
        "runner": FfmpegFake(),
        "ocr": FakeOcr() if ocr else None,
        "vlm": FakeVlm() if vlm else None,
        "sync": FakeSync() if sync else None,
    }
    backends = Backends(
        transcriber=parts["transcriber"],  # type: ignore[arg-type]
        llm=parts["llm"],  # type: ignore[arg-type]
        ocr=parts["ocr"],  # type: ignore[arg-type]
        vlm=parts["vlm"],  # type: ignore[arg-type]
        sync=parts["sync"],  # type: ignore[arg-type]
        runner=parts["runner"],  # type: ignore[arg-type]
        hasher=fake_hasher,
        now=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
    )
    return backends, parts


def make_source(root: Path, name: str = "course/Lesson 01.mp4", payload: bytes = b"video") -> Path:
    path = root / "source" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload * 100)
    return path
