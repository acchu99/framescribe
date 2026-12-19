"""SQLite ledger: video fingerprints and per-stage checkpoints.

Each video has one row in ``videos`` and one row per finished stage in ``stages`` holding a
JSON payload (the stage's checkpoint). A run that crashes resumes at the first stage without
a row; a video whose every required stage has a row is skipped without any work.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# "pdf" is informational: it is not required for a video to count as complete.
STAGES = ("audio", "transcript", "frames", "vision", "notes", "owui_sync", "pdf")
CORE_STAGES = ("audio", "transcript", "frames", "vision", "notes")
_SAMPLE = 1 << 20  # bytes hashed from the head, middle and tail of a file

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    root TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    partial_sha256 TEXT NOT NULL,
    slug TEXT NOT NULL,
    note_file TEXT,
    note_sha256 TEXT,
    owui_file_id TEXT,
    owui_note_sha256 TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (root, rel_path)
);
CREATE TABLE IF NOT EXISTS stages (
    video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    data TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (video_id, stage)
);
"""


@dataclass(frozen=True)
class Fingerprint:
    rel_path: str
    size: int
    mtime_ns: int
    partial_sha256: str


def compute_fingerprint(path: Path, root: Path) -> Fingerprint:
    """Fingerprint a file without reading all of it: size plus head, middle and tail blocks."""
    st = path.stat()
    digest = hashlib.sha256(str(st.st_size).encode("ascii"))
    with path.open("rb") as handle:
        for offset in sorted(
            {0, max(0, st.st_size // 2 - _SAMPLE // 2), max(0, st.st_size - _SAMPLE)}
        ):
            handle.seek(offset)
            digest.update(handle.read(_SAMPLE))
    return Fingerprint(
        rel_path=path.relative_to(root).as_posix(),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        partial_sha256=digest.hexdigest(),
    )


@dataclass
class VideoRow:
    id: int
    root: str
    rel_path: str
    size: int
    mtime_ns: int
    partial_sha256: str
    slug: str
    note_file: str | None = None
    note_sha256: str | None = None
    owui_file_id: str | None = None
    owui_note_sha256: str | None = None
    last_error: str | None = None
    stages: set[str] = field(default_factory=set)

    def is_complete(self, with_sync: bool = False) -> bool:
        required = (*CORE_STAGES, "owui_sync") if with_sync else CORE_STAGES
        return all(s in self.stages for s in required)


class Ledger:
    def __init__(self, path: Path | str, readonly: bool = False) -> None:
        self.path = str(path)
        if readonly:
            if self.path == ":memory:" or not Path(self.path).exists():
                self._db = sqlite3.connect(":memory:")
                self._db.executescript(_SCHEMA)
            else:
                self._db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        else:
            if self.path != ":memory:":
                Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_SCHEMA)
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.row_factory = sqlite3.Row

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ videos

    def _row(self, record: sqlite3.Row | None) -> VideoRow | None:
        if record is None:
            return None
        stages = {
            r["stage"]
            for r in self._db.execute("SELECT stage FROM stages WHERE video_id=?", (record["id"],))
        }
        keys = (
            "id root rel_path size mtime_ns partial_sha256 slug note_file note_sha256 "
            "owui_file_id owui_note_sha256 last_error"
        ).split()
        return VideoRow(**{k: record[k] for k in keys}, stages=stages)

    def lookup(self, root: Path | str, rel_path: str) -> VideoRow | None:
        record = self._db.execute(
            "SELECT * FROM videos WHERE root=? AND rel_path=?", (str(root), rel_path)
        ).fetchone()
        return self._row(record)

    def get(self, video_id: int) -> VideoRow | None:
        return self._row(
            self._db.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        )

    def all_videos(self) -> list[VideoRow]:
        records = self._db.execute("SELECT * FROM videos ORDER BY root, rel_path").fetchall()
        return [row for r in records if (row := self._row(r)) is not None]

    def unique_slug(self, base: str, root: Path | str, rel_path: str) -> str:
        """``base`` unless another video already owns it, then a short root-derived suffix."""
        taken = self._db.execute(
            "SELECT 1 FROM videos WHERE slug=? AND NOT (root=? AND rel_path=?)",
            (base, str(root), rel_path),
        ).fetchone()
        if taken is None:
            return base
        return f"{base}-{hashlib.sha256(str(root).encode()).hexdigest()[:6]}"

    def register(self, root: Path | str, fp: Fingerprint, slug: str) -> tuple[VideoRow, bool]:
        """Insert or refresh a video. Returns (row, changed).

        ``changed`` is True for a new video or one whose content differs from the recorded
        fingerprint; its stage checkpoints are cleared (the Open WebUI ids are kept so the
        old upload can be replaced). A touched-but-identical file only updates its mtime.
        """
        existing = self.lookup(root, fp.rel_path)
        with self._db:
            if existing is None:
                slug = self.unique_slug(slug, root, fp.rel_path)
                self._db.execute(
                    "INSERT INTO videos (root, rel_path, size, mtime_ns, partial_sha256, slug)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (str(root), fp.rel_path, fp.size, fp.mtime_ns, fp.partial_sha256, slug),
                )
                changed = True
            else:
                changed = (existing.size, existing.partial_sha256) != (fp.size, fp.partial_sha256)
                if changed:
                    self._db.execute("DELETE FROM stages WHERE video_id=?", (existing.id,))
                self._db.execute(
                    "UPDATE videos SET size=?, mtime_ns=?, partial_sha256=?, last_error=NULL"
                    " WHERE id=?",
                    (fp.size, fp.mtime_ns, fp.partial_sha256, existing.id),
                )
        row = self.lookup(root, fp.rel_path)
        assert row is not None
        return row, changed

    # ------------------------------------------------------------------ stages

    def mark_stage(self, video_id: int, stage: str, data: Any = None) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown stage: {stage}")
        with self._db:
            self._db.execute(
                "INSERT INTO stages (video_id, stage, data) VALUES (?, ?, ?) "
                "ON CONFLICT(video_id, stage) DO UPDATE SET data=excluded.data, "
                "updated_at=CURRENT_TIMESTAMP",
                (video_id, stage, json.dumps(data)),
            )

    def stage_data(self, video_id: int, stage: str) -> Any:
        record = self._db.execute(
            "SELECT data FROM stages WHERE video_id=? AND stage=?", (video_id, stage)
        ).fetchone()
        return None if record is None or record["data"] is None else json.loads(record["data"])

    def clear_stage(self, video_id: int, stage: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM stages WHERE video_id=? AND stage=?", (video_id, stage))

    def reset_stages(self, video_id: int) -> None:
        with self._db:
            self._db.execute("DELETE FROM stages WHERE video_id=?", (video_id,))

    # ------------------------------------------------------------------ results

    def set_note(self, video_id: int, note_file: str, note_sha256: str) -> None:
        with self._db:
            self._db.execute(
                "UPDATE videos SET note_file=?, note_sha256=? WHERE id=?",
                (note_file, note_sha256, video_id),
            )

    def set_owui(self, video_id: int, file_id: str | None, note_sha256: str) -> None:
        with self._db:
            self._db.execute(
                "UPDATE videos SET owui_file_id=?, owui_note_sha256=? WHERE id=?",
                (file_id, note_sha256, video_id),
            )

    def set_error(self, video_id: int, message: str | None) -> None:
        with self._db:
            self._db.execute("UPDATE videos SET last_error=? WHERE id=?", (message, video_id))
