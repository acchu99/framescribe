"""Directory watcher that waits for files to stop growing before handing them over.

Polling (not inotify) keeps it portable and makes the debounce explicit: a file is ready once
its size and mtime have been unchanged for ``stable_seconds``. Time and sleeping are injected
so tests need no real waiting.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from framescribe.config import Settings

log = logging.getLogger(__name__)


@dataclass
class _Observation:
    size: int
    mtime_ns: int
    since: float


class Watcher:
    def __init__(
        self,
        root: Path,
        settings: Settings,
        on_ready: Callable[[Path], None],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.root = root
        self._settings = settings
        self._on_ready = on_ready
        self._clock = clock
        self._sleep = sleep
        self._seen: dict[Path, _Observation] = {}
        self._handled: dict[Path, tuple[int, int]] = {}

    @property
    def pending(self) -> int:
        """Files seen but not yet stable."""
        return len(self._seen)

    def _scan(self) -> list[Path]:
        pattern = "**/*" if self._settings.watch.recursive else "*"
        return sorted(
            p
            for p in self.root.glob(pattern)
            if p.is_file()
            and self._settings.is_video(p)
            and not any(part.startswith(".") for part in p.relative_to(self.root).parts)
        )

    def tick(self) -> list[Path]:
        """One scan. Returns the files handed to ``on_ready`` during this tick."""
        now = self._clock()
        stable = self._settings.watch.stable_seconds
        ready: list[Path] = []
        present = set()
        for path in self._scan():
            try:
                st = path.stat()
            except OSError:
                continue  # vanished between scan and stat
            present.add(path)
            key = (st.st_size, st.st_mtime_ns)
            if self._handled.get(path) == key:
                continue
            obs = self._seen.get(path)
            if obs is None or (obs.size, obs.mtime_ns) != key:
                obs = self._seen[path] = _Observation(st.st_size, st.st_mtime_ns, now)
            if now - obs.since >= stable:
                ready.append(path)
        for gone in set(self._seen) - present:
            del self._seen[gone]
        handled: list[Path] = []
        for path in ready:
            st = path.stat()
            self._handled[path] = (st.st_size, st.st_mtime_ns)
            del self._seen[path]
            try:
                self._on_ready(path)
            except Exception:
                log.exception("handling %s failed; it will be retried only if it changes", path)
            handled.append(path)
        return handled

    def run(self, until_idle: bool = False, max_ticks: int | None = None) -> None:
        """Poll forever, or until no unstable files remain (``until_idle``) or ``max_ticks``."""
        ticks = 0
        while True:
            self.tick()
            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                return
            if until_idle and not self._seen:
                return
            self._sleep(self._settings.watch.poll_interval_s)
