from __future__ import annotations

import os
from pathlib import Path

from fakes import make_settings
from framescribe.watcher import Watcher


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def setup(tmp_path: Path, stable: float = 10.0, **watch: object):  # type: ignore[no-untyped-def]
    root = tmp_path / "incoming"
    root.mkdir(parents=True)
    settings = make_settings(
        tmp_path, watch={"stable_seconds": stable, "poll_interval_s": 2, **watch}
    )
    clock = Clock()
    seen: list[Path] = []
    watcher = Watcher(root, settings, seen.append, clock=clock, sleep=clock.sleep)
    return root, clock, seen, watcher


def test_waits_for_size_stability_before_handing_over(tmp_path: Path) -> None:
    root, clock, seen, watcher = setup(tmp_path, stable=10)
    video = root / "talk.mp4"
    video.write_bytes(b"a" * 100)

    assert watcher.tick() == [] and watcher.pending == 1  # first sighting
    clock.now += 9
    assert watcher.tick() == []  # stable for 9s: not yet

    video.write_bytes(b"a" * 200)  # still being copied: the size changed
    clock.now += 2
    assert watcher.tick() == [] and not seen  # clock restarts

    clock.now += 9
    assert watcher.tick() == []  # 9s since the change
    clock.now += 1
    assert watcher.tick() == [video] and seen == [video]
    assert watcher.pending == 0


def test_mtime_change_alone_also_resets_the_clock(tmp_path: Path) -> None:
    root, clock, seen, watcher = setup(tmp_path, stable=10)
    video = root / "talk.mp4"
    video.write_bytes(b"x" * 10)
    watcher.tick()
    clock.now += 8
    stat = video.stat()
    os.utime(video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    clock.now += 4
    assert watcher.tick() == []  # 12s since first sight but the file was touched at ~8s
    clock.now += 10
    assert watcher.tick() == [video]


def test_each_file_is_handed_over_once_until_it_changes(tmp_path: Path) -> None:
    root, clock, seen, watcher = setup(tmp_path, stable=5)
    video = root / "a.mp4"
    video.write_bytes(b"1")
    watcher.tick()
    clock.now += 5
    assert watcher.tick() == [video]
    for _ in range(3):
        clock.now += 100
        assert watcher.tick() == []
    assert seen == [video]

    video.write_bytes(b"22")  # re-recorded
    watcher.tick()
    clock.now += 5
    assert watcher.tick() == [video] and len(seen) == 2


def test_zero_stability_hands_over_immediately(tmp_path: Path) -> None:
    root, _clock, seen, watcher = setup(tmp_path, stable=0)
    (root / "a.mp4").write_bytes(b"1")
    assert watcher.tick() == [root / "a.mp4"] and len(seen) == 1


def test_ignores_non_videos_hidden_and_respects_recursion(tmp_path: Path) -> None:
    root, _clock, seen, watcher = setup(tmp_path, stable=0)
    (root / "notes.txt").write_text("x")
    (root / ".hidden.mp4").write_bytes(b"x")
    (root / ".trash").mkdir()
    (root / ".trash" / "old.mp4").write_bytes(b"x")
    (root / "movie.mp4.part").write_bytes(b"x")
    (root / "week1").mkdir()
    (root / "week1" / "ok.MKV").write_bytes(b"x")
    watcher.tick()
    assert seen == [root / "week1" / "ok.MKV"]

    root2, _c, seen2, flat = setup(tmp_path / "flat", stable=0, recursive=False)
    (root2 / "sub").mkdir()
    (root2 / "sub" / "deep.mp4").write_bytes(b"x")
    (root2 / "top.mp4").write_bytes(b"x")
    flat.tick()
    assert seen2 == [root2 / "top.mp4"]


def test_vanished_file_is_forgotten_and_handler_errors_do_not_stop_the_watcher(
    tmp_path: Path,
) -> None:
    root, clock, _seen, _w = setup(tmp_path, stable=5)
    video = root / "gone.mp4"
    video.write_bytes(b"x")
    calls: list[Path] = []

    def explode(path: Path) -> None:
        calls.append(path)
        raise RuntimeError("handler failed")

    watcher = Watcher(
        root,
        make_settings(tmp_path, watch={"stable_seconds": 5}),
        explode,
        clock=clock,
        sleep=clock.sleep,
    )
    watcher.tick()
    video.unlink()
    watcher.tick()
    assert watcher.pending == 0

    video.write_bytes(b"y")
    watcher.tick()
    clock.now += 5
    assert watcher.tick() == [video] and calls == [video]
    clock.now += 50
    assert watcher.tick() == []  # failed files are not retried in a tight loop


def test_run_until_idle_polls_with_injected_sleep(tmp_path: Path) -> None:
    root, clock, seen, watcher = setup(tmp_path, stable=6)
    (root / "a.mp4").write_bytes(b"x")
    watcher.run(until_idle=True)
    assert seen == [root / "a.mp4"]
    assert clock.slept == [2.0, 2.0, 2.0]  # sightings at 0, 2, 4 and ready at 6


def test_run_max_ticks(tmp_path: Path) -> None:
    _root, clock, _seen, watcher = setup(tmp_path)
    watcher.run(max_ticks=3)
    assert len(clock.slept) == 2
