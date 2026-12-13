from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from framescribe import ffmpeg
from framescribe.errors import ExtractionError, MissingDependencyError

SHOWINFO = """\
[Parsed_showinfo_1 @ 0x1] config in time_base: 1/1000, frame_rate: 25/1
[Parsed_showinfo_1 @ 0x1] n:   0 pts:      0 pts_time:0       pos:       48 fmt:yuv420p
[Parsed_showinfo_1 @ 0x1] n:   1 pts:  12480 pts_time:12.48   pos:   123456 fmt:yuv420p
[Parsed_showinfo_1 @ 0x1] n:   2 pts: 301000 pts_time:301     pos:   223456 fmt:yuv420p
frame=    3 fps=0.0 q=-0.0 Lsize=N/A time=00:05:01.00
"""


def test_audio_command_is_16k_mono_wav() -> None:
    cmd = ffmpeg.build_audio_cmd("ffmpeg", Path("in.mp4"), Path("out.wav"))
    assert cmd[0] == "ffmpeg"
    assert "-nostdin" in cmd
    assert cmd[cmd.index("-i") + 1] == "in.mp4"
    assert cmd[cmd.index("-ar") + 1] == "16000"
    assert cmd[cmd.index("-ac") + 1] == "1"
    assert "-vn" in cmd
    assert "-threads" not in cmd
    assert cmd[-1] == "out.wav"


def test_audio_command_threads_and_custom_binary() -> None:
    cmd = ffmpeg.build_audio_cmd("/opt/ff/ffmpeg", Path("a b.mkv"), Path("o.wav"), threads=2)
    assert cmd[0] == "/opt/ff/ffmpeg"
    assert cmd[cmd.index("-threads") + 1] == "2"
    assert "a b.mkv" in cmd  # one argv entry, never shell-joined


def test_scene_filter_uses_threshold_and_min_interval() -> None:
    f = ffmpeg.scene_filter(0.3, 5.0)
    assert "gt(scene,0.3)" in f
    assert "gte(t-prev_selected_t,5)" in f
    assert "isnan(prev_selected_t)" in f
    assert f.endswith(",showinfo")


def test_scene_filter_fallback_only_when_enabled() -> None:
    off = ffmpeg.scene_filter(0.05, 5.0)
    assert off == ffmpeg.scene_filter(0.05, 5.0, 0.0)
    assert off.count("gte(t-prev_selected_t") == 1  # only the min-interval gate
    on = ffmpeg.scene_filter(0.05, 5.0, 60.0)
    assert on.count("gte(t-prev_selected_t") == 2
    assert "+gte(t-prev_selected_t,60)" in on
    # the fallback term sits outside the scene*gate product, so it needs no scene change
    assert "gt(scene,0.05)*(isnan(prev_selected_t)+gte(t-prev_selected_t,5))+gte" in on
    assert on.endswith(",showinfo")


def test_scene_command_passes_fallback() -> None:
    cmd = ffmpeg.build_scene_cmd("ffmpeg", Path("v.mp4"), Path("r_%05d.png"), 0.05, 5, 0, 30.0)
    assert cmd[cmd.index("-vf") + 1] == ffmpeg.scene_filter(0.05, 5, 30.0)


def test_scene_command_shape() -> None:
    cmd = ffmpeg.build_scene_cmd("ffmpeg", Path("v.mp4"), Path("tmp/raw_%05d.png"), 0.4, 7, 3)
    assert cmd[cmd.index("-vf") + 1] == ffmpeg.scene_filter(0.4, 7)
    assert cmd[cmd.index("-fps_mode") + 1] == "vfr"
    assert cmd[cmd.index("-loglevel") + 1] == "info"  # showinfo only logs at info level
    assert cmd[cmd.index("-threads") + 1] == "3"
    assert cmd[-1] == "tmp/raw_%05d.png"


def test_probe_command() -> None:
    cmd = ffmpeg.build_probe_cmd("ffprobe", Path("v.mp4"))
    assert cmd[0] == "ffprobe"
    assert "format=duration" in cmd
    assert cmd[-1] == "v.mp4"


def test_parse_showinfo_timestamps() -> None:
    assert ffmpeg.parse_showinfo(SHOWINFO) == [0.0, 12.48, 301.0]
    assert ffmpeg.parse_showinfo("nothing relevant\n") == []


def test_parse_duration() -> None:
    assert ffmpeg.parse_duration("3601.52\n") == 3601.52
    assert ffmpeg.parse_duration("N/A\n") is None
    assert ffmpeg.parse_duration("") is None


def test_probe_duration_uses_injected_runner_and_swallows_failures() -> None:
    ok = subprocess.CompletedProcess([], 0, stdout="42.5\n", stderr="")
    assert ffmpeg.probe_duration("ffprobe", Path("v.mp4"), runner=lambda cmd: ok) == 42.5

    def boom(cmd: object) -> subprocess.CompletedProcess[str]:
        raise ExtractionError("nope")

    assert ffmpeg.probe_duration("ffprobe", Path("v.mp4"), runner=boom) is None


def test_run_command_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(MissingDependencyError, match="install ffmpeg"):
        ffmpeg.run_command(["ffmpeg", "-version"])


def test_run_command_nonzero_exit_reports_stderr_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="x" * 2000 + "bad codec")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: failed)
    with pytest.raises(ExtractionError, match="bad codec") as info:
        ffmpeg.run_command(["ffmpeg", "-i", "v.mp4"])
    assert len(str(info.value)) < 800


def test_run_command_success(monkeypatch: pytest.MonkeyPatch) -> None:
    done = subprocess.CompletedProcess([], 0, stdout="ok", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    assert ffmpeg.run_command(["ffmpeg"]).stdout == "ok"
