"""ffmpeg command construction and a thin runner.

Builders return argument lists (never shell strings) so they are trivially testable without
ffmpeg installed. The runner is injectable for the same reason.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from framescribe.errors import ExtractionError, MissingDependencyError

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]

_SHOWINFO_TIME = re.compile(r"pts_time:\s*(-?[0-9]+(?:\.[0-9]+)?)")
_ERROR_TAIL = 600


def run_command(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a command, capturing text output. Raises on non-zero exit or a missing binary."""
    try:
        result = subprocess.run(
            list(cmd), capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
        )
    except FileNotFoundError as exc:
        raise MissingDependencyError(
            f"'{cmd[0]}' was not found; install ffmpeg and make sure it is on PATH"
        ) from exc
    if result.returncode != 0:
        tail = (result.stderr or "").strip()[-_ERROR_TAIL:]
        raise ExtractionError(f"{Path(cmd[0]).name} exited with {result.returncode}: {tail}")
    return result


def build_audio_cmd(ffmpeg: str, video: Path, wav: Path, threads: int = 0) -> list[str]:
    """Extract 16 kHz mono 16-bit PCM WAV (the input format speech models expect)."""
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video)]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"]
    if threads:
        cmd += ["-threads", str(threads)]
    cmd.append(str(wav))
    return cmd


def scene_filter(threshold: float, min_interval_s: float, fallback_interval_s: float = 0.0) -> str:
    """Select the first frame plus scene changes at least ``min_interval_s`` apart.

    A positive ``fallback_interval_s`` also selects a frame once that long has passed since
    the last selected one, so static or slowly changing footage is still sampled.
    """
    gate = f"isnan(prev_selected_t)+gte(t-prev_selected_t,{min_interval_s:g})"
    expr = f"eq(n,0)+gt(scene,{threshold:g})*({gate})"
    if fallback_interval_s > 0:
        expr += f"+gte(t-prev_selected_t,{fallback_interval_s:g})"
    return f"select='{expr}',showinfo"


def build_scene_cmd(
    ffmpeg: str,
    video: Path,
    out_pattern: Path,
    threshold: float,
    min_interval_s: float,
    threads: int = 0,
    fallback_interval_s: float = 0.0,
) -> list[str]:
    """Write scene-change frames as PNGs; ``showinfo`` logs each frame's timestamp to stderr."""
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info", "-y"]
    cmd += [
        "-i",
        str(video),
        "-an",
        "-vf",
        scene_filter(threshold, min_interval_s, fallback_interval_s),
    ]
    cmd += ["-fps_mode", "vfr"]
    if threads:
        cmd += ["-threads", str(threads)]
    cmd.append(str(out_pattern))
    return cmd


def build_probe_cmd(ffprobe: str, video: Path) -> list[str]:
    return [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video),
    ]


def parse_showinfo(stderr: str) -> list[float]:
    """Frame timestamps (seconds) from ``showinfo`` log lines, in output order."""
    times: list[float] = []
    for line in stderr.splitlines():
        if "showinfo" in line:
            match = _SHOWINFO_TIME.search(line)
            if match:
                times.append(max(0.0, float(match.group(1))))
    return times


def parse_duration(stdout: str) -> float | None:
    try:
        value = float(stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None
    return value if value > 0 else None


def probe_duration(ffprobe: str, video: Path, runner: Runner = run_command) -> float | None:
    """Duration in seconds, or None when it cannot be determined."""
    try:
        return parse_duration(runner(build_probe_cmd(ffprobe, video)).stdout)
    except (ExtractionError, MissingDependencyError):
        return None
