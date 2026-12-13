"""The ICM link checker must fail on broken links and pass on healthy trees."""

import subprocess
import sys
from pathlib import Path

LINKS = Path(__file__).resolve().parents[1] / "_tools" / "links.py"


def run_links(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(LINKS), str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_passes_on_resolving_links(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nSee [b](b.md).\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# B\n", encoding="utf-8")
    result = run_links(tmp_path)
    assert result.returncode == 0, result.stdout


def test_fails_on_broken_link(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nSee [gone](missing.md).\n", encoding="utf-8")
    result = run_links(tmp_path)
    assert result.returncode == 1
    assert "missing.md" in result.stdout
