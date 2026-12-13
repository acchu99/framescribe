"""Small helpers: slugs, hashing, atomic writes."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import unicodedata
from pathlib import Path, PurePath


def slugify(rel_path: str | PurePath) -> str:
    """Stable file-name-safe slug from a relative path without its extension.

    ``course/Lesson 01.mp4`` becomes ``course-lesson-01``.
    """
    p = PurePath(rel_path)
    stem = "/".join([*p.parts[:-1], p.stem])
    text = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "video"


def title_from_slug(slug: str) -> str:
    return " ".join(w.capitalize() if w.islower() else w for w in slug.split("-") if w)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, then rename into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def title_from_stem(stem: str) -> str:
    """Human title from a file stem: ``lesson_01-intro`` becomes ``Lesson 01 Intro``."""
    words = re.sub(r"[_\-.\s]+", " ", stem).strip().split()
    return " ".join(w if any(c.isupper() for c in w) else w.capitalize() for w in words) or stem
