"""PDF export and cleanup of per-video artifacts.

After a note is written, ``finalize_outputs`` renders a Letter-size PDF (Markdown to HTML with
``markdown``, HTML to PDF with WeasyPrint, slide images embedded) and verifies it. Only then,
and only as configured under ``[output]``, are the Markdown note and the per-video artifacts
removed from the notes folder. Any failure keeps the note and every artifact.

Before artifacts are removed, ``metadata.json`` and the slide images are copied to
``Settings.archive_dir`` (outside the notes folder), so ``framescribe resummarize`` keeps
working for a video whose notes folder holds nothing but its PDF.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from framescribe.config import Settings
from framescribe.errors import FramescribeError, MissingDependencyError
from framescribe.metadata import ASSETS_DIR, METADATA_NAME, is_valid_slug

log = logging.getLogger(__name__)

# (markdown text, directory that ``./assets/...`` links resolve against, PDF file to write)
PdfRenderer = Callable[[str, Path, Path], None]

_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)

CSS = """
@page { size: Letter; margin: 0.8in 0.75in; @bottom-center {
  content: counter(page) " / " counter(pages); font-size: 8pt; color: #777; } }
body { font-family: "DejaVu Sans", "Helvetica Neue", Arial, sans-serif; font-size: 10pt;
  line-height: 1.5; color: #1d1d1f; }
h1 { font-size: 22pt; margin: 0 0 0.4em; padding-bottom: 0.2em; border-bottom: 2px solid #3b6fb6; }
h2 { font-size: 15pt; margin: 1.4em 0 0.5em; color: #3b6fb6; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 1.1em 0 0.4em; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
img { display: block; max-width: 100%; max-height: 6.2in; margin: 0.5em auto;
  border: 1px solid #ddd; break-inside: avoid; }
pre { background: #f5f6f8; border: 1px solid #e1e4e8; border-radius: 4px; padding: 8px 10px;
  font-size: 8.5pt; line-height: 1.35; white-space: pre-wrap; overflow-wrap: anywhere; }
code { font-family: "DejaVu Sans Mono", Menlo, Consolas, monospace; font-size: 0.9em; }
"""


class PdfExportError(FramescribeError):
    """The PDF could not be produced or failed verification."""


def verify_pdf(path: Path) -> None:
    """Raise ``PdfExportError`` unless ``path`` is a non-empty file starting with ``%PDF-``."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(5)
    except OSError as exc:
        raise PdfExportError(f"PDF not readable: {exc}") from exc
    if size == 0:
        raise PdfExportError(f"PDF is empty: {path}")
    if head != b"%PDF-":
        raise PdfExportError(f"not a PDF (bad header): {path}")


_UNSAFE_TAG = re.compile(
    r"</?(?:script|style|link|iframe|object|embed|base|meta|svg)\b[^>]*>", re.IGNORECASE
)
_IMG_SRC = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]*)(")', re.IGNORECASE)


def _safe_src(match: re.Match[str]) -> str:
    """Only relative image paths inside the notes folder may be loaded (no URLs, no ``..``)."""
    src = match.group(2)
    ok = not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:|^[/\\~]", src) and ".." not in src.split("/")
    return match.group(0) if ok else f"{match.group(1)}{match.group(3)}"


def markdown_to_html(text: str) -> str:
    """Complete HTML document for the note (frontmatter dropped, unsafe tags and URLs removed)."""
    try:
        import markdown
    except ImportError as exc:
        raise MissingDependencyError(
            "PDF export needs the 'markdown' package: pip install markdown"
        ) from exc
    source = _FRONTMATTER.sub("", text, count=1)
    body = markdown.markdown(source, extensions=["fenced_code", "tables"])
    body = _IMG_SRC.sub(_safe_src, _UNSAFE_TAG.sub("", body))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


def render_pdf(text: str, base_dir: Path, out_path: Path) -> None:
    """Default renderer: WeasyPrint. Image paths resolve against ``base_dir``."""
    try:
        import weasyprint
    except (ImportError, OSError) as exc:  # OSError: native pango/glib libraries missing
        raise MissingDependencyError(
            f"PDF export needs WeasyPrint and its system libraries (pango): {exc}"
        ) from exc
    html = markdown_to_html(text)
    base_url = base_dir.resolve().as_uri() + "/"
    weasyprint.HTML(string=html, base_url=base_url).write_pdf(str(out_path))


def export_pdf(
    text: str, base_dir: Path, pdf_path: Path, renderer: PdfRenderer | None = None
) -> Path:
    """Render to a temp file, verify it, then move it into place (an old PDF survives a failure)."""
    render = renderer or render_pdf
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=pdf_path.parent, prefix=f".{pdf_path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        try:
            render(text, base_dir, tmp)
        except PdfExportError:
            raise
        except Exception as exc:
            raise PdfExportError(f"{type(exc).__name__}: {exc}") from exc
        verify_pdf(tmp)
        os.replace(tmp, pdf_path)
    finally:
        tmp.unlink(missing_ok=True)
    return pdf_path


# --------------------------------------------------------------------------- artifacts


def _video_assets(notes_dir: Path, slug: str) -> Path:
    if not is_valid_slug(slug):
        raise ValueError(f"refusing to touch artifacts for invalid slug {slug!r}")
    return notes_dir / ASSETS_DIR / slug


def archive_artifacts(settings: Settings, slug: str, notes_dir: Path) -> Path:
    """Copy ``assets/<slug>/`` (metadata.json and frames) into the private archive."""
    src = _video_assets(notes_dir, slug)
    dest = _video_assets(settings.archive_dir, slug)
    if not (src / METADATA_NAME).is_file():
        raise FileNotFoundError(f"{src / METADATA_NAME} is missing")
    staging = Path(tempfile.mkdtemp(dir=_ensure(dest.parent), prefix=f".{slug}."))
    try:
        shutil.copytree(src, staging / slug)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(staging / slug, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest


def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def remove_artifacts(notes_dir: Path, slug: str, keep_images: bool = False) -> None:
    """Delete this video's slide images, assets folder, metadata and leftover temp files.

    Only paths named after ``slug`` are touched; other videos' files are never listed or removed.
    ``keep_images`` removes just metadata.json (the Markdown note still links the images).
    """
    assets = _video_assets(notes_dir, slug)
    if keep_images:
        (assets / METADATA_NAME).unlink(missing_ok=True)
    else:
        shutil.rmtree(assets, ignore_errors=True)
        parent = assets.parent
        try:
            parent.rmdir()  # only succeeds when no other video still has assets
        except OSError:
            pass
    for leftover in (
        *notes_dir.glob(f".{slug}.md.*.tmp"),
        *notes_dir.glob(f".{slug}.pdf.*.tmp"),
    ):
        leftover.unlink(missing_ok=True)


@dataclass
class FinalizeResult:
    pdf_path: Path | None = None
    markdown_removed: bool = False
    artifacts_removed: bool = False
    error: str | None = None


def finalize_outputs(
    settings: Settings,
    slug: str,
    md_path: Path,
    text: str,
    assets_root: Path,
    own_artifacts: bool = True,
    renderer: PdfRenderer | None = None,
) -> FinalizeResult:
    """Export the PDF and clean up as configured. Never raises; failure keeps everything.

    ``assets_root`` is the folder holding ``assets/<slug>/`` (the notes folder, or the archive
    when re-summarizing a video whose artifacts were already removed). ``own_artifacts`` is
    False for a folder that is not this installation's notes folder: nothing there is deleted
    except the Markdown note we just wrote.
    """
    out = settings.output
    result = FinalizeResult()
    if not out.pdf:
        return result
    notes_dir = md_path.parent
    try:
        result.pdf_path = export_pdf(text, assets_root, notes_dir / f"{slug}.pdf", renderer)
    except Exception as exc:
        result.error = str(exc)
        log.warning(
            "PDF export failed for %s (%s); keeping the Markdown note and all artifacts",
            slug,
            exc,
        )
        return result
    cleanup_artifacts = own_artifacts and not out.keep_artifacts
    archived = False
    if cleanup_artifacts and assets_root.resolve() == notes_dir.resolve():
        try:
            archive_artifacts(settings, slug, notes_dir)
            archived = True
        except Exception as exc:
            log.warning("could not archive metadata for %s (%s); keeping artifacts", slug, exc)
    elif cleanup_artifacts:
        archived = True  # the artifacts already live in the archive; nothing to remove here
    if not out.keep_markdown:
        try:
            md_path.unlink(missing_ok=True)
            result.markdown_removed = True
        except OSError as exc:
            log.warning("could not remove %s: %s", md_path, exc)
    if cleanup_artifacts and archived and assets_root.resolve() == notes_dir.resolve():
        try:
            remove_artifacts(notes_dir, slug, keep_images=out.keep_markdown)
            result.artifacts_removed = True
        except Exception as exc:
            log.warning("could not remove artifacts for %s: %s", slug, exc)
    return result
