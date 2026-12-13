"""Exception types and the lazy optional-import helper."""

from __future__ import annotations

import importlib
from types import ModuleType


class FramescribeError(Exception):
    """Base class for errors raised by framescribe."""


class MissingDependencyError(FramescribeError):
    """An optional dependency (extra) or system binary is not installed."""


class ExtractionError(FramescribeError):
    """Audio, frame, OCR or vision extraction failed."""


class LlmError(FramescribeError):
    """A summarization provider request failed."""


class SyncError(FramescribeError):
    """Open WebUI sync failed."""


class MetadataError(FramescribeError):
    """A metadata.json file is missing, malformed or uses an unsupported schema version."""


def import_optional(module: str, extra: str) -> ModuleType:
    """Import ``module`` or explain which extra provides it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingDependencyError(
            f"'{module}' is not installed; install it with: pip install 'framescribe[{extra}]'"
        ) from exc
