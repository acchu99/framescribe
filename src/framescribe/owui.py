"""Idempotent sync of a note into an Open WebUI Knowledge base.

Flow for a changed note: remove the previously uploaded file from the Knowledge base (if we
have its id), upload the Markdown with synchronous processing, attach it, and report the new
file id and content hash for the ledger. An unchanged note makes no requests at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from framescribe.config import OpenWebUISettings
from framescribe.errors import SyncError
from framescribe.util import sha256_bytes

log = logging.getLogger(__name__)
_BODY_TAIL = 300

Action = Literal["uploaded", "replaced", "unchanged", "duplicate"]


@dataclass(frozen=True)
class SyncResult:
    action: Action
    file_id: str | None
    note_sha256: str


def _is_duplicate(response: httpx.Response) -> bool:
    return response.status_code == 400 and "duplicate content" in response.text.lower()


class OpenWebUISync:
    def __init__(self, settings: OpenWebUISettings, client: httpx.Client | None = None) -> None:
        if not settings.knowledge_id:
            raise SyncError("openwebui.knowledge_id is not set")
        if settings.api_key is None:
            raise SyncError("an Open WebUI API key is required (FRAMESCRIBE_OPENWEBUI_API_KEY)")
        self._base = settings.base_url.rstrip("/")
        self._kid = settings.knowledge_id
        self._headers = {
            "Authorization": f"Bearer {settings.api_key.get_secret_value()}",
            "Accept": "application/json",
        }
        self._client = client or httpx.Client(timeout=settings.timeout_s)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self._base}{path}"
        try:
            return self._client.request(method, url, headers=self._headers, **kwargs)
        except httpx.HTTPError as exc:
            raise SyncError(f"{method} {path} failed: {type(exc).__name__}") from exc

    @staticmethod
    def _fail(what: str, response: httpx.Response) -> SyncError:
        return SyncError(
            f"{what} failed with HTTP {response.status_code}: {response.text[:_BODY_TAIL]}"
        )

    def _remove(self, file_id: str) -> None:
        response = self._request(
            "POST", f"/api/v1/knowledge/{self._kid}/file/remove", json={"file_id": file_id}
        )
        if response.status_code in (400, 404):
            log.info("previous file %s was already absent from the knowledge base", file_id)
        elif response.status_code >= 400:
            raise self._fail("removing the previous file", response)

    def _upload(self, name: str, content: bytes) -> str | None:
        """Upload and wait for processing. Returns the file id, or None on duplicate content."""
        response = self._request(
            "POST",
            "/api/v1/files/",
            params={"process_in_background": "false"},
            files={"file": (name, content, "text/markdown")},
        )
        if _is_duplicate(response):
            return None
        if response.status_code >= 400:
            raise self._fail("upload", response)
        try:
            data = response.json()
        except ValueError as exc:
            raise SyncError("upload returned a non-JSON response") from exc
        info = data.get("data") or {}
        if info.get("error") or str(info.get("status", "")).lower() in {"failed", "error"}:
            raise SyncError(f"Open WebUI could not process the file: {info.get('error') or info}")
        file_id = data.get("id")
        if not file_id:
            raise SyncError("upload response had no file id")
        return str(file_id)

    def _attach(self, file_id: str) -> bool:
        """Attach to the knowledge base. Returns False when it is a duplicate."""
        response = self._request(
            "POST", f"/api/v1/knowledge/{self._kid}/file/add", json={"file_id": file_id}
        )
        if _is_duplicate(response):
            return False
        if response.status_code >= 400:
            raise self._fail("adding the file to the knowledge base", response)
        return True

    def sync(
        self,
        note_path: Path,
        previous_file_id: str | None = None,
        previous_sha256: str | None = None,
        force: bool = False,
    ) -> SyncResult:
        content = note_path.read_bytes()
        sha = sha256_bytes(content)
        if not force and previous_sha256 == sha:
            return SyncResult("unchanged", previous_file_id, sha)
        if previous_file_id:
            self._remove(previous_file_id)
        file_id = self._upload(note_path.name, content)
        if file_id is None:
            log.info("%s: Open WebUI already holds identical content", note_path.name)
            return SyncResult("duplicate", None, sha)
        if not self._attach(file_id):
            log.info("%s: knowledge base already holds identical content", note_path.name)
            return SyncResult("duplicate", file_id, sha)
        return SyncResult("replaced" if previous_file_id else "uploaded", file_id, sha)
