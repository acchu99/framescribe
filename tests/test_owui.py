from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from framescribe.config import OpenWebUISettings
from framescribe.errors import SyncError
from framescribe.owui import OpenWebUISync
from framescribe.util import sha256_bytes

KID = "kb-123"


class FakeServer:
    """Minimal Open WebUI stand-in that records requests and can be told to misbehave."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.next_id = 1
        self.remove_response: httpx.Response | None = None
        self.upload_response: httpx.Response | None = None
        self.add_response: httpx.Response | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/file/remove"):
            return self.remove_response or httpx.Response(200, json={"id": KID})
        if path == "/api/v1/files/":
            if self.upload_response is not None:
                return self.upload_response
            file_id = f"file-{self.next_id}"
            self.next_id += 1
            return httpx.Response(
                200, json={"id": file_id, "data": {"status": "completed"}, "filename": "x.md"}
            )
        if path.endswith("/file/add"):
            return self.add_response or httpx.Response(200, json={"id": KID})
        return httpx.Response(404)

    @property
    def calls(self) -> list[str]:
        return [f"{r.method} {r.url.path}" for r in self.requests]


def make_sync(server: FakeServer, **overrides: object) -> OpenWebUISync:
    settings = OpenWebUISettings(
        enabled=True,
        base_url="http://owui.test/",
        api_key=SecretStr("owui-secret-key"),
        knowledge_id=KID,
        **overrides,  # type: ignore[arg-type]
    )
    client = httpx.Client(transport=httpx.MockTransport(server.handler))
    return OpenWebUISync(settings, client)


@pytest.fixture
def note(tmp_path: Path) -> Path:
    path = tmp_path / "lesson.md"
    path.write_text("# Lesson\n\nBody\n", encoding="utf-8")
    return path


def test_first_upload_uploads_then_attaches(note: Path) -> None:
    server = FakeServer()
    result = make_sync(server).sync(note)
    assert result.action == "uploaded" and result.file_id == "file-1"
    assert result.note_sha256 == sha256_bytes(note.read_bytes())
    assert server.calls == [
        "POST /api/v1/files/",
        f"POST /api/v1/knowledge/{KID}/file/add",
    ]
    upload = server.requests[0]
    assert upload.url.params["process_in_background"] == "false"
    assert upload.headers["authorization"] == "Bearer owui-secret-key"
    assert upload.headers["content-type"].startswith("multipart/form-data")
    assert b'filename="lesson.md"' in upload.content and b"# Lesson" in upload.content
    assert json.loads(server.requests[1].content) == {"file_id": "file-1"}


def test_changed_note_removes_old_file_then_adds_new(note: Path) -> None:
    server = FakeServer()
    result = make_sync(server).sync(note, previous_file_id="old-9", previous_sha256="stale-hash")
    assert result.action == "replaced" and result.file_id == "file-1"
    assert server.calls == [
        f"POST /api/v1/knowledge/{KID}/file/remove",
        "POST /api/v1/files/",
        f"POST /api/v1/knowledge/{KID}/file/add",
    ]
    assert json.loads(server.requests[0].content) == {"file_id": "old-9"}


def test_unchanged_note_makes_no_requests(note: Path) -> None:
    server = FakeServer()
    sha = sha256_bytes(note.read_bytes())
    result = make_sync(server).sync(note, previous_file_id="old-9", previous_sha256=sha)
    assert result.action == "unchanged" and result.file_id == "old-9"
    assert server.requests == []


def test_force_resyncs_an_unchanged_note(note: Path) -> None:
    server = FakeServer()
    sha = sha256_bytes(note.read_bytes())
    result = make_sync(server).sync(note, "old-9", sha, force=True)
    assert result.action == "replaced" and len(server.requests) == 3


def test_duplicate_content_on_add_is_tolerated(note: Path) -> None:
    server = FakeServer()
    server.add_response = httpx.Response(400, json={"detail": "400: Duplicate content detected."})
    result = make_sync(server).sync(note)
    assert result.action == "duplicate"
    assert result.file_id == "file-1"
    assert result.note_sha256 == sha256_bytes(note.read_bytes())


def test_duplicate_content_on_upload_is_tolerated(note: Path) -> None:
    server = FakeServer()
    server.upload_response = httpx.Response(400, json={"detail": "Duplicate content"})
    result = make_sync(server).sync(note)
    assert result.action == "duplicate" and result.file_id is None
    assert server.calls == ["POST /api/v1/files/"]  # nothing to attach


def test_processing_error_in_upload_body_raises(note: Path) -> None:
    server = FakeServer()
    server.upload_response = httpx.Response(
        200, json={"id": "f", "data": {"status": "failed", "error": "embedding model offline"}}
    )
    with pytest.raises(SyncError, match="embedding model offline"):
        make_sync(server).sync(note)
    assert server.calls == ["POST /api/v1/files/"]  # never attached


def test_failed_status_without_message_raises(note: Path) -> None:
    server = FakeServer()
    server.upload_response = httpx.Response(200, json={"id": "f", "data": {"status": "failed"}})
    with pytest.raises(SyncError, match="could not process"):
        make_sync(server).sync(note)


def test_upload_http_error_raises_without_leaking_key(note: Path) -> None:
    server = FakeServer()
    server.upload_response = httpx.Response(500, text="internal error")
    with pytest.raises(SyncError, match="HTTP 500") as info:
        make_sync(server).sync(note)
    assert "owui-secret-key" not in str(info.value)


def test_missing_upload_id_and_non_json_raise(note: Path) -> None:
    server = FakeServer()
    server.upload_response = httpx.Response(200, json={"data": {"status": "completed"}})
    with pytest.raises(SyncError, match="no file id"):
        make_sync(server).sync(note)
    server.upload_response = httpx.Response(200, text="<html>proxy page</html>")
    with pytest.raises(SyncError, match="non-JSON"):
        make_sync(server).sync(note)


def test_add_error_raises(note: Path) -> None:
    server = FakeServer()
    server.add_response = httpx.Response(403, text="forbidden")
    with pytest.raises(SyncError, match="HTTP 403"):
        make_sync(server).sync(note)


@pytest.mark.parametrize("status", [400, 404])
def test_removing_an_already_missing_file_is_tolerated(note: Path, status: int) -> None:
    server = FakeServer()
    server.remove_response = httpx.Response(status, json={"detail": "not found"})
    result = make_sync(server).sync(note, "gone-1", "stale")
    assert result.action == "replaced"


def test_remove_server_error_aborts_before_upload(note: Path) -> None:
    server = FakeServer()
    server.remove_response = httpx.Response(502, text="bad gateway")
    with pytest.raises(SyncError, match="HTTP 502"):
        make_sync(server).sync(note, "old-1", "stale")
    assert server.calls == [f"POST /api/v1/knowledge/{KID}/file/remove"]


def test_transport_failure_raises_sync_error(note: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    settings = OpenWebUISettings(api_key=SecretStr("k"), knowledge_id=KID)
    sync = OpenWebUISync(settings, httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(SyncError, match="ConnectError"):
        sync.sync(note)


def test_requires_knowledge_id_and_api_key() -> None:
    with pytest.raises(SyncError, match="knowledge_id"):
        OpenWebUISync(OpenWebUISettings(api_key=SecretStr("k")))
    with pytest.raises(SyncError, match="API key"):
        OpenWebUISync(OpenWebUISettings(knowledge_id=KID))
