# -*- coding: utf-8 -*-
"""Workspace file browser: containment, list, preview cap, upload."""
from urllib.parse import quote

import pytest

pytest.importorskip("agentica_gateway", reason="requires agentica-gateway")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from agentica_gateway.workspace_files import (
    TEXT_PREVIEW_BYTES,
    WorkspacePathError,
    list_entries,
    read_preview_text,
    resolve_existing,
    stat_existing,
)


def test_resolve_refuses_dotdot(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "ok.txt").write_text("hi")
    (tmp_path / "secret.txt").write_text("nope")
    with pytest.raises(WorkspacePathError) as ei:
        resolve_existing(str(root), "../secret.txt")
    assert ei.value.status == 400


def test_list_and_stat(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("print(1)\n")
    (root / "README.md").write_text("# hi\n")
    entries = list_entries(str(root), "")
    names = [e["name"] for e in entries]
    assert names[0] == "src"
    assert "README.md" in names
    found = stat_existing(str(root), ["README.md", "src/a.py", "missing.py", "../secret"])
    assert found == ["README.md", "src/a.py"]


def test_preview_keeps_a_file_under_256kib(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    body = "x" * 20_000
    (root / "ok.txt").write_text(body)
    text, truncated = read_preview_text(root / "ok.txt")
    assert truncated is False
    assert text == body


def test_preview_reads_only_the_first_256kib(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "big.txt").write_bytes(b"x" * (TEXT_PREVIEW_BYTES + 50))
    text, truncated = read_preview_text(root / "big.txt")
    assert truncated is True
    assert text.encode("utf-8") == b"x" * TEXT_PREVIEW_BYTES


def test_preview_supports_tex_and_unknown_text_files_but_refuses_binary_nul_bytes(client):
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    (root / "main.tex").write_text("\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}\n")
    (root / "custom.unknown_ext").write_text("plain text in an unknown extension\n")
    (root / "LICENSE").write_text("MIT License\n")
    (root / "utf16.foo").write_bytes("中文文本\n".encode("utf-16"))
    (root / "blob.unknown_ext").write_bytes(b"\x7fELF\x02\x01\x01\x00binary\x00payload")
    (root / "archive.zip").write_bytes(b"PK\x03\x04")

    for rel, expected in [
        ("main.tex", "\\documentclass{article}"),
        ("custom.unknown_ext", "plain text in an unknown extension"),
        ("LICENSE", "MIT License"),
        ("utf16.foo", "中文文本"),
    ]:
        res = c.get("/api/workspace/content", params={"root": str(root), "path": rel, "preview": 1})
        assert res.status_code == 200, (rel, res.text)
        assert expected in res.json()["content"]

    for bin_rel in ["blob.unknown_ext", "archive.zip"]:
        res = c.get("/api/workspace/content", params={"root": str(root), "path": bin_rel, "preview": 1})
        assert res.status_code == 415, (bin_rel, res.text)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_AUTH", "false")
    from agentica_gateway.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c, tmp_path


def test_http_list_preview_upload_and_escape(client):
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    (root / "note.md").write_text("# hello\n")
    listed = c.get("/api/workspace/files", params={"root": str(root), "path": ""})
    assert listed.status_code == 200
    assert any(e["name"] == "note.md" for e in listed.json()["entries"])

    preview = c.get("/api/workspace/content", params={"root": str(root), "path": "note.md", "preview": 1})
    assert preview.status_code == 200
    assert preview.json()["content"].startswith("# hello")
    assert preview.json()["truncated"] is False

    escaped = c.get("/api/workspace/files", params={"root": str(root), "path": ".."})
    assert escaped.status_code == 400

    up = c.post(
        "/api/workspace/upload",
        data={"root": str(root), "path": ""},
        files={"file": ("new.py", b"print(2)\n", "text/x-python")},
        headers={"X-Agentica-Client": "web"},
    )
    assert up.status_code == 200, up.text
    assert (root / "new.py").read_text() == "print(2)\n"

    st = c.post("/api/workspace/stat", json={"root": str(root), "paths": ["note.md", "new.py", "nope"]})
    assert st.status_code == 200
    assert set(st.json()["existing"]) == {"note.md", "new.py"}


def test_stat_and_resolve_nested_and_prefixed_paths(client):
    c, tmp_path = client
    root = tmp_path / "ai_sales"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "sales_after.md").write_text("# after\n")
    (root / "pkg_a").mkdir(parents=True)
    (root / "pkg_a" / "config.py").write_text("A = 1\n")
    (root / "pkg_b").mkdir(parents=True)
    (root / "pkg_b" / "config.py").write_text("B = 2\n")
    (root / "nested" / "deep").mkdir(parents=True)
    (root / "nested" / "deep" / "report.py").write_text("R = 3\n")

    # 1. Redundant leading workspace folder prefix (`ai_sales/prompts/sales_after.md` inside `.../ai_sales`)
    #    and unique nested suffix (`deep/report.py`, `sales_after.md`) resolve cleanly;
    #    ambiguous bare name (`config.py`) is not guessed by stat.
    st = c.post("/api/workspace/stat", json={
        "root": str(root),
        "paths": ["ai_sales/prompts/sales_after.md", "deep/report.py", "config.py", "missing.py"],
    })
    assert st.status_code == 200
    assert set(st.json()["existing"]) == {"prompts/sales_after.md", "nested/deep/report.py"}

    # 2. Explicit /api/workspace/resolve: unique nested match -> resolved
    r1 = c.get("/api/workspace/resolve", params={"root": str(root), "path": "sales_after.md"})
    assert r1.status_code == 200
    assert r1.json() == {"resolved": "prompts/sales_after.md", "candidates": ["prompts/sales_after.md"]}

    # 3. Redundant workspace folder prefix -> resolved
    r2 = c.get("/api/workspace/resolve", params={"root": str(root), "path": "ai_sales/prompts/sales_after.md"})
    assert r2.status_code == 200
    assert r2.json() == {"resolved": "prompts/sales_after.md", "candidates": ["prompts/sales_after.md"]}

    # 4. Ambiguous match -> resolved is None, candidates lists all matches for picker
    r3 = c.get("/api/workspace/resolve", params={"root": str(root), "path": "config.py"})
    assert r3.status_code == 200
    assert r3.json() == {"resolved": None, "candidates": ["pkg_a/config.py", "pkg_b/config.py"]}


def test_download_preserves_the_unicode_attachment_name(client):
    c, root = client
    name = "源包 初稿.tar.gz"
    payload = b"archive bytes"
    (root / name).write_bytes(payload)

    response = c.get("/api/workspace/content", params={"root": str(root), "path": name, "download": 1})

    assert response.status_code == 200
    assert response.content == payload
    assert response.headers["content-disposition"] == f"attachment; filename*=utf-8''{quote(name)}"


def test_session_file_requests_use_the_binding_not_a_client_root(client):
    c, root = client
    from agentica_gateway import deps

    first, second = root / "first", root / "second"
    first.mkdir()
    second.mkdir()
    (first / "same.md").write_text("old")
    (second / "same.md").write_text("new")
    sid = "workspace-test-session"
    target = {"session_id": sid}
    assert c.get("/api/workspace/scope", params=target).status_code == 404
    bound = c.post("/api/workspace/scope", json={**target, "root": str(first)}).json()
    assert bound["root"] == str(first)
    svc = deps.get_agent_service()
    assert not svc.session_log_for(sid).path.exists()
    params = {**target, "binding": bound["binding"], "path": "same.md", "preview": 1}
    assert c.get("/api/workspace/content", params=params).json()["content"] == "old"
    assert c.get("/api/workspace/content", params={**params, "root": str(second)}).status_code == 400
    assert c.get("/api/workspace/content", params={**params, "path": str(first / "same.md")}).status_code == 400
    (first / "outside.md").symlink_to(second / "same.md")
    assert c.get("/api/workspace/content", params={**params, "path": "outside.md"}).status_code == 400
    svc.set_session_work_dir(sid, str(second))
    assert c.get("/api/workspace/content", params=params).status_code == 409
    fresh = c.get("/api/workspace/scope", params=target).json()
    assert c.get("/api/workspace/content", params={**params, "binding": fresh["binding"]}).json()["content"] == "new"
    assert c.get("/api/workspace/search", params={**target, "binding": bound["binding"], "q": "same"}).status_code == 409
    hidden = second / ".git"
    hidden.mkdir()
    (hidden / "same.md").write_text("not part of the workspace view")
    (second / "link.md").symlink_to(first / "same.md")
    found = c.get("/api/workspace/search", params={**target, "binding": fresh["binding"], "q": ".md"})
    assert found.status_code == 200
    assert found.json()["paths"] == ["same.md"]


def test_authenticated_owner_can_bind_any_workspace_while_traversal_is_blocked(tmp_path, monkeypatch):
    from fastapi import FastAPI

    from agentica_gateway import deps
    from agentica_gateway.auth import Principal
    from agentica_gateway.config import Settings
    from agentica_gateway.routes import workspace
    from agentica_gateway.services.agent_service import AgentService

    monkeypatch.setattr(Settings, "workspace_path", property(lambda self: tmp_path))
    service = AgentService(workspace_path=str(tmp_path))
    monkeypatch.setattr(deps, "agent_service", service)
    project = tmp_path / "my_project"
    project.mkdir(parents=True)
    app = FastAPI()
    app.include_router(workspace.router)

    @app.middleware("http")
    async def owner(request, call_next):
        request.state.principal = Principal("default", "session")
        return await call_next(request)

    c = TestClient(app)
    assert c.get("/api/workspace/scope", params={"session_id": "missing-session"}).status_code == 404
    assert c.get("/api/workspace/files", params={"root": str(project)}).status_code == 200
    target = {"session_id": "new-session"}
    bound = c.post("/api/workspace/scope", json={**target, "root": str(project)})
    assert bound.status_code == 200
    assert c.get("/api/workspace/files", params={**target, "binding": bound.json()["binding"]}).json()["entries"] == []
    assert c.get("/api/workspace/files", params={**target, "binding": bound.json()["binding"], "path": ".."}).status_code == 400


def test_any_file_type_uploads_unchanged(client):
    """The panel is the user's own directory: no extension is refused, bytes land untouched."""
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    blob = bytes(range(256)) * 8
    for name in ("Q3 报表.xlsx", "deck.pptx", "tool.exe", "data.parquet", "noext", "x.weirdext"):
        res = c.post(
            "/api/workspace/upload",
            data={"root": str(root), "path": ""},
            files={"file": (name, blob, "application/octet-stream")},
            headers={"X-Agentica-Client": "web"},
        )
        assert res.status_code == 200, (name, res.text)
        assert (root / name).read_bytes() == blob


def test_an_oversized_upload_is_cut_off_and_leaves_no_file_behind(client, monkeypatch):
    from agentica_gateway.config import settings
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    (root / "keep.bin").write_bytes(b"original")
    monkeypatch.setattr(settings, "upload_max_size_mb", 1)
    res = c.post(
        "/api/workspace/upload",
        data={"root": str(root), "path": ""},
        files={"file": ("keep.bin", b"x" * (2 * 1024 * 1024), "application/octet-stream")},
        headers={"X-Agentica-Client": "web"},
    )
    assert res.status_code == 413
    assert "1MB" in res.json()["detail"]
    # The refused upload neither replaced the file that was there nor left a temp file.
    assert (root / "keep.bin").read_bytes() == b"original"
    assert sorted(p.name for p in root.iterdir()) == ["keep.bin"]


def test_a_larger_than_one_chunk_upload_lands_whole_and_replaces_the_old_file(client, monkeypatch):
    from agentica_gateway.config import settings
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    (root / "data.bin").write_bytes(b"old")
    monkeypatch.setattr(settings, "upload_max_size_mb", 8)
    blob = bytes(range(256)) * (3 * 4096 + 7)  # ~3 MB, not a multiple of the chunk size
    res = c.post(
        "/api/workspace/upload",
        data={"root": str(root), "path": ""},
        files={"file": ("data.bin", blob, "application/octet-stream")},
        headers={"X-Agentica-Client": "web"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["size"] == len(blob)
    assert (root / "data.bin").read_bytes() == blob
    assert sorted(p.name for p in root.iterdir()) == ["data.bin"]


def test_a_file_over_the_old_50mb_cap_still_opens_and_a_huge_text_file_previews_its_head(client):
    c, tmp_path = client
    root = tmp_path / "proj"
    root.mkdir()
    # Sparse files: they cost no disk, only the size the route sees.
    with open(root / "big.pdf", "wb") as f:
        f.truncate(60 * 1024 * 1024)
    raw = c.get("/api/workspace/content", params={"root": str(root), "path": "big.pdf"}, headers={"Range": "bytes=0-9"})
    assert raw.status_code == 206 and len(raw.content) == 10
    # A text preview is the head only, however large the file is.
    (root / "big.txt").write_bytes(b"head\n" + b"x" * (60 * 1024 * 1024))
    prev = c.get("/api/workspace/content", params={"root": str(root), "path": "big.txt", "preview": 1})
    assert prev.status_code == 200
    assert prev.json()["truncated"] is True and prev.json()["content"].startswith("head")
    assert len(prev.json()["content"]) == prev.json()["limit"]


def test_extensionless_raster_images_serve_sniffed_mime_while_scriptable_stays_octet_stream(client):
    c, tmp_path = client
    root = tmp_path / "objs"
    root.mkdir()
    webp = b"RIFF\x10\x00\x00\x00WEBPVP8 "
    png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'><script>1</script></svg>"
    (root / "hash_webp").write_bytes(webp)
    (root / "hash_png").write_bytes(png)
    (root / "hash_svg").write_bytes(svg)

    r_webp = c.get("/api/workspace/content", params={"root": str(root), "path": "hash_webp"})
    assert r_webp.status_code == 200 and r_webp.headers["content-type"].startswith("image/webp")
    r_png = c.get("/api/workspace/content", params={"root": str(root), "path": "hash_png"})
    assert r_png.status_code == 200 and r_png.headers["content-type"].startswith("image/png")
    r_svg = c.get("/api/workspace/content", params={"root": str(root), "path": "hash_svg"})
    assert r_svg.status_code == 200 and r_svg.headers["content-type"] == "application/octet-stream"


def test_put_workspace_content_saves_checks_mtime_and_enforces_containment(client, monkeypatch):
    import os
    import stat
    from agentica_gateway import workspace_files

    c, tmp_path = client
    root = tmp_path / "proj"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    py_file = root / "app.py"
    py_file.write_text("print('v1')\n", encoding="utf-8")
    os.chmod(py_file, 0o755)
    (root / "notes.md").write_text("# v1\n", encoding="utf-8")
    (root / "utf16.txt").write_bytes("第一版\n".encode("utf-16"))
    (root / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "blob.unknown_ext").write_bytes(b"\x7fELF\x02\x01\x01\x00binary")
    (root / "sub").mkdir()
    (outside / "secret.txt").write_text("top secret\n", encoding="utf-8")
    (root / "escape.txt").symlink_to(outside / "secret.txt")

    # 1. GET preview returns mtime_ns as a decimal string (safe for JS IEEE-754 numbers);
    #    PUT with matching expected_mtime_ns succeeds and preserves mode.
    prev = c.get("/api/workspace/content", params={"root": str(root), "path": "app.py", "preview": 1})
    assert prev.status_code == 200
    mtime1 = prev.json()["mtime_ns"]
    assert isinstance(mtime1, str) and mtime1.isdigit()

    put1 = c.put(
        "/api/workspace/content",
        json={"root": str(root), "path": "app.py", "content": "print('v2')\n", "expected_mtime_ns": mtime1},
    )
    assert put1.status_code == 200, put1.text
    assert py_file.read_text(encoding="utf-8") == "print('v2')\n"
    assert stat.S_IMODE(py_file.stat().st_mode) == 0o755
    mtime2 = put1.json()["mtime_ns"]
    assert isinstance(mtime2, str) and mtime2.isdigit()

    # 2. External modification triggers 409 when expected_mtime_ns is stale; disk is untouched.
    stale_mtime = str(int(mtime2) - 1_000_000)
    conflict = c.put(
        "/api/workspace/content",
        json={"root": str(root), "path": "app.py", "content": "print('clobber')\n", "expected_mtime_ns": stale_mtime},
    )
    assert conflict.status_code == 409
    assert py_file.read_text(encoding="utf-8") == "print('v2')\n"

    # 3. Force overwrite (omitting expected_mtime_ns) succeeds.
    force = c.put(
        "/api/workspace/content",
        json={"root": str(root), "path": "app.py", "content": "print('v3')\n"},
    )
    assert force.status_code == 200
    assert py_file.read_text(encoding="utf-8") == "print('v3')\n"

    # 4. UTF-16 BOM encoding is preserved on save.
    utf16_res = c.put(
        "/api/workspace/content",
        json={"root": str(root), "path": "utf16.txt", "content": "第二版\n"},
    )
    assert utf16_res.status_code == 200
    raw = (root / "utf16.txt").read_bytes()
    assert raw.startswith((b"\xff\xfe", b"\xfe\xff"))
    assert raw.decode("utf-16") == "第二版\n"

    # 5. Session binding mode works and blocks traversal / symlinks / missing / dirs / binary.
    bound = c.post("/api/workspace/scope", json={"session_id": "edit-session", "root": str(root)}).json()
    ok_bound = c.put(
        "/api/workspace/content",
        json={"session_id": "edit-session", "binding": bound["binding"], "path": "notes.md", "content": "# v2\n"},
    )
    assert ok_bound.status_code == 200
    assert (root / "notes.md").read_text(encoding="utf-8") == "# v2\n"

    assert c.put("/api/workspace/content", json={"root": str(root), "path": "../outside/secret.txt", "content": "x"}).status_code == 400
    assert c.put("/api/workspace/content", json={"root": str(root), "path": "escape.txt", "content": "x"}).status_code == 400
    assert c.put("/api/workspace/content", json={"root": str(root), "path": "missing.py", "content": "x"}).status_code == 404
    assert c.put("/api/workspace/content", json={"root": str(root), "path": "sub", "content": "x"}).status_code == 400
    assert c.put("/api/workspace/content", json={"root": str(root), "path": "pic.png", "content": "x"}).status_code == 415
    assert c.put("/api/workspace/content", json={"root": str(root), "path": "blob.unknown_ext", "content": "x"}).status_code == 415

    # 6. Oversized payload rejected with 413 without modifying existing file.
    monkeypatch.setattr(workspace_files, "MAX_TEXT_WRITE_BYTES", 16)
    big = c.put("/api/workspace/content", json={"root": str(root), "path": "notes.md", "content": "x" * 64})
    assert big.status_code == 413
    assert (root / "notes.md").read_text(encoding="utf-8") == "# v2\n"

