"""P0 security regression tests: path traversal, Milvus injection, SSRF, CORS, headers, and XSS."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core.security import (
    is_safe_public_url,
    resolve_confined_path,
    resolve_cors_config,
    sanitize_filename,
)
from rag.milvus_client import MilvusManager


class TestFilenameAndPathConfinement:
    @pytest.mark.parametrize(
        "bad_name",
        [
            "",
            "   ",
            ".",
            "..",
            "../secret.pdf",
            "../../etc/passwd.pdf",
            "..\\..\\evil.pdf",
            "subdir/doc.pdf",
            "subdir\\doc.pdf",
            'evil" or filename != ".pdf',
            "bad\x00name.pdf",
            "bad\nname.pdf",
            "CON.pdf",
            "nul.docx",
            "trailing_dot.pdf.",
            "trailing_space.pdf ",
            "malware.exe",
            "script.sh",
            ("极光测试文档" * 50) + ".pdf",  # > 255 UTF-8 bytes
        ],
    )
    def test_sanitize_filename_rejects_malicious_inputs(self, bad_name):
        with pytest.raises(ValueError):
            sanitize_filename(bad_name, allowed_extensions={".pdf", ".docx", ".xlsx"})

    @pytest.mark.parametrize(
        "good_name",
        [
            "ies_paper_cn.pdf",
            "2026年度技术报告_v1.2.docx",
            "budget-q4 (final).xlsx",
        ],
    )
    def test_sanitize_filename_accepts_safe_inputs(self, good_name):
        assert sanitize_filename(good_name, allowed_extensions={".pdf", ".docx", ".xlsx"}) == good_name

    def test_resolve_confined_path_keeps_target_inside_base_dir(self, tmp_path: Path):
        resolved = resolve_confined_path(tmp_path, "report.pdf")
        assert resolved.parent == tmp_path.resolve()
        assert resolved.name == "report.pdf"

        with pytest.raises(ValueError):
            resolve_confined_path(tmp_path, "../escape.pdf")


class TestMilvusParameterizedFilters:
    def test_query_delete_and_chunk_lookup_use_filter_params(self):
        calls = []

        class _FakeClient:
            def has_collection(self, name):
                return True

            def describe_collection(self, name):
                return {
                    "fields": [{"name": "indexed_text"}],
                    "functions": [{"type": "BM25"}],
                }

            def query(self, **kwargs):
                calls.append(("query", kwargs))
                return []

            def delete(self, **kwargs):
                calls.append(("delete", kwargs))
                return {"delete_count": 0}

        mgr = MilvusManager()
        mgr.client = _FakeClient()

        injection = 'doc.pdf" or filename != ""'
        mgr.query_by_filename(injection, output_fields=["text"])
        mgr.delete_by_filename(injection)
        mgr.get_chunks_by_ids([injection, "chunk_2"])

        assert calls[0][0] == "query"
        assert calls[0][1]["filter"] == "filename == {filename}"
        assert calls[0][1]["filter_params"] == {"filename": injection}

        assert calls[1][0] == "delete"
        assert calls[1][1]["filter"] == "filename == {filename}"
        assert calls[1][1]["filter_params"] == {"filename": injection}

        assert calls[2][0] == "query"
        assert calls[2][1]["filter"] == "chunk_id in {chunk_ids}"
        assert calls[2][1]["filter_params"] == {"chunk_ids": [injection, "chunk_2"]}


class TestSSRFProtection:
    @pytest.mark.parametrize(
        "unsafe_url",
        [
            "",
            "javascript:alert(1)",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://localhost:8000/docs",
            "http://sub.localhost/secret",
            "http://127.0.0.1:5432/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.1/router",
            "http://172.16.0.10/admin",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://internal-service/api",
            "https://user:pass@example.com/private",
        ],
    )
    def test_is_safe_public_url_blocks_internal_and_non_http(self, unsafe_url):
        ok, reason = is_safe_public_url(unsafe_url)
        assert not ok, f"Expected URL to be blocked: {unsafe_url}"
        assert reason

    @pytest.mark.parametrize(
        "safe_url",
        [
            "https://example.com/article",
            "http://docs.python.org/3/library/contextvars.html",
        ],
    )
    def test_is_safe_public_url_allows_public_http(self, safe_url):
        ok, reason = is_safe_public_url(safe_url)
        assert ok, f"Expected URL to be allowed: {safe_url} ({reason})"

    def test_read_webpage_rejects_ssrf_before_http_call(self, monkeypatch):
        from agents import tools as tools_module

        called = False

        def _boom(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("HTTP call must not be made for unsafe URL")

        monkeypatch.setattr(tools_module, "FIRECRAWL_API_KEY", "test-key")
        monkeypatch.setattr(tools_module.requests, "post", _boom)

        with tools_module.turn_execution_context():
            result = tools_module.read_webpage.invoke({"url": "http://169.254.169.254/latest/meta-data/"})
        assert "rejected unsafe URL" in result
        assert not called


class TestApiSecurityAndHeaders:
    def test_cors_config_blocks_wildcard_with_credentials(self):
        with pytest.raises(ValueError):
            resolve_cors_config("*", "true", strict=True)

        origins, creds = resolve_cors_config("*", "true", strict=False)
        assert origins == ["*"]
        assert creds is False

        default_origins, default_creds = resolve_cors_config(None, None)
        assert "http://localhost:8000" in default_origins
        assert "*" not in default_origins
        assert default_creds is False

    def test_app_cors_security_headers_and_document_upload_guards(
        self, isolated_db, monkeypatch, tmp_path: Path
    ):
        from api import deps as api_module
        import app as app_module
        from core.auth import get_current_user, require_admin

        monkeypatch.setattr(app_module, "init_db", lambda: None)
        monkeypatch.setattr(api_module, "UPLOAD_DIR", tmp_path)
        monkeypatch.setattr(api_module, "MAX_DOCUMENT_UPLOAD_BYTES", 64)

        test_app = app_module.create_app(
            cors_origins_raw="http://localhost:8000",
            cors_allow_credentials_raw="false",
        )
        admin_stub = SimpleNamespace(username="admin_tester", role="admin")
        test_app.dependency_overrides[require_admin] = lambda: admin_stub
        test_app.dependency_overrides[get_current_user] = lambda: admin_stub

        # Mock Milvus/storage dependencies for delete validation
        deleted_filenames = []
        monkeypatch.setattr(api_module.milvus_manager, "init_collection", lambda: None)
        monkeypatch.setattr(api_module.milvus_manager, "supports_native_bm25", lambda: True)
        monkeypatch.setattr(api_module.milvus_manager, "query_by_filename", lambda filename, **kw: [])
        monkeypatch.setattr(
            api_module.milvus_manager,
            "delete_by_filename",
            lambda filename: deleted_filenames.append(filename) or {"delete_count": 3},
        )
        monkeypatch.setattr(api_module.parent_chunk_store, "delete_by_filename", lambda filename: 0)
        monkeypatch.setattr(api_module.embedding_service, "increment_remove_documents", lambda texts: None)

        with TestClient(test_app) as client:
            assert test_app.title == "Aurora Agent API"

            # 1. Untrusted origin must NOT be reflected by CORS
            resp_evil = client.get("/", headers={"Origin": "https://evil.example"})
            assert "access-control-allow-origin" not in resp_evil.headers

            # 2. Allowed origin succeeds without wildcard credentials
            resp_ok = client.get("/", headers={"Origin": "http://localhost:8000"})
            assert resp_ok.headers.get("access-control-allow-origin") == "http://localhost:8000"
            assert resp_ok.headers.get("access-control-allow-credentials") != "true"

            # 3. Strict Security headers & CSP (neither unsafe-inline nor unsafe-eval in script-src!)
            assert resp_ok.headers.get("x-content-type-options") == "nosniff"
            assert resp_ok.headers.get("x-frame-options") == "DENY"
            assert resp_ok.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
            csp = resp_ok.headers.get("content-security-policy", "")
            assert "object-src 'none'" in csp
            assert "frame-ancestors 'none'" in csp
            script_src = [d for d in csp.split(";") if "script-src" in d][0]
            assert "'unsafe-inline'" not in script_src
            assert "'unsafe-eval'" not in script_src

            # 4. Swagger docs route remains unblocked
            resp_docs = client.get("/docs")
            assert resp_docs.status_code == 200
            assert "content-security-policy" not in resp_docs.headers

            # 5. Path traversal and Milvus injection blocked on upload
            for bad_name in ("../../escape.pdf", "..\\escape.pdf", "bad:quote?.pdf"):
                resp = client.post(
                    "/documents/upload",
                    files={"file": (bad_name, b"%PDF-1.4 sample", "application/pdf")},
                )
                assert resp.status_code == 400, f"Expected 400 for {bad_name}, got {resp.status_code}"

            # Raw multipart payload with escaped double-quote in filename (bypassing httpx RFC7578 %22 encoding)
            boundary = "----AuroraSecTestBoundary"
            raw_multipart = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="bad\\" or 1==1.pdf"\r\n'
                "Content-Type: application/pdf\r\n\r\n"
                "%PDF-1.4 sample\r\n"
                f"--{boundary}--\r\n"
            ).encode("utf-8")
            resp_raw_quote = client.post(
                "/documents/upload",
                content=raw_multipart,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            assert resp_raw_quote.status_code == 400

            # 6. Oversized upload rejected with 413 without creating target file
            resp_large = client.post(
                "/documents/upload",
                files={"file": ("oversized.pdf", b"x" * 128, "application/pdf")},
            )
            assert resp_large.status_code == 413
            assert not (tmp_path / "oversized.pdf").exists()

            # 7. Injection blocked on DELETE /documents/{filename}
            resp_bad_del = client.delete('/documents/evil" or filename != ".pdf')
            assert resp_bad_del.status_code == 400
            assert deleted_filenames == []

            # 8. Safe filename on DELETE goes through delete_by_filename
            resp_good_del = client.delete("/documents/ies_paper_cn.pdf")
            assert resp_good_del.status_code == 200
            assert deleted_filenames == ["ies_paper_cn.pdf"]


def test_frontend_xss_sanitization_and_no_legacy_branding():
    """Verify Vite Vue 3 frontend uses bundled DOMPurify, strict KaTeX trust:false, and zero legacy branding."""
    root = Path(__file__).resolve().parent.parent
    pkg_json = (root / "frontend" / "package.json").read_text(encoding="utf-8")
    msg_item_vue = (root / "frontend" / "src" / "components" / "chat" / "ChatMessageItem.vue").read_text(
        encoding="utf-8"
    )
    markdown_ts = (root / "frontend" / "src" / "utils" / "markdown.ts").read_text(encoding="utf-8")
    agent_py = (root / "backend" / "agents" / "runtime.py").read_text(encoding="utf-8")
    multi_agent_py = (root / "backend" / "agents" / "multi_agent.py").read_text(encoding="utf-8")

    # DOMPurify bundled via npm (no CDN) and user messages never rendered via v-html
    assert '"dompurify"' in pkg_json.lower()
    assert 'v-if="message.isUser"' in msg_item_vue
    user_block = msg_item_vue.split('v-if="message.isUser"')[1].split("<!-- ASSISTANT MESSAGE -->")[0]
    assert "v-html=" not in user_block

    # Hardened sanitizer config + KaTeX trust:false + fail-closed fallback present
    assert "DOMPurify.sanitize" in markdown_ts
    assert "FORBID_TAGS" in markdown_ts
    assert "FORBID_ATTR" in markdown_ts
    assert "noopener noreferrer nofollow" in markdown_ts
    assert "escapeHtml(raw)" in markdown_ts
    assert "trust: false" in markdown_ts

    # Legacy cat bot branding is completely gone
    assert "cute cat" not in agent_py.lower()
    assert "cute cat" not in multi_agent_py.lower()
    assert "You are Aurora" in multi_agent_py
