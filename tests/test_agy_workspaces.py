from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
import stat
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.main import create_app
from tests.conftest import make_key

_MODULE_PATH = Path(__file__).resolve().parent.parent / "mcp" / "k11s-mcp" / "workspaces.py"
_SPEC = importlib.util.spec_from_file_location("k11s_workspaces", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
k11s_workspaces = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(k11s_workspaces)


class ToolError(Exception):
    pass


def _make_root(tmp_path: Path) -> Path:
    root = tmp_path / "wsroot"
    root.mkdir()
    os.chmod(root, 0o2750)
    return root


@contextlib.contextmanager
def _workspace_client(settings: Settings, root: Path) -> Iterator[TestClient]:
    cfg = dataclasses.replace(settings, agy_workspace_root=root)
    with TestClient(create_app(cfg)) as tc:
        yield tc


def _adapter(tc: TestClient, token: str):
    headers = {"Authorization": f"Bearer {token}"}

    def request_json(method: str, path: str, body=None):
        if method.upper() == "GET":
            resp = tc.request(method, path, headers=headers)
        else:
            resp = tc.request(method, path, headers=headers, json=body if body is not None else {})
        if resp.status_code >= 400:
            try:
                data = resp.json()
            except Exception:
                data = {}
            err = data.get("error") if isinstance(data, dict) else {}
            code = err.get("code") if isinstance(err, dict) else None
            message = err.get("message") if isinstance(err, dict) else resp.text[:300]
            raise ToolError(f"HTTP {resp.status_code} {code}: {message}")
        return resp.json() if resp.content else None

    return request_json


def _tools(tc: TestClient, token: str):
    return k11s_workspaces.register(_adapter(tc, token), ToolError)


def test_agy_workspaces_disabled_and_auth(client: TestClient) -> None:
    db: Database = client.app.state.db
    _, agy_token = make_key(db, name="agy", scopes=["agy"])
    _, other_token = make_key(db, name="other", scopes=["blender"])

    no_key = client.post("/v1/agy/workspaces")
    assert no_key.status_code == 401

    wrong_scope = client.post("/v1/agy/workspaces", headers={"Authorization": f"Bearer {other_token}"})
    assert wrong_scope.status_code == 403
    assert wrong_scope.json()["error"]["code"] == "insufficient_scope"

    disabled = client.post("/v1/agy/workspaces", headers={"Authorization": f"Bearer {agy_token}"})
    assert disabled.status_code == 503
    assert disabled.json()["error"]["code"] == "agy_workspaces_disabled"


def test_workspace_lifecycle_with_tools(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    (local_root / "sub").mkdir(parents=True)
    (local_root / "hello.txt").write_text("hello\n", encoding="utf-8")
    (local_root / "sub" / "nested.txt").write_text("nested\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-1", scopes=["agy"])
        _, other_token = make_key(db, name="agy-2", scopes=["agy"])
        tools, funcs = _tools(tc, token)
        assert [t["name"] for t in tools] == [
            "workspace_create",
            "workspace_sync",
            "workspace_diff",
            "workspace_download",
            "workspace_cleanup",
        ]

        created = funcs["workspace_create"]({})
        assert isinstance(created, dict)
        workspace_id = created["workspace_id"]
        assert isinstance(workspace_id, str) and len(workspace_id) == 32
        workspace_dir = root / workspace_id
        assert stat.S_IMODE(os.stat(workspace_dir).st_mode) == 0o2710
        assert list(workspace_dir.iterdir()) == []

        other_funcs = _tools(tc, other_token)[1]
        with pytest.raises(ToolError):
            other_funcs["workspace_diff"]({"workspace_id": workspace_id})
        with pytest.raises(ToolError):
            other_funcs["workspace_cleanup"]({"workspace_id": workspace_id, "confirm": True, "digest": "0" * 64})

        synced = funcs["workspace_sync"](
            {
                "workspace_id": workspace_id,
                "root": str(local_root),
                "files": ["hello.txt", "sub/nested.txt"],
            }
        )
        assert isinstance(synced, dict)
        assert synced["workspace_id"] == workspace_id
        cwd = synced["cwd"]
        assert cwd == str(workspace_dir / "work")
        assert isinstance(synced["digest"], str) and len(synced["digest"]) == 64
        work = Path(cwd)
        baseline = workspace_dir / "baseline"
        assert (work / "hello.txt").read_text(encoding="utf-8") == "hello\n"
        assert (work / "sub" / "nested.txt").read_text(encoding="utf-8") == "nested\n"
        assert (baseline / "hello.txt").read_text(encoding="utf-8") == "hello\n"
        assert (baseline / "sub" / "nested.txt").read_text(encoding="utf-8") == "nested\n"
        assert stat.S_IMODE(os.stat(workspace_dir).st_mode) == 0o2710
        assert stat.S_IMODE(os.stat(work).st_mode) == 0o2770
        assert stat.S_IMODE(os.stat(baseline).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(work / "hello.txt").st_mode) == 0o660
        assert stat.S_IMODE(os.stat(baseline / "hello.txt").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(workspace_dir / "manifest.json").st_mode) == 0o600

        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {
                    "workspace_id": workspace_id,
                    "root": str(local_root),
                    "files": ["hello.txt"],
                }
            )
        assert (baseline / "hello.txt").read_text(encoding="utf-8") == "hello\n"

        (work / "hello.txt").write_text("hello changed\nline2\n", encoding="utf-8")
        (work / "added.txt").write_text("add\n", encoding="utf-8")
        (work / "sub" / "nested.txt").unlink()

        diff = funcs["workspace_diff"]({"workspace_id": workspace_id})
        assert diff["synced"] is True
        assert [item["path"] for item in diff["added"]] == ["added.txt"]
        assert [item["path"] for item in diff["deleted"]] == ["sub/nested.txt"]
        assert [item["path"] for item in diff["modified"]] == ["hello.txt"]
        assert "-hello" in diff["modified"][0]["diff"]
        assert "+hello changed" in diff["modified"][0]["diff"]
        assert diff["digest"] != diff["baseline_digest"]

        missing_dest = tmp_path / "out_missing"
        with pytest.raises(ToolError):
            funcs["workspace_download"](
                {"workspace_id": workspace_id, "destination": str(missing_dest), "digest": "0" * 64}
            )
        assert not missing_dest.exists()

        existing_dest = tmp_path / "existing"
        existing_dest.mkdir()
        sentinel = existing_dest / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with pytest.raises(ToolError):
            funcs["workspace_download"](
                {"workspace_id": workspace_id, "destination": str(existing_dest), "digest": diff["digest"]}
            )
        assert sentinel.read_text(encoding="utf-8") == "keep"

        dest = tmp_path / "out_ok"
        info = funcs["workspace_download"](
            {"workspace_id": workspace_id, "destination": str(dest), "digest": diff["digest"]}
        )
        assert info["path"] == str(dest)
        assert info["digest"] == diff["digest"]
        assert info["files"] == 2
        assert (dest / "hello.txt").read_text(encoding="utf-8") == "hello changed\nline2\n"
        assert (dest / "added.txt").read_text(encoding="utf-8") == "add\n"
        assert not (dest / "sub" / "nested.txt").exists()

        with pytest.raises(ToolError):
            funcs["workspace_cleanup"](
                {"workspace_id": workspace_id, "confirm": False, "digest": diff["digest"]}
            )
        with pytest.raises(ToolError):
            funcs["workspace_cleanup"](
                {"workspace_id": workspace_id, "confirm": True, "digest": "f" * 64}
            )
        assert workspace_dir.exists()

        cleaned = funcs["workspace_cleanup"](
            {"workspace_id": workspace_id, "confirm": True, "digest": diff["digest"]}
        )
        assert cleaned["removed"] is True
        assert not workspace_dir.exists()
        with pytest.raises(ToolError):
            funcs["workspace_diff"]({"workspace_id": workspace_id})
        with pytest.raises(ToolError):
            funcs["workspace_cleanup"](
                {"workspace_id": workspace_id, "confirm": True, "digest": diff["digest"]}
            )


def test_unsynced_cleanup_and_failed_sync_retry(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    (local_root / "ok.txt").write_text("ok\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        _, funcs = _tools(tc, token)
        headers = {"Authorization": f"Bearer {token}"}

        workspace_id = funcs["workspace_create"]({})["workspace_id"]
        empty_digest = hashlib.sha256(b"").hexdigest()
        diff = funcs["workspace_diff"]({"workspace_id": workspace_id})
        assert diff["synced"] is False
        assert diff["digest"] == empty_digest
        assert diff["added"] == [] and diff["modified"] == [] and diff["deleted"] == []

        with pytest.raises(ToolError):
            funcs["workspace_cleanup"](
                {"workspace_id": workspace_id, "confirm": True, "digest": "0" * 64}
            )
        cleaned = funcs["workspace_cleanup"](
            {"workspace_id": workspace_id, "confirm": True, "digest": empty_digest}
        )
        assert cleaned["removed"] is True
        assert not (root / workspace_id).exists()

        retry_id = funcs["workspace_create"]({})["workspace_id"]
        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": retry_id, "root": str(local_root), "files": ["../outside.txt"]}
            )
        assert list((root / retry_id).iterdir()) == []
        unsynced = funcs["workspace_diff"]({"workspace_id": retry_id})
        assert unsynced["synced"] is False

        bad_b64 = tc.post(
            f"/v1/agy/workspaces/{retry_id}/sync",
            headers=headers,
            json={"root": str(local_root), "files": [{"path": "ok.txt", "data": "***"}]},
        )
        assert bad_b64.status_code == 400
        assert bad_b64.json()["error"]["code"] == "invalid_base64"
        assert list((root / retry_id).iterdir()) == []

        too_big = tc.post(
            f"/v1/agy/workspaces/{retry_id}/sync",
            headers=headers,
            json={
                "root": str(local_root),
                "files": [{"path": "big.bin", "data": base64.b64encode(b"x" * (2 * 1024 * 1024 + 1)).decode()}],
            },
        )
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "payload_too_large"
        assert list((root / retry_id).iterdir()) == []

        too_many = tc.post(
            f"/v1/agy/workspaces/{retry_id}/sync",
            headers=headers,
            json={
                "root": str(local_root),
                "files": [{"path": f"f{i}.txt", "data": ""} for i in range(257)],
            },
        )
        assert too_many.status_code == 413
        assert too_many.json()["error"]["code"] == "too_many_files"
        assert list((root / retry_id).iterdir()) == []

        retried = funcs["workspace_sync"](
            {"workspace_id": retry_id, "root": str(local_root), "files": ["ok.txt"]}
        )
        assert retried["workspace_id"] == retry_id
        assert Path(retried["cwd"], "ok.txt").read_text(encoding="utf-8") == "ok\n"


def test_sync_rejects_unsafe_local_files_and_remote_symlinks(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    (local_root / ".git").mkdir(parents=True)
    (local_root / "sub").mkdir()
    (local_root / "folder").mkdir()
    (local_root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (local_root / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (local_root / "service.json").write_text("{}", encoding="utf-8")
    (local_root / "key.pem").write_text("pem", encoding="utf-8")
    (local_root / "good.txt").write_text("good\n", encoding="utf-8")
    (local_root / "target.txt").write_text("target\n", encoding="utf-8")
    (local_root / "a").mkdir()
    (local_root / "a" / "b.txt").write_text("b\n", encoding="utf-8")
    (local_root / "folder" / "inside.txt").write_text("in\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret\n", encoding="utf-8")
    os.symlink(outside, local_root / "link.txt")
    os.link(local_root / "target.txt", local_root / "hard.txt")
    os.mkfifo(local_root / "pipe.fifo")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        _, funcs = _tools(tc, token)
        workspace_id = funcs["workspace_create"]({})["workspace_id"]

        bad_lists = [
            ["../outside.txt"],
            ["/etc/passwd"],
            ["a/../outside.txt"],
            ["a//b.txt"],
            ["./good.txt"],
            [".git/config"],
            [".env"],
            ["service.json"],
            ["key.pem"],
            ["link.txt"],
            ["hard.txt"],
            ["pipe.fifo"],
            ["folder"],
            ["missing.txt"],
            ["good.txt", "good.txt"],
        ]
        for files in bad_lists:
            with pytest.raises(ToolError):
                funcs["workspace_sync"](
                    {"workspace_id": workspace_id, "root": str(local_root), "files": files}
                )
            assert list((root / workspace_id).iterdir()) == []

        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": workspace_id, "root": str(local_root / "good.txt"), "files": ["good.txt"]}
            )
        assert list((root / workspace_id).iterdir()) == []

        symlink_root = tmp_path / "root_link"
        os.symlink(local_root, symlink_root)
        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": workspace_id, "root": str(symlink_root), "files": ["good.txt"]}
            )
        assert list((root / workspace_id).iterdir()) == []

        synced = funcs["workspace_sync"](
            {"workspace_id": workspace_id, "root": str(local_root), "files": ["good.txt", "a/b.txt"]}
        )
        work = Path(synced["cwd"])
        os.symlink(outside, work / "escape.txt")
        diff_error = tc.get(
            f"/v1/agy/workspaces/{workspace_id}/diff",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert diff_error.status_code == 400
        assert diff_error.json()["error"]["code"] == "unsafe_workspace_entry"
        assert "outside-secret" not in diff_error.text
        os.unlink(work / "escape.txt")

        os.link(work / "good.txt", work / "hardlink.txt")
        hard_error = tc.get(
            f"/v1/agy/workspaces/{workspace_id}/diff",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert hard_error.status_code == 400
        assert hard_error.json()["error"]["code"] == "unsafe_workspace_entry"
        os.unlink(work / "hardlink.txt")

        diff = funcs["workspace_diff"]({"workspace_id": workspace_id})
        funcs["workspace_cleanup"](
            {"workspace_id": workspace_id, "confirm": True, "digest": diff["digest"]}
        )
        assert not (root / workspace_id).exists()


def test_workspace_limit_ownership_and_diff_truncation(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routers.agy_workspaces as router_module

    monkeypatch.setattr(router_module, "MAX_WORKSPACES", 2)
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    lines = [f"line-{i}\n" for i in range(300)]
    (local_root / "big.txt").write_text("".join(lines), encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token1 = make_key(db, name="agy-1", scopes=["agy"])
        _, token2 = make_key(db, name="agy-2", scopes=["agy"])
        headers1 = {"Authorization": f"Bearer {token1}"}
        headers2 = {"Authorization": f"Bearer {token2}"}

        first = tc.post("/v1/agy/workspaces", headers=headers1)
        second = tc.post("/v1/agy/workspaces", headers=headers1)
        assert first.status_code == 200 and second.status_code == 200
        wid1 = first.json()["workspace_id"]
        wid2 = second.json()["workspace_id"]

        limited = tc.post("/v1/agy/workspaces", headers=headers1)
        assert limited.status_code == 409
        assert limited.json()["error"]["code"] == "workspace_limit_reached"

        for method, path, payload in (
            ("GET", f"/v1/agy/workspaces/{wid1}/diff", None),
            ("POST", f"/v1/agy/workspaces/{wid1}/sync", {"files": []}),
            ("POST", f"/v1/agy/workspaces/{wid1}/download", {"digest": "0" * 64}),
            ("POST", f"/v1/agy/workspaces/{wid1}/cleanup", {"confirm": True, "digest": "0" * 64}),
        ):
            resp = tc.request(method, path, headers=headers2, json=payload if payload is not None else None)
            assert resp.status_code == 404
            assert resp.json()["error"]["code"] == "workspace_not_found"

        _, funcs1 = _tools(tc, token1)
        synced = funcs1["workspace_sync"](
            {"workspace_id": wid1, "root": str(local_root), "files": ["big.txt"]}
        )
        work = Path(synced["cwd"])
        work.joinpath("big.txt").write_text("".join(f"changed-{i}\n" for i in range(300)), encoding="utf-8")
        diff = funcs1["workspace_diff"]({"workspace_id": wid1})
        assert len(diff["modified"]) == 1
        text = diff["modified"][0]["diff"]
        assert "[truncated]" in text
        assert len(text) <= router_module.MAX_DIFF_FILE_CHARS + 32

        empty_digest = hashlib.sha256(b"").hexdigest()
        funcs1["workspace_cleanup"]({"workspace_id": wid2, "confirm": True, "digest": empty_digest})

        third = tc.post("/v1/agy/workspaces", headers=headers1)
        assert third.status_code == 200
        wid3 = third.json()["workspace_id"]
        assert wid3 not in (wid1, wid2)


def test_root_fail_closed_permissions(settings: Settings, tmp_path: Path) -> None:
    root = tmp_path / "wsroot"
    root.mkdir()
    os.chmod(root, 0o2775)
    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        for mode in (0o2775, 0o2757, 0o2770, 0o750):
            os.chmod(root, mode)
            resp = tc.post("/v1/agy/workspaces", headers=headers)
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "agy_workspace_root_unavailable"
        os.chmod(root, 0o2750)
        ok = tc.post("/v1/agy/workspaces", headers=headers)
        assert ok.status_code == 200
        assert "workspace_id" in ok.json()


def test_sensitive_dirs_root_ancestors_and_no_root_leak(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    for rel, content in (
        ("credentials/admin-key", "secret"),
        (".aws/config", "[default]\n"),
        (".gnupg/secring.gpg", "gpg"),
        (".gemini/oauth.json", "{}"),
        (".env.local", "SECRET=1\n"),
    ):
        path = local_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (local_root / "good.txt").write_text("good\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        captured: list[tuple[str, str, object]] = []
        base_request = _adapter(tc, token)

        def capturing_request(method: str, path: str, body=None):
            captured.append((method, path, body))
            return base_request(method, path, body)

        _, funcs = k11s_workspaces.register(capturing_request, ToolError)
        workspace_id = funcs["workspace_create"]({})["workspace_id"]
        for files in (
            ["credentials/admin-key"],
            [".aws/config"],
            [".gnupg/secring.gpg"],
            [".gemini/oauth.json"],
            [".env.local"],
            [".env"],
        ):
            with pytest.raises(ToolError):
                funcs["workspace_sync"](
                    {"workspace_id": workspace_id, "root": str(local_root), "files": files}
                )
            assert list((root / workspace_id).iterdir()) == []

        cred_root = tmp_path / "credentials"
        cred_root.mkdir()
        (cred_root / "admin-key").write_text("secret", encoding="utf-8")
        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": workspace_id, "root": str(cred_root), "files": ["admin-key"]}
            )
        assert list((root / workspace_id).iterdir()) == []

        aws_root = tmp_path / ".aws"
        aws_root.mkdir()
        (aws_root / "project.txt").write_text("x", encoding="utf-8")
        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": workspace_id, "root": str(aws_root), "files": ["project.txt"]}
            )
        assert list((root / workspace_id).iterdir()) == []

        real_root = tmp_path / "real"
        real_root.mkdir()
        (real_root / "good.txt").write_text("good\n", encoding="utf-8")
        link_root = tmp_path / "link"
        os.symlink(real_root, link_root)
        with pytest.raises(ToolError):
            funcs["workspace_sync"](
                {"workspace_id": workspace_id, "root": str(link_root), "files": ["good.txt"]}
            )
        assert list((root / workspace_id).iterdir()) == []

        headers = {"Authorization": f"Bearer {token}"}
        for rel, code in (("credentials/admin-key", "reserved_path"), (".env.local", "sensitive_file")):
            direct = tc.post(
                f"/v1/agy/workspaces/{workspace_id}/sync",
                headers=headers,
                json={"files": [{"path": rel, "data": ""}]},
            )
            assert direct.status_code == 400
            assert direct.json()["error"]["code"] == code
        assert list((root / workspace_id).iterdir()) == []

        synced = funcs["workspace_sync"](
            {"workspace_id": workspace_id, "root": str(local_root), "files": ["good.txt"]}
        )
        assert synced["workspace_id"] == workspace_id
        assert Path(synced["cwd"], "good.txt").read_text(encoding="utf-8") == "good\n"
        method, path, sync_body = captured[-1]
        assert method == "POST" and path.endswith("/sync")
        assert isinstance(sync_body, dict)
        assert "root" not in sync_body
        assert str(local_root) not in json.dumps(sync_body, ensure_ascii=False)


def test_download_digest_three_way_and_server_reread(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routers.agy_workspaces as router_module

    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    (local_root / "good.txt").write_text("good\n", encoding="utf-8")
    data_b64 = base64.b64encode(b"good\n").decode("ascii")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        workspace_id = funcs["workspace_create"]({})["workspace_id"]
        synced = funcs["workspace_sync"](
            {"workspace_id": workspace_id, "root": str(local_root), "files": ["good.txt"]}
        )
        diff = funcs["workspace_diff"]({"workspace_id": workspace_id})
        digest = diff["digest"]

        _, bad_return_funcs = k11s_workspaces.register(
            lambda method, path, body=None: {
                "digest": "0" * 64,
                "files": [{"path": "good.txt", "data": data_b64}],
            },
            ToolError,
        )
        dest_bad_return = tmp_path / "dest_bad_return"
        with pytest.raises(ToolError):
            bad_return_funcs["workspace_download"](
                {"workspace_id": workspace_id, "destination": str(dest_bad_return), "digest": digest}
            )
        assert not dest_bad_return.exists()

        tampered_b64 = base64.b64encode(b"evil\n").decode("ascii")
        _, tampered_funcs = k11s_workspaces.register(
            lambda method, path, body=None: {
                "digest": digest,
                "files": [{"path": "good.txt", "data": tampered_b64}],
            },
            ToolError,
        )
        dest_tampered = tmp_path / "dest_tampered"
        with pytest.raises(ToolError):
            tampered_funcs["workspace_download"](
                {"workspace_id": workspace_id, "destination": str(dest_tampered), "digest": digest}
            )
        assert not dest_tampered.exists()

        original_read = router_module._read_work_file

        def tamper_read(base_fd, rel, limit):
            return original_read(base_fd, rel, limit) + b"x"

        with monkeypatch.context() as mp:
            mp.setattr(router_module, "_read_work_file", tamper_read)
            resp = tc.post(
                f"/v1/agy/workspaces/{workspace_id}/download",
                headers=headers,
                json={"digest": digest},
            )
            assert resp.status_code == 409
            assert resp.json()["error"]["code"] == "workspace_changed"

        work = Path(synced["cwd"])
        (work / "good.txt").write_text("changed\n", encoding="utf-8")
        diff2 = funcs["workspace_diff"]({"workspace_id": workspace_id})
        with monkeypatch.context() as mp:
            mp.setattr(router_module, "_read_work_file", tamper_read)
            resp = tc.get(f"/v1/agy/workspaces/{workspace_id}/diff", headers=headers)
            assert resp.status_code == 409
            assert resp.json()["error"]["code"] == "workspace_changed"

        dest_ok = tmp_path / "dest_ok"
        info = funcs["workspace_download"](
            {"workspace_id": workspace_id, "destination": str(dest_ok), "digest": diff2["digest"]}
        )
        assert info["digest"] == diff2["digest"]
        assert (dest_ok / "good.txt").read_text(encoding="utf-8") == "changed\n"


def test_cleanup_confirm_strict_bool(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        created = tc.post("/v1/agy/workspaces", headers=headers)
        assert created.status_code == 200
        workspace_id = created.json()["workspace_id"]
        diff = tc.get(f"/v1/agy/workspaces/{workspace_id}/diff", headers=headers)
        digest = diff.json()["digest"]

        for payload in ({"confirm": 1, "digest": digest}, {"confirm": "true", "digest": digest}):
            resp = tc.post(
                f"/v1/agy/workspaces/{workspace_id}/cleanup", headers=headers, json=payload
            )
            assert resp.status_code == 422
            assert resp.json()["error"]["code"] == "validation_error"
        false_resp = tc.post(
            f"/v1/agy/workspaces/{workspace_id}/cleanup",
            headers=headers,
            json={"confirm": False, "digest": digest},
        )
        assert false_resp.status_code == 409
        assert false_resp.json()["error"]["code"] == "confirmation_required"
        ok = tc.post(
            f"/v1/agy/workspaces/{workspace_id}/cleanup",
            headers=headers,
            json={"confirm": True, "digest": digest},
        )
        assert ok.status_code == 200
        assert ok.json()["removed"] is True
