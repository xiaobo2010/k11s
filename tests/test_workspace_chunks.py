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
_SPEC = importlib.util.spec_from_file_location("k11s_workspaces_chunks", _MODULE_PATH)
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


def _tools(tc: TestClient, token: str, wrapper=None):
    base = _adapter(tc, token)
    request_json = wrapper(base) if wrapper else base
    return k11s_workspaces.register(request_json, ToolError)


def _digest(entries: dict[str, tuple[int, str]]) -> str:
    digest = hashlib.sha256()
    for path in sorted(entries):
        size, sha = entries[path]
        digest.update(path.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\x00")
        digest.update(sha.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _pattern(size: int) -> bytes:
    block = b"0123456789abcdef"
    return (block * ((size + len(block) - 1) // len(block)))[:size]


def _staged(root: Path) -> list[str]:
    staging = root / ".meta" / "staging"
    if not staging.exists():
        return []
    return sorted(os.listdir(staging))


def _init_payload(files: dict[str, bytes]) -> tuple[list[dict[str, object]], str]:
    specs = [
        {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for path, data in sorted(files.items())
    ]
    entries = {item["path"]: (item["size"], item["sha256"]) for item in specs}
    return specs, _digest(entries)


def test_chunked_sync_diff_download_boundary_success(settings: Settings, tmp_path: Path) -> None:
    chunk = k11s_workspaces.CHUNK_BYTES
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    (local_root / "nested").mkdir(parents=True)
    data_map = {
        "empty.bin": b"",
        "nested/one_minus.bin": _pattern(chunk - 1),
        "nested/exact.bin": _pattern(chunk),
        "nested/plus.bin": _pattern(chunk + 1),
        "multi.bin": _pattern(2 * chunk + 123),
    }
    for rel, data in data_map.items():
        (local_root / rel).write_bytes(data)

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-chunks", scopes=["agy"])
        captured: list[tuple[str, str, object]] = []

        def wrap(base):
            def capture(method: str, path: str, body=None):
                captured.append((method, path, body))
                return base(method, path, body)

            return capture

        _, funcs = _tools(tc, token, wrap)
        wid = funcs["workspace_create"]({})["workspace_id"]
        synced = funcs["workspace_sync"](
            {"workspace_id": wid, "root": str(local_root), "files": sorted(data_map)}
        )
        entries = {
            rel: (len(data), hashlib.sha256(data).hexdigest())
            for rel, data in data_map.items()
        }
        assert synced["digest"] == _digest(entries)
        paths = [path for _method, path, _body in captured]
        assert any(path.endswith("/sync/init") for path in paths)
        assert any(path.endswith("/sync/chunk") for path in paths)
        assert any(path.endswith("/sync/commit") for path in paths)
        assert not any(path.endswith("/sync") for path in paths)
        chunk_bodies = [
            body for _method, path, body in captured
            if path.endswith("/sync/chunk") and isinstance(body, dict)
        ]
        assert chunk_bodies
        assert all(len(body["data"]) < 2 * 1024 * 1024 for body in chunk_bodies)
        decoded_lengths = [len(base64.b64decode(body["data"])) for body in chunk_bodies]
        assert max(decoded_lengths) == chunk
        assert set(decoded_lengths) <= {chunk, 123, chunk - 1, 1}
        assert _staged(root) == []
        workspace_dir = root / wid
        work = workspace_dir / "work"
        baseline = workspace_dir / "baseline"
        assert stat.S_IMODE(os.stat(workspace_dir).st_mode) == 0o2710
        assert stat.S_IMODE(os.stat(work).st_mode) == 0o2770
        assert stat.S_IMODE(os.stat(baseline).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(work / "multi.bin").st_mode) == 0o660
        assert stat.S_IMODE(os.stat(baseline / "multi.bin").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(work / "nested").st_mode) == 0o2770
        assert stat.S_IMODE(os.stat(baseline / "nested").st_mode) == 0o700
        for rel, data in data_map.items():
            assert (work / rel).read_bytes() == data
            assert (baseline / rel).read_bytes() == data

        (work / "nested" / "plus.bin").write_bytes(_pattern(chunk + 2))
        (work / "added.txt").write_text("added\n", encoding="utf-8")
        diff = funcs["workspace_diff"]({"workspace_id": wid})
        assert diff["synced"] is True
        assert [item["path"] for item in diff["modified"]] == ["nested/plus.bin"]
        assert [item["path"] for item in diff["added"]] == ["added.txt"]
        assert "skipped" in diff["modified"][0]["diff"]

        dest = tmp_path / "downloaded"
        info = funcs["workspace_download"](
            {"workspace_id": wid, "destination": str(dest), "digest": diff["digest"]}
        )
        assert info["path"] == str(dest)
        assert info["digest"] == diff["digest"]
        assert info["files"] == len(data_map) + 1
        download_chunks = [
            body for _method, path, body in captured
            if path.endswith("/download/chunk") and isinstance(body, dict)
        ]
        assert len(download_chunks) > 1
        assert (dest / "nested" / "plus.bin").read_bytes() == _pattern(chunk + 2)
        assert (dest / "added.txt").read_text(encoding="utf-8") == "added\n"
        for rel, data in data_map.items():
            if rel == "nested/plus.bin":
                continue
            assert (dest / rel).read_bytes() == data

        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": diff["digest"]}
        )
        assert not workspace_dir.exists()
        assert _staged(root) == []
        locks = root / ".meta" / "locks"
        assert not locks.exists() or os.listdir(locks) == []


def test_chunk_errors_idempotent_retry_and_cleanup(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    data = b"abcdefghij"
    files = {"a.bin": data}
    specs, digest = _init_payload(files)

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-err", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        base = f"/v1/agy/workspaces/{wid}"

        def init():
            resp = tc.post(f"{base}/sync/init", headers=headers, json={"files": specs, "digest": digest})
            assert resp.status_code == 200, resp.text
            return resp.json()["upload_id"]

        def send(upload_id: str, offset: int, payload: bytes, sha: str | None = None):
            return tc.post(
                f"{base}/sync/chunk",
                headers=headers,
                json={
                    "upload_id": upload_id,
                    "path": "a.bin",
                    "offset": offset,
                    "data": _b64(payload),
                    "sha256": sha if sha is not None else hashlib.sha256(payload).hexdigest(),
                },
            )

        uid = init()
        assert len(_staged(root)) == 1
        bad_sha = send(uid, 0, data[:5], "0" * 64)
        assert bad_sha.status_code == 409
        assert bad_sha.json()["error"]["code"] == "chunk_digest_mismatch"
        assert _staged(root) == []
        assert list((root / wid).iterdir()) == []

        uid = init()
        first = send(uid, 0, data[:5])
        assert first.status_code == 200
        bad_content = send(uid, 5, data[5:9] + b"X")
        assert bad_content.status_code == 409
        assert bad_content.json()["error"]["code"] == "digest_mismatch"
        assert _staged(root) == []
        assert list((root / wid).iterdir()) == []

        uid = init()
        assert send(uid, 0, data[:5]).status_code == 200
        gap = send(uid, 7, b"xyz")
        assert gap.status_code == 409
        assert gap.json()["error"]["code"] == "chunk_offset_mismatch"
        assert _staged(root) == []

        uid = init()
        assert send(uid, 0, data[:5]).status_code == 200
        retry = send(uid, 0, data[:5])
        assert retry.status_code == 200
        assert retry.json()["offset"] == 5
        rest = send(uid, 5, data[5:])
        assert rest.status_code == 200
        assert rest.json()["complete"] is True
        commit_bad = tc.post(
            f"{base}/sync/commit",
            headers=headers,
            json={"upload_id": uid, "digest": "0" * 64},
        )
        assert commit_bad.status_code == 409
        assert commit_bad.json()["error"]["code"] == "digest_mismatch"
        assert _staged(root) == []
        assert list((root / wid).iterdir()) == []

        uid = init()
        assert send(uid, 0, data[:5]).status_code == 200
        assert send(uid, 5, data[5:]).status_code == 200
        committed = tc.post(
            f"{base}/sync/commit",
            headers=headers,
            json={"upload_id": uid, "digest": digest},
        )
        assert committed.status_code == 200, committed.text
        assert Path(committed.json()["cwd"], "a.bin").read_bytes() == data
        assert _staged(root) == []

        diff = funcs["workspace_diff"]({"workspace_id": wid})
        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": diff["digest"]}
        )
        assert not (root / wid).exists()


def test_chunk_init_rejects_over_limit_files_and_bad_paths(settings: Settings, tmp_path: Path) -> None:
    root = _make_root(tmp_path)
    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-limit", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        base = f"/v1/agy/workspaces/{wid}"

        huge_size = k11s_workspaces.MAX_WORKSPACE_BYTES + 1
        huge_digest = _digest({"huge.bin": (huge_size, "a" * 64)})
        huge = tc.post(
            f"{base}/sync/init",
            headers=headers,
            json={
                "files": [{"path": "huge.bin", "size": huge_size, "sha256": "a" * 64}],
                "digest": huge_digest,
            },
        )
        assert huge.status_code == 413
        assert huge.json()["error"]["code"] == "payload_too_large"
        assert _staged(root) == []

        too_many_files = [
            {"path": f"f{i}.txt", "size": 0, "sha256": hashlib.sha256(b"").hexdigest()}
            for i in range(k11s_workspaces.MAX_WORKSPACE_FILES + 1)
        ]
        too_many = tc.post(
            f"{base}/sync/init",
            headers=headers,
            json={"files": too_many_files, "digest": "0" * 64},
        )
        assert too_many.status_code == 413
        assert too_many.json()["error"]["code"] == "too_many_files"
        assert _staged(root) == []

        for path, code in ((".env", "sensitive_file"), ("credentials/key", "reserved_path"), ("../x", "invalid_path")):
            specs, digest = _init_payload({path: b"x"})
            resp = tc.post(
                f"{base}/sync/init",
                headers=headers,
                json={"files": specs, "digest": digest},
            )
            assert resp.status_code == 400
            assert resp.json()["error"]["code"] == code
            assert _staged(root) == []

        conflict_specs = [
            {"path": "a", "size": 1, "sha256": "a" * 64},
            {"path": "a/b", "size": 1, "sha256": "a" * 64},
        ]
        conflict = tc.post(
            f"{base}/sync/init",
            headers=headers,
            json={"files": conflict_specs, "digest": "0" * 64},
        )
        assert conflict.status_code == 400
        assert conflict.json()["error"]["code"] == "invalid_path"
        assert _staged(root) == []
        assert list((root / wid).iterdir()) == []

        empty_digest = hashlib.sha256(b"").hexdigest()
        cleaned = funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": empty_digest}
        )
        assert cleaned["removed"] is True


def test_client_over_limit_and_failed_chunk_aborts(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    (local_root / "big.bin").write_bytes(b"x" * 2048)
    (local_root / "small.txt").write_text("hello\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-client", scopes=["agy"])
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]

        with monkeypatch.context() as mp:
            mp.setattr(k11s_workspaces, "MAX_WORKSPACE_BYTES", 1024)
            with pytest.raises(ToolError):
                funcs["workspace_sync"](
                    {"workspace_id": wid, "root": str(local_root), "files": ["big.bin"]}
                )
        assert list((root / wid).iterdir()) == []
        assert _staged(root) == []

        calls: list[tuple[str, str, object]] = []

        def fake_request(method: str, path: str, body=None):
            calls.append((method, path, body))
            if path.endswith("/sync/init"):
                return {"workspace_id": wid, "upload_id": "b" * 32, "digest": body["digest"]}
            if path.endswith("/sync/chunk"):
                raise ToolError("network interrupted")
            if path.endswith("/sync/abort"):
                return {"workspace_id": wid, "removed": True}
            raise ToolError(f"unexpected {method} {path}")

        _, fake_funcs = k11s_workspaces.register(fake_request, ToolError)
        with monkeypatch.context() as mp:
            mp.setattr(k11s_workspaces, "MAX_DECODED_BYTES", 4)
            with pytest.raises(ToolError):
                fake_funcs["workspace_sync"](
                    {"workspace_id": wid, "root": str(local_root), "files": ["small.txt"]}
                )
        assert any(path.endswith("/sync/init") for _m, path, _b in calls)
        assert any(path.endswith("/sync/chunk") for _m, path, _b in calls)
        assert any(path.endswith("/sync/abort") for _m, path, _b in calls)

        empty_digest = hashlib.sha256(b"").hexdigest()
        funcs["workspace_cleanup"]({"workspace_id": wid, "confirm": True, "digest": empty_digest})
        assert not (root / wid).exists()


def test_staging_retry_cleanup_and_download_final_digest_cleanup(
    settings: Settings, tmp_path: Path
) -> None:
    root = _make_root(tmp_path)
    specs, digest = _init_payload({"a.bin": b"abcdefghij"})

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-stage", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        base = f"/v1/agy/workspaces/{wid}"

        def start_upload() -> str:
            resp = tc.post(f"{base}/sync/init", headers=headers, json={"files": specs, "digest": digest})
            assert resp.status_code == 200
            return resp.json()["upload_id"]

        first = start_upload()
        resp = tc.post(
            f"{base}/sync/chunk",
            headers=headers,
            json={
                "upload_id": first,
                "path": "a.bin",
                "offset": 0,
                "data": _b64(b"abcde"),
                "sha256": hashlib.sha256(b"abcde").hexdigest(),
            },
        )
        assert resp.status_code == 200
        assert len(_staged(root)) == 1
        second = start_upload()
        assert _staged(root) == [f"{wid}.{second}"]
        aborted = tc.post(
            f"{base}/sync/abort",
            headers=headers,
            json={"upload_id": second},
        )
        assert aborted.status_code == 200
        assert aborted.json()["removed"] is True
        assert _staged(root) == []

        third = start_upload()
        tc.post(
            f"{base}/sync/chunk",
            headers=headers,
            json={
                "upload_id": third,
                "path": "a.bin",
                "offset": 0,
                "data": _b64(b"abcde"),
                "sha256": hashlib.sha256(b"abcde").hexdigest(),
            },
        )
        empty_digest = hashlib.sha256(b"").hexdigest()
        cleaned = funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": empty_digest}
        )
        assert cleaned["removed"] is True
        assert _staged(root) == []
        assert not (root / wid).exists()
        locks = root / ".meta" / "locks"
        assert not locks.exists() or os.listdir(locks) == []

        local_root = tmp_path / "local"
        local_root.mkdir()
        (local_root / "good.txt").write_text("hello\n", encoding="utf-8")
        wid2 = funcs["workspace_create"]({})["workspace_id"]
        funcs["workspace_sync"](
            {"workspace_id": wid2, "root": str(local_root), "files": ["good.txt"]}
        )
        diff = funcs["workspace_diff"]({"workspace_id": wid2})
        wrong_dest = tmp_path / "wrong_digest"
        with pytest.raises(ToolError):
            funcs["workspace_download"](
                {"workspace_id": wid2, "destination": str(wrong_dest), "digest": "0" * 64}
            )
        assert not wrong_dest.exists()

        hello_sha = hashlib.sha256(b"hello").hexdigest()
        expected_digest = _digest({"x.txt": (5, hello_sha)})
        calls: list[tuple[str, str, object]] = []

        def fake_download(method: str, path: str, body=None):
            calls.append((method, path, body))
            if path.endswith("/download/init"):
                return {
                    "workspace_id": wid2,
                    "session_id": "a" * 32,
                    "digest": expected_digest,
                    "total_bytes": 5,
                    "total_files": 1,
                    "page": 0,
                    "next_page": None,
                    "files": [{"path": "x.txt", "size": 5, "sha256": hello_sha}],
                }
            if path.endswith("/download/chunk"):
                return {
                    "workspace_id": wid2,
                    "session_id": "a" * 32,
                    "path": "x.txt",
                    "size": 5,
                    "sha256": hello_sha,
                    "offset": 0,
                    "data": _b64(b"hellx"),
                    "next_offset": 5,
                    "eof": True,
                }
            if path.endswith("/download/finish"):
                return {"workspace_id": wid2, "removed": True}
            raise ToolError(f"unexpected {method} {path}")

        _, fake_funcs = k11s_workspaces.register(fake_download, ToolError)
        bad_dest = tmp_path / "bad_download"
        with pytest.raises(ToolError):
            fake_funcs["workspace_download"](
                {"workspace_id": wid2, "destination": str(bad_dest), "digest": expected_digest}
            )
        assert not bad_dest.exists()
        assert any(path.endswith("/download/finish") for _m, path, _b in calls)

        funcs["workspace_cleanup"](
            {"workspace_id": wid2, "confirm": True, "digest": diff["digest"]}
        )


def test_download_session_avoids_rescan_and_diff_skips_large_file(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routers.agy_workspaces as router_module

    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    payload = _pattern(router_module.IO_CHUNK_BYTES + 1024)
    (local_root / "big.bin").write_bytes(payload)

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-session", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        synced = funcs["workspace_sync"](
            {"workspace_id": wid, "root": str(local_root), "files": ["big.bin"]}
        )
        diff = funcs["workspace_diff"]({"workspace_id": wid})
        digest = diff["digest"]

        original_scan = router_module._scan_tree
        scan_calls = []

        def counting_scan(base_fd):
            scan_calls.append(1)
            return original_scan(base_fd)

        with monkeypatch.context() as mp:
            mp.setattr(router_module, "_scan_tree", counting_scan)
            init = tc.post(
                f"/v1/agy/workspaces/{wid}/download/init",
                headers=headers,
                json={"digest": digest},
            )
            assert init.status_code == 200, init.text
            body = init.json()
            session_id = body["session_id"]
            assert len(scan_calls) == 1
            assert body["total_files"] == 1
            assert body["files"][0]["path"] == "big.bin"
            manifest = tc.post(
                f"/v1/agy/workspaces/{wid}/download/manifest",
                headers=headers,
                json={"session_id": session_id, "page": 0},
            )
            assert manifest.status_code == 200
            first_chunk = tc.post(
                f"/v1/agy/workspaces/{wid}/download/chunk",
                headers=headers,
                json={"session_id": session_id, "path": "big.bin", "offset": 0},
            )
            assert first_chunk.status_code == 200, first_chunk.text
            decoded_first = base64.b64decode(first_chunk.json()["data"])
            assert len(decoded_first) == router_module.IO_CHUNK_BYTES
            second_chunk = tc.post(
                f"/v1/agy/workspaces/{wid}/download/chunk",
                headers=headers,
                json={
                    "session_id": session_id,
                    "path": "big.bin",
                    "offset": router_module.IO_CHUNK_BYTES,
                },
            )
            assert second_chunk.status_code == 200
            assert base64.b64decode(second_chunk.json()["data"]) == payload[router_module.IO_CHUNK_BYTES:]
            finish = tc.post(
                f"/v1/agy/workspaces/{wid}/download/finish",
                headers=headers,
                json={"session_id": session_id},
            )
            assert finish.status_code == 200
            assert len(scan_calls) == 1

        work = Path(synced["cwd"])
        (work / "big.bin").write_bytes(_pattern(router_module.MAX_DIFF_FILE_BYTES + 100))

        def forbidden_read(base_fd, rel, limit):
            raise AssertionError("large modified file should not be read for diff")

        with monkeypatch.context() as mp:
            mp.setattr(router_module, "_read_work_file", forbidden_read)
            large_diff = funcs["workspace_diff"]({"workspace_id": wid})
        assert [item["path"] for item in large_diff["modified"]] == ["big.bin"]
        assert "skipped" in large_diff["modified"][0]["diff"]
        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": large_diff["digest"]}
        )


def _choose_alternate_gid() -> int:
    egid = os.getegid()
    for gid in os.getgroups():
        if gid != egid:
            return gid
    return egid


def _assert_published_gid_modes(root: Path, wid: str, gid: int) -> None:
    workspace = root / wid
    work = workspace / "work"
    baseline = workspace / "baseline"
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o2750
    assert os.stat(root).st_gid == gid
    assert stat.S_IMODE(os.stat(workspace).st_mode) == 0o2710
    assert os.stat(workspace).st_gid == gid
    assert stat.S_IMODE(os.stat(work).st_mode) == 0o2770
    assert stat.S_IMODE(os.stat(baseline).st_mode) == 0o700
    assert os.stat(work).st_gid == gid
    assert os.stat(baseline).st_gid == gid
    assert stat.S_IMODE(os.stat(workspace / "manifest.json").st_mode) == 0o600
    for path in [workspace, work, baseline, workspace / "manifest.json"]:
        assert os.stat(path).st_gid == gid, path
    for path in work.rglob("*"):
        st = os.lstat(path)
        assert st.st_gid == gid, path
        assert stat.S_IMODE(st.st_mode) == (0o2770 if stat.S_ISDIR(st.st_mode) else 0o660), path
    for path in baseline.rglob("*"):
        st = os.lstat(path)
        assert st.st_gid == gid, path
        assert stat.S_IMODE(st.st_mode) == (0o700 if stat.S_ISDIR(st.st_mode) else 0o600), path
    for rel in (".meta", ".meta/locks", ".meta/staging"):
        private = root / rel
        if private.exists():
            st = os.stat(private)
            assert st.st_gid == gid, private
            assert stat.S_IMODE(st.st_mode) & 0o077 == 0, private


def test_published_tree_gid_matches_root_for_small_and_chunk_sync(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_gid = _choose_alternate_gid()
    root = _make_root(tmp_path)
    try:
        os.chown(root, -1, target_gid)
    except PermissionError:
        target_gid = os.getegid()
    os.chmod(root, 0o2750)
    local_root = tmp_path / "local"
    (local_root / "sub").mkdir(parents=True)
    (local_root / "sub" / "a.txt").write_text("small\n", encoding="utf-8")
    (local_root / "b.txt").write_text("b\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-gid", scopes=["agy"])
        captured: list[str] = []

        def wrap(base):
            def capture(method: str, path: str, body=None):
                captured.append(path)
                return base(method, path, body)

            return capture

        _, funcs = _tools(tc, token, wrap)
        wid = funcs["workspace_create"]({})["workspace_id"]
        synced = funcs["workspace_sync"](
            {"workspace_id": wid, "root": str(local_root), "files": ["sub/a.txt", "b.txt"]}
        )
        assert Path(synced["cwd"], "sub", "a.txt").read_text(encoding="utf-8") == "small\n"
        assert not any(path.endswith("/sync/init") for path in captured)
        _assert_published_gid_modes(root, wid, target_gid)
        diff = funcs["workspace_diff"]({"workspace_id": wid})
        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": diff["digest"]}
        )

        chunk_root = tmp_path / "local_chunk"
        (chunk_root / "deep").mkdir(parents=True)
        (chunk_root / "deep" / "big.txt").write_text("x" * 128, encoding="utf-8")
        (chunk_root / "top.txt").write_text("top\n", encoding="utf-8")
        captured.clear()
        with monkeypatch.context() as mp:
            mp.setattr(k11s_workspaces, "MAX_DECODED_BYTES", 8)
            wid2 = funcs["workspace_create"]({})["workspace_id"]
            synced2 = funcs["workspace_sync"](
                {
                    "workspace_id": wid2,
                    "root": str(chunk_root),
                    "files": ["deep/big.txt", "top.txt"],
                }
            )
        assert any(path.endswith("/sync/init") for path in captured)
        assert any(path.endswith("/sync/chunk") for path in captured)
        assert any(path.endswith("/sync/commit") for path in captured)
        assert Path(synced2["cwd"], "deep", "big.txt").read_text(encoding="utf-8") == "x" * 128
        _assert_published_gid_modes(root, wid2, target_gid)
        diff2 = funcs["workspace_diff"]({"workspace_id": wid2})
        funcs["workspace_cleanup"](
            {"workspace_id": wid2, "confirm": True, "digest": diff2["digest"]}
        )
        assert _staged(root) == []
        for rel in (".meta", ".meta/locks", ".meta/staging"):
            private = root / rel
            if private.exists():
                st = os.stat(private)
                assert st.st_gid == target_gid
                assert stat.S_IMODE(st.st_mode) & 0o077 == 0


def test_download_session_sliding_ttl_and_thread_safe_store(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.routers.agy_workspaces as router_module
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    state = SimpleNamespace()
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    def get_store(_index):
        return router_module._session_store(request)

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(get_store, range(64)))
    assert len({id(lock) for lock, _sessions in results}) == 1
    assert len({id(sessions) for _lock, sessions in results}) == 1
    lock, sessions = results[0]
    assert router_module._session_store(request) == (lock, sessions)

    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    (local_root / "ok.txt").write_text("ok\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-ttl", scopes=["agy"])
        headers = {"Authorization": f"Bearer {token}"}
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        funcs["workspace_sync"](
            {"workspace_id": wid, "root": str(local_root), "files": ["ok.txt"]}
        )
        diff = funcs["workspace_diff"]({"workspace_id": wid})
        digest = diff["digest"]
        base = f"/v1/agy/workspaces/{wid}"

        clock = [1000.0]
        monkeypatch.setattr(router_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        init = tc.post(f"{base}/download/init", headers=headers, json={"digest": digest})
        assert init.status_code == 200, init.text
        session_id = init.json()["session_id"]

        clock[0] += 200.0
        manifest = tc.post(
            f"{base}/download/manifest",
            headers=headers,
            json={"session_id": session_id, "page": 0},
        )
        assert manifest.status_code == 200, manifest.text
        clock[0] += 200.0
        chunk = tc.post(
            f"{base}/download/chunk",
            headers=headers,
            json={"session_id": session_id, "path": "ok.txt", "offset": 0},
        )
        assert chunk.status_code == 200, chunk.text
        clock[0] += 200.0
        manifest_again = tc.post(
            f"{base}/download/manifest",
            headers=headers,
            json={"session_id": session_id, "page": 0},
        )
        assert manifest_again.status_code == 200, manifest_again.text
        assert clock[0] - 1000.0 == 600.0

        clock[0] += 300.5
        expired = tc.post(
            f"{base}/download/manifest",
            headers=headers,
            json={"session_id": session_id, "page": 0},
        )
        assert expired.status_code == 404
        assert expired.json()["error"]["code"] == "download_session_not_found"

        fresh = tc.post(f"{base}/download/init", headers=headers, json={"digest": digest})
        assert fresh.status_code == 200
        fresh_id = fresh.json()["session_id"]
        clock[0] += 300.5
        gone = tc.post(
            f"{base}/download/manifest",
            headers=headers,
            json={"session_id": fresh_id, "page": 0},
        )
        assert gone.status_code == 404
        assert gone.json()["error"]["code"] == "download_session_not_found"
        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": digest}
        )


def test_workspace_diff_pagination_bounded_and_small_format_preserved(
    settings: Settings, tmp_path: Path
) -> None:
    root = _make_root(tmp_path)
    local_root = tmp_path / "local"
    local_root.mkdir()
    (local_root / "base.txt").write_text("base\n", encoding="utf-8")

    with _workspace_client(settings, root) as tc:
        db: Database = tc.app.state.db
        _, token = make_key(db, name="agy-pages", scopes=["agy"])
        _, funcs = _tools(tc, token)
        wid = funcs["workspace_create"]({})["workspace_id"]
        synced = funcs["workspace_sync"](
            {"workspace_id": wid, "root": str(local_root), "files": ["base.txt"]}
        )
        small = funcs["workspace_diff"]({"workspace_id": wid})
        assert "paged" not in small and "next_cursor" not in small
        assert set(small) >= {
            "workspace_id",
            "synced",
            "baseline_digest",
            "digest",
            "added",
            "modified",
            "deleted",
        }

        work = Path(synced["cwd"])
        added_paths = []
        for index in range(400):
            name = f"f{index:03d}_" + "x" * 140 + ".txt"
            (work / name).write_text("z", encoding="utf-8")
            added_paths.append(name)

        first = funcs["workspace_diff"]({"workspace_id": wid})
        assert first["paged"] is True
        assert first["has_more"] is True
        assert first["digest"]
        assert first["total"] == {"added": 400, "modified": 0, "deleted": 0, "entries": 400}
        assert first["next_cursor"]

        def check_page(page):
            text = json.dumps(page, ensure_ascii=False, indent=1)
            assert len(text) <= k11s_workspaces.MAX_DIFF_OUTPUT_CHARS
            assert len(text) < 60000
            assert page["digest"] == first["digest"]
            assert "total" in page and "has_more" in page
            assert "next_cursor" in page and "next_page" in page
            return [item["path"] for item in page["added"]]

        seen = []
        page = first
        count = 0
        while True:
            count += 1
            assert count < 50
            seen.extend(check_page(page))
            if not page["has_more"]:
                assert page["next_cursor"] is None
                break
            page = funcs["workspace_diff"](
                {"workspace_id": wid, "cursor": page["next_cursor"]}
            )
        assert sorted(seen) == sorted(added_paths)

        by_page = []
        page = funcs["workspace_diff"]({"workspace_id": wid, "page": 0})
        count = 0
        while True:
            count += 1
            assert count < 50
            by_page.extend(check_page(page))
            if not page["has_more"]:
                break
            assert page["next_page"] == page["page"] + 1
            page = funcs["workspace_diff"]({"workspace_id": wid, "page": page["next_page"]})
        assert sorted(by_page) == sorted(added_paths)

        second = funcs["workspace_diff"]({"workspace_id": wid, "page": 1})
        assert second["page"] == 1
        assert second["digest"] == first["digest"]
        with pytest.raises(ToolError):
            funcs["workspace_diff"]({"workspace_id": wid, "cursor": "not-a-cursor"})
        with pytest.raises(ToolError):
            funcs["workspace_diff"]({"workspace_id": wid, "page": -1})
        funcs["workspace_cleanup"](
            {"workspace_id": wid, "confirm": True, "digest": first["digest"]}
        )
