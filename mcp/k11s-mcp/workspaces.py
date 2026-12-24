from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import json
import os
import re
import shutil
import stat
import urllib.parse

MAX_DECODED_BYTES = 2 * 1024 * 1024
MAX_FILES = 256
MAX_WORKSPACE_BYTES = 10 * 1024 * 1024 * 1024
MAX_WORKSPACE_FILES = 2048
CHUNK_BYTES = 1024 * 1024
MAX_CHUNK_BYTES = 2 * 1024 * 1024
IO_CHUNK_BYTES = 1024 * 1024
MAX_PATH_BYTES = 1024
_MAX_B64_CHARS = ((MAX_DECODED_BYTES + 2) // 3) * 4 + 8
_MAX_CHUNK_B64_CHARS = ((MAX_CHUNK_BYTES + 2) // 3) * 4 + 8
MAX_DIFF_OUTPUT_CHARS = 45000
_DIFF_PAGE_ESTIMATE = 36000
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_RESERVED_COMPONENTS = {
    ".git",
    ".ssh",
    ".aws",
    ".gnupg",
    ".gemini",
    ".kube",
    ".azure",
    ".docker",
    ".password-store",
    "credentials",
}
_SENSITIVE_NAMES = {
    ".env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".htpasswd",
    "credentials.json",
    "service.json",
    "authorized_keys",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
}
_SENSITIVE_PREFIXES = ("id_rsa.", "id_dsa.", "id_ecdsa.", "id_ed25519.")
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".kdbx", ".jks")
_BASE_PATH = "/v1/agy/workspaces"


def _is_sensitive_name(low):
    if low in _SENSITIVE_NAMES or low.startswith(".env"):
        return True
    if low.startswith(_SENSITIVE_PREFIXES):
        return True
    return low.endswith(_SENSITIVE_SUFFIXES)


def _validate_rel_path(raw, error_cls):
    if not isinstance(raw, str) or not raw:
        raise error_cls("文件路径不能为空")
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise error_cls("文件路径编码非法") from exc
    if len(encoded) > MAX_PATH_BYTES:
        raise error_cls("文件路径过长")
    if raw.startswith("/") or "\\" in raw or "\x00" in raw:
        raise error_cls(f"非法文件路径: {raw}")
    for part in raw.split("/"):
        if part in ("", ".", ".."):
            raise error_cls(f"非法文件路径: {raw}")
        if any(ord(ch) < 32 for ch in part):
            raise error_cls(f"非法文件路径: {raw}")
        low = part.lower()
        if low in _RESERVED_COMPONENTS:
            raise error_cls(f"禁止同步保留目录: {raw}")
        if _is_sensitive_name(low):
            raise error_cls(f"禁止同步敏感文件: {raw}")
    return raw


def _require_str(args, name, error_cls):
    value = args.get(name)
    if not isinstance(value, str) or not value:
        raise error_cls(f"{name} 必须是非空字符串")
    return value


def _workspace_path(workspace_id):
    return f"{_BASE_PATH}/{urllib.parse.quote(workspace_id, safe='')}"


def _open_local_file(root_fd, rel, error_cls):
    parts = rel.split("/")
    current_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current_fd)
            except OSError as exc:
                raise error_cls(f"无法安全进入本地目录 {rel}: {exc}") from exc
            os.close(current_fd)
            current_fd = next_fd
        try:
            return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current_fd)
        except OSError as exc:
            raise error_cls(f"无法读取本地文件 {rel}: {exc}") from exc
    finally:
        os.close(current_fd)


def _open_local_root(path, error_cls):
    try:
        root_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise error_cls(f"无法打开本地根目录: {exc}") from exc
    try:
        st = os.fstat(root_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise error_cls("root 必须是目录")
        return root_fd
    except Exception:
        os.close(root_fd)
        raise


def _check_local_root(expanded, error_cls):
    path = os.path.abspath(expanded)
    current = os.sep
    for part in [item for item in path.split(os.sep) if item]:
        low = part.lower()
        if low in _RESERVED_COMPONENTS or _is_sensitive_name(low):
            raise error_cls(f"本地 root 或其祖先包含禁止组件: {part}")
        current = os.path.join(current, part)
        try:
            st = os.lstat(current)
        except OSError as exc:
            raise error_cls(f"无法访问本地路径: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise error_cls(f"本地 root 及其祖先不允许符号链接: {current}")
    return path


def _read_exact(fd, count, error_cls, path):
    chunks = []
    remaining = count
    while remaining > 0:
        chunk = os.read(fd, min(IO_CHUNK_BYTES, remaining))
        if not chunk:
            raise error_cls(f"本地文件在上传过程中发生变化: {path}")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _scan_snapshot(root, files, error_cls):
    if not isinstance(root, str) or not root:
        raise error_cls("root 必须是非空字符串")
    expanded = os.path.expanduser(root)
    if not os.path.isabs(expanded):
        raise error_cls("root 必须是绝对路径")
    root_path = _check_local_root(expanded, error_cls)
    try:
        root_stat = os.lstat(root_path)
    except OSError as exc:
        raise error_cls(f"无法访问本地根目录: {exc}") from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise error_cls("root 必须是目录")
    if not isinstance(files, list):
        raise error_cls("files 必须是相对文件路径列表")
    if len(files) > MAX_WORKSPACE_FILES:
        raise error_cls(f"文件数量超过限制 {MAX_WORKSPACE_FILES}")
    root_fd = _open_local_root(root_path, error_cls)
    seen = set()
    records = []
    total = 0
    small_total = 0
    small_possible = len(files) <= MAX_FILES
    try:
        for raw in files:
            if not isinstance(raw, str):
                raise error_cls("files 只能包含字符串")
            path = _validate_rel_path(raw, error_cls)
            if path in seen:
                raise error_cls(f"重复文件路径: {path}")
            seen.add(path)
            fd = _open_local_file(root_fd, path, error_cls)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise error_cls(f"不是普通文件: {path}")
                if st.st_nlink != 1:
                    raise error_cls(f"不允许硬链接: {path}")
                hasher = hashlib.sha256()
                size = 0
                chunks = [] if small_possible else None
                while True:
                    chunk = os.read(fd, IO_CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    total += len(chunk)
                    if total > MAX_WORKSPACE_BYTES:
                        raise error_cls("快照逻辑总量超过 10 GiB 限制")
                    hasher.update(chunk)
                    if chunks is not None:
                        if size > MAX_DECODED_BYTES or small_total + size > MAX_DECODED_BYTES:
                            chunks = None
                            small_possible = False
                        else:
                            chunks.append(chunk)
                data = b"".join(chunks) if chunks is not None else None
                if data is not None:
                    small_total += size
            finally:
                os.close(fd)
            records.append((path, size, hasher.hexdigest(), data))
    finally:
        os.close(root_fd)
    for path, _size, _sha, _data in records:
        parts = path.split("/")
        for index in range(1, len(parts)):
            if "/".join(parts[:index]) in seen:
                raise error_cls(f"文件路径与目录冲突: {path}")
    if len(records) > MAX_FILES:
        small_possible = False
    if small_possible and any(record[3] is None for record in records):
        small_possible = False
    return root_path, records, small_possible


def _prepare_destination(raw, error_cls):
    if not isinstance(raw, str) or not raw:
        raise error_cls("destination 必须是非空字符串")
    expanded = os.path.expanduser(raw)
    if not os.path.isabs(expanded):
        raise error_cls("destination 必须是绝对路径")
    dest = os.path.normpath(expanded)
    if dest == "/":
        raise error_cls("destination 不能是根目录")
    if os.path.lexists(dest):
        raise error_cls(f"destination 已存在，拒绝覆盖: {dest}")
    parent = os.path.dirname(dest)
    try:
        parent_stat = os.lstat(parent)
    except OSError as exc:
        raise error_cls(f"destination 父目录不可用: {exc}") from exc
    if stat.S_ISLNK(parent_stat.st_mode) or not stat.S_ISDIR(parent_stat.st_mode):
        raise error_cls("destination 父目录必须是真实目录")
    return dest


def _write_local_chunk(fd, data, error_cls):
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise error_cls("写入目标文件失败")
        view = view[written:]


def _open_dest_rel_file(base_fd, rel, error_cls):
    parts = rel.split("/")
    current_fd = os.dup(base_fd)
    try:
        for part in parts[:-1]:
            try:
                os.mkdir(part, 0o700, dir_fd=current_fd)
            except FileExistsError:
                pass
            except OSError as exc:
                raise error_cls(f"无法创建目标目录 {rel}: {exc}") from exc
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current_fd)
            except OSError as exc:
                raise error_cls(f"无法进入目标目录 {rel}: {exc}") from exc
            os.close(current_fd)
            current_fd = next_fd
        try:
            fd = os.open(
                parts[-1],
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=current_fd,
            )
        except OSError as exc:
            raise error_cls(f"无法写入目标文件 {rel}: {exc}") from exc
        try:
            os.fchmod(fd, 0o600)
        except Exception:
            os.close(fd)
            raise
        return fd
    finally:
        os.close(current_fd)


def _snapshot_digest_entries(entries):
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


def _snapshot_digest(decoded):
    entries = {path: (len(data), hashlib.sha256(data).hexdigest()) for path, data in decoded}
    return _snapshot_digest_entries(entries)


def _create(args, request_json, error_cls):
    body = request_json("POST", _BASE_PATH, {})
    workspace_id = body.get("workspace_id") if isinstance(body, dict) else None
    if not isinstance(workspace_id, str) or not workspace_id:
        raise error_cls("网关未返回 workspace_id")
    return body


def _validate_sync_response(body, error_cls):
    cwd = body.get("cwd") if isinstance(body, dict) else None
    if not isinstance(cwd, str) or not cwd:
        raise error_cls("网关未返回工作区 cwd")
    return body


def _sync_large(root_path, workspace_id, records, digest, request_json, error_cls):
    wp = _workspace_path(workspace_id)
    entries = {path: (size, sha) for path, size, sha, _data in records}
    init_body = {
        "files": [
            {"path": path, "size": entries[path][0], "sha256": entries[path][1]}
            for path in sorted(entries)
        ],
        "digest": digest,
    }
    init = request_json("POST", f"{wp}/sync/init", init_body)
    if not isinstance(init, dict):
        raise error_cls("网关返回的分块上传初始化结果无效")
    upload_id = init.get("upload_id")
    if not isinstance(upload_id, str) or not upload_id:
        raise error_cls("网关未返回上传会话 ID")
    try:
        if init.get("digest") != digest:
            raise error_cls("网关返回的清单摘要与本地摘要不一致")
        root_fd = _open_local_root(root_path, error_cls)
        try:
            for path in sorted(entries):
                declared_size, declared_sha = entries[path]
                if declared_size == 0:
                    continue
                fd = _open_local_file(root_fd, path, error_cls)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                        raise error_cls(f"本地文件类型不安全: {path}")
                    if st.st_size != declared_size:
                        raise error_cls(f"本地文件在上传过程中发生变化: {path}")
                    hasher = hashlib.sha256()
                    offset = 0
                    while offset < declared_size:
                        want = min(CHUNK_BYTES, declared_size - offset)
                        data = _read_exact(fd, want, error_cls, path)
                        hasher.update(data)
                        chunk_sha = hashlib.sha256(data).hexdigest()
                        response = request_json(
                            "POST",
                            f"{wp}/sync/chunk",
                            {
                                "upload_id": upload_id,
                                "path": path,
                                "offset": offset,
                                "data": base64.b64encode(data).decode("ascii"),
                                "sha256": chunk_sha,
                            },
                        )
                        if not isinstance(response, dict):
                            raise error_cls("网关返回的分块上传结果无效")
                        if response.get("upload_id") != upload_id or response.get("path") != path:
                            raise error_cls("网关返回的分块上传归属不一致")
                        if response.get("offset") != offset + len(data):
                            raise error_cls("网关返回的分块偏移不一致")
                        if response.get("size") != declared_size:
                            raise error_cls("网关返回的分块文件大小不一致")
                        offset += len(data)
                    if os.read(fd, 1):
                        raise error_cls(f"本地文件在上传过程中发生变化: {path}")
                    if hasher.hexdigest() != declared_sha:
                        raise error_cls(f"本地文件在上传过程中发生变化: {path}")
                finally:
                    os.close(fd)
        finally:
            os.close(root_fd)
        body = request_json("POST", f"{wp}/sync/commit", {"upload_id": upload_id, "digest": digest})
    except BaseException:
        try:
            request_json("POST", f"{wp}/sync/abort", {"upload_id": upload_id})
        except Exception:
            pass
        raise
    return _validate_sync_response(body, error_cls)


def _sync(args, request_json, error_cls):
    workspace_id = _require_str(args, "workspace_id", error_cls)
    root = _require_str(args, "root", error_cls)
    files = args.get("files")
    root_path, records, small_possible = _scan_snapshot(root, files, error_cls)
    if small_possible:
        encoded = [
            {"path": path, "data": base64.b64encode(data).decode("ascii")}
            for path, _size, _sha, data in records
        ]
        body = request_json("POST", f"{_workspace_path(workspace_id)}/sync", {"files": encoded})
        return _validate_sync_response(body, error_cls)
    entries = {path: (size, sha) for path, size, sha, _data in records}
    digest = _snapshot_digest_entries(entries)
    return _sync_large(root_path, workspace_id, records, digest, request_json, error_cls)


def _encode_diff_cursor(digest, page_index):
    raw = json.dumps({"p": page_index, "d": digest}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_diff_cursor(token, digest, error_cls):
    if not isinstance(token, str) or not token:
        raise error_cls("cursor 无效")
    try:
        padded = token + "=" * (-len(token) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise error_cls("cursor 无效") from exc
    if not isinstance(data, dict):
        raise error_cls("cursor 无效")
    page_index = data.get("p")
    if not isinstance(page_index, int) or isinstance(page_index, bool) or page_index < 0:
        raise error_cls("cursor 无效")
    if data.get("d") != digest:
        raise error_cls("diff 已变化，请重新从第一页查询")
    return page_index


def _diff_counts(diff):
    return {
        "added": len(diff["added"]),
        "modified": len(diff["modified"]),
        "deleted": len(diff["deleted"]),
        "entries": len(diff["added"]) + len(diff["modified"]) + len(diff["deleted"]),
    }


def _diff_result(diff, entries, counts, *, paged, page_index, has_more, next_cursor, next_page):
    result = {
        "workspace_id": diff.get("workspace_id"),
        "synced": diff.get("synced"),
        "baseline_digest": diff.get("baseline_digest"),
        "digest": diff.get("digest"),
        "added": [],
        "modified": [],
        "deleted": [],
    }
    for kind, item in entries:
        result[kind].append(item)
    if paged:
        result["paged"] = True
        result["page"] = page_index
        result["total"] = dict(counts)
        result["has_more"] = has_more
        result["next_cursor"] = next_cursor
        result["next_page"] = next_page
    return result


def _truncate_diff_item(item):
    if not isinstance(item, dict):
        return item
    shrunk = dict(item)
    changed = False
    for key, value in list(shrunk.items()):
        if isinstance(value, str) and len(value) > 8000:
            shrunk[key] = value[:8000] + "\n... [truncated]"
            changed = True
    if changed:
        return shrunk
    for key in ("diff", "path"):
        value = shrunk.get(key)
        if isinstance(value, str) and len(value) > 256:
            shrunk[key] = value[:256] + "... [truncated]"
            return shrunk
    return shrunk


def _fit_diff_page(flat, start, diff, counts, digest, page_index):
    entries = []
    index = start
    used = 700
    while index < len(flat):
        kind, item = flat[index]
        item_len = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 80
        if entries and used + item_len > _DIFF_PAGE_ESTIMATE:
            break
        if not entries and used + item_len > _DIFF_PAGE_ESTIMATE:
            item = _truncate_diff_item(item)
            item_len = len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) + 80
        entries.append((kind, item))
        used += item_len
        index += 1
    while True:
        has_more = index < len(flat)
        next_cursor = _encode_diff_cursor(digest, page_index + 1) if has_more else None
        next_page = page_index + 1 if has_more else None
        result = _diff_result(
            diff,
            entries,
            counts,
            paged=True,
            page_index=page_index,
            has_more=has_more,
            next_cursor=next_cursor,
            next_page=next_page,
        )
        size = len(json.dumps(result, ensure_ascii=False, indent=1))
        if size <= MAX_DIFF_OUTPUT_CHARS:
            return entries, index
        if len(entries) > 1:
            entries.pop()
            index -= 1
            continue
        if len(entries) == 1:
            kind, item = entries[0]
            shrunk = _truncate_diff_item(item)
            if shrunk == item:
                shrunk = {"path": str(item.get("path", ""))[:128] if isinstance(item, dict) else "", "truncated": True}
            entries = [(kind, shrunk)]
            continue
        return entries, index


def _diff_pages(flat, diff, counts, digest):
    pages = []
    offset = 0
    while offset < len(flat):
        entries, next_offset = _fit_diff_page(flat, offset, diff, counts, digest, len(pages))
        if not entries:
            entries = [flat[offset]]
            next_offset = offset + 1
        pages.append((entries, next_offset))
        offset = next_offset
    return pages


def _diff(args, request_json, error_cls):
    workspace_id = _require_str(args, "workspace_id", error_cls)
    page_arg = args.get("page", 0)
    if page_arg is None:
        page_arg = 0
    if not isinstance(page_arg, int) or isinstance(page_arg, bool) or page_arg < 0:
        raise error_cls("page 必须是非负整数")
    cursor_arg = args.get("cursor")
    if cursor_arg is not None and not isinstance(cursor_arg, str):
        raise error_cls("cursor 必须是字符串")
    cursor_value = cursor_arg if cursor_arg else None
    body = request_json("GET", f"{_workspace_path(workspace_id)}/diff")
    if not isinstance(body, dict):
        raise error_cls("网关返回的 diff 结果无效")
    for key in ("added", "modified", "deleted"):
        if not isinstance(body.get(key), list):
            raise error_cls(f"网关返回的 diff {key} 列表无效")
    digest = body.get("digest")
    flat = (
        [("added", item) for item in body["added"]]
        + [("modified", item) for item in body["modified"]]
        + [("deleted", item) for item in body["deleted"]]
    )
    counts = _diff_counts(body)
    pages = _diff_pages(flat, body, counts, digest)
    if cursor_value is not None:
        page_index = _decode_diff_cursor(cursor_value, digest, error_cls)
    else:
        page_index = page_arg
    if not flat:
        if page_index == 0 and cursor_value is None:
            return body
        entries = []
        next_offset = 0
    elif page_index < len(pages):
        entries, next_offset = pages[page_index]
    elif page_index == len(pages):
        entries = []
        next_offset = len(flat)
    else:
        raise error_cls("page 超出范围")
    has_more = next_offset < len(flat)
    paged = cursor_value is not None or page_index > 0 or has_more
    if not paged and len(json.dumps(body, ensure_ascii=False, indent=1)) <= MAX_DIFF_OUTPUT_CHARS:
        return body
    next_cursor = _encode_diff_cursor(digest, page_index + 1) if has_more else None
    next_page = page_index + 1 if has_more else None
    return _diff_result(
        body,
        entries,
        counts,
        paged=True,
        page_index=page_index,
        has_more=has_more,
        next_cursor=next_cursor,
        next_page=next_page,
    )


def _merge_manifest_page(files, entries, total_files, error_cls):
    if not isinstance(files, list):
        raise error_cls("网关返回的文件列表无效")
    for item in files:
        if not isinstance(item, dict):
            raise error_cls("网关返回的文件项无效")
        path = _validate_rel_path(item.get("path"), error_cls)
        if path in entries:
            raise error_cls(f"网关返回重复文件路径: {path}")
        size = item.get("size")
        sha = item.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0 or size > MAX_WORKSPACE_BYTES:
            raise error_cls(f"网关返回的文件大小无效: {path}")
        if not isinstance(sha, str) or not _HEX64_RE.match(sha):
            raise error_cls(f"网关返回的文件摘要无效: {path}")
        entries[path] = (size, sha)
        if len(entries) > total_files:
            raise error_cls("网关返回的文件数量超出清单声明")
    for path in entries:
        parts = path.split("/")
        for index in range(1, len(parts)):
            if "/".join(parts[:index]) in entries:
                raise error_cls(f"网关返回的文件路径与目录冲突: {path}")


def _download_pages(workspace_id, digest, session_id, files, next_page, total_files, request_json, error_cls):
    wp = _workspace_path(workspace_id)
    entries = {}
    _merge_manifest_page(files, entries, total_files, error_cls)
    seen_pages = {0}
    page = next_page
    while page is not None:
        if not isinstance(page, int) or isinstance(page, bool) or page < 0 or page in seen_pages:
            raise error_cls("网关返回的分页参数无效")
        seen_pages.add(page)
        if len(seen_pages) > MAX_WORKSPACE_FILES + 4:
            raise error_cls("网关返回的分页数量异常")
        response = request_json(
            "POST",
            f"{wp}/download/manifest",
            {"session_id": session_id, "page": page},
        )
        if not isinstance(response, dict):
            raise error_cls("网关返回的清单分页无效")
        if response.get("digest") not in (None, digest):
            raise error_cls("网关返回的清单分页摘要不一致")
        if response.get("session_id") not in (None, session_id):
            raise error_cls("网关返回的清单分页会话不一致")
        _merge_manifest_page(response.get("files"), entries, total_files, error_cls)
        page = response.get("next_page")
    return entries


def _download(args, request_json, error_cls):
    workspace_id = _require_str(args, "workspace_id", error_cls)
    destination = _require_str(args, "destination", error_cls)
    digest = _require_str(args, "digest", error_cls)
    dest = _prepare_destination(destination, error_cls)
    wp = _workspace_path(workspace_id)
    session_id = None
    created = False
    success = False
    try:
        init = request_json("POST", f"{wp}/download/init", {"digest": digest})
        if not isinstance(init, dict):
            raise error_cls("网关返回的下载初始化结果无效")
        if init.get("digest") != digest:
            raise error_cls("网关返回的 digest 与复核 digest 不一致，拒绝写入")
        session = init.get("session_id")
        if not isinstance(session, str) or not session:
            raise error_cls("网关未返回下载会话")
        session_id = session
        total_files = init.get("total_files")
        total_bytes = init.get("total_bytes")
        if (
            not isinstance(total_files, int)
            or isinstance(total_files, bool)
            or total_files < 0
            or total_files > MAX_WORKSPACE_FILES
        ):
            raise error_cls("网关返回的文件数量无效")
        if (
            not isinstance(total_bytes, int)
            or isinstance(total_bytes, bool)
            or total_bytes < 0
            or total_bytes > MAX_WORKSPACE_BYTES
        ):
            raise error_cls("网关返回的快照大小无效")
        entries = _download_pages(
            workspace_id,
            digest,
            session_id,
            init.get("files"),
            init.get("next_page"),
            total_files,
            request_json,
            error_cls,
        )
        if len(entries) != total_files:
            raise error_cls("网关返回的文件数量与清单声明不一致")
        if sum(entry[0] for entry in entries.values()) != total_bytes:
            raise error_cls("网关返回的文件总大小与清单声明不一致")
        if _snapshot_digest_entries(entries) != digest:
            raise error_cls("网关返回的清单重算摘要与 digest 不一致，拒绝写入")
        try:
            os.mkdir(dest, 0o700)
        except FileExistsError as exc:
            raise error_cls(f"destination 已存在，拒绝覆盖: {dest}") from exc
        except OSError as exc:
            raise error_cls(f"无法创建目标目录: {exc}") from exc
        created = True
        root_fd = os.open(dest, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fchmod(root_fd, 0o700)
            actual = {}
            for path in sorted(entries):
                size, sha = entries[path]
                fd = _open_dest_rel_file(root_fd, path, error_cls)
                try:
                    hasher = hashlib.sha256()
                    offset = 0
                    while offset < size:
                        response = request_json(
                            "POST",
                            f"{wp}/download/chunk",
                            {"session_id": session_id, "path": path, "offset": offset},
                        )
                        if not isinstance(response, dict):
                            raise error_cls("网关返回的下载分块无效")
                        if response.get("session_id") not in (None, session_id):
                            raise error_cls("网关返回的下载分块会话不一致")
                        if (
                            response.get("path") != path
                            or response.get("offset") != offset
                            or response.get("size") != size
                        ):
                            raise error_cls("网关返回的下载分块位置不一致")
                        encoded = response.get("data")
                        if not isinstance(encoded, str):
                            raise error_cls(f"网关返回的文件内容无效: {path}")
                        if len(encoded) > _MAX_CHUNK_B64_CHARS:
                            raise error_cls("网关返回的下载分块超出大小限制")
                        try:
                            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
                        except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
                            raise error_cls(f"网关返回的 base64 无效: {path}") from exc
                        if not raw or len(raw) > size - offset:
                            raise error_cls(f"网关返回的下载分块长度无效: {path}")
                        if response.get("next_offset") != offset + len(raw):
                            raise error_cls(f"网关返回的下载分块偏移不一致: {path}")
                        hasher.update(raw)
                        _write_local_chunk(fd, raw, error_cls)
                        offset += len(raw)
                    if offset != size:
                        raise error_cls(f"下载文件长度不一致: {path}")
                    if hasher.hexdigest() != sha:
                        raise error_cls(f"下载文件摘要不一致: {path}")
                    actual[path] = (size, hasher.hexdigest())
                finally:
                    os.close(fd)
            if _snapshot_digest_entries(actual) != digest:
                raise error_cls("下载内容重算摘要与 digest 不一致，拒绝保留")
            success = True
            return {"path": dest, "digest": digest, "files": len(actual)}
        finally:
            os.close(root_fd)
    finally:
        if not success and created:
            shutil.rmtree(dest, ignore_errors=True)
        if session_id is not None:
            try:
                request_json("POST", f"{wp}/download/finish", {"session_id": session_id})
            except Exception:
                pass


def _cleanup(args, request_json, error_cls):
    workspace_id = _require_str(args, "workspace_id", error_cls)
    confirm = args.get("confirm")
    if not isinstance(confirm, bool):
        raise error_cls("confirm 必须是布尔值")
    if not confirm:
        raise error_cls("confirm 必须为 true 才能删除工作区（请先确认任务已结束）")
    digest = _require_str(args, "digest", error_cls)
    body = request_json(
        "POST",
        f"{_workspace_path(workspace_id)}/cleanup",
        {"confirm": confirm, "digest": digest},
    )
    if not isinstance(body, dict):
        raise error_cls("网关返回的 cleanup 结果无效")
    return body


_TOOLS = [
    {
        "name": "workspace_create",
        "description": "仅在确认网关已启用工作区、用户允许跨机传输后创建。返回 workspace_id，后续用同一 Key。创建目录不会登录或启动 AGY。",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "workspace_sync",
        "description": "从本机绝对路径 root 同步已审阅的相对文件清单，最多 2048 个普通文件、逻辑总量 10 GiB。小包自动单请求，大包自动分块上传。禁止敏感内容、链接和 .git。仅能成功一次，返回 workspace_id、远端 cwd 和基线 digest。响应丢失先用 workspace_diff 查 synced，不盲目重发。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "minLength": 1},
                "root": {"type": "string", "description": "本机已存在的绝对目录路径"},
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "显式相对文件路径列表，例如 ['main.py', 'pkg/util.py']",
                },
            },
            "required": ["workspace_id", "root", "files"],
            "additionalProperties": False,
        },
    },
    {
        "name": "workspace_diff",
        "description": "只读查询 synced、增删改清单、限长文本 diff 和当前 digest。大文件只标记变更不展开文本 diff。结果过大时自动分页，每页含 digest、总量、has_more 和 next_cursor/next_page；可传 page 或 cursor 继续读取，小结果保持原格式。网关不会暂停远端写入，须等任务和子进程停止写入后再做最终复核。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "minLength": 1},
                "page": {"type": "integer", "minimum": 0, "description": "可选页码，从 0 开始"},
                "cursor": {"type": "string", "description": "可选游标，取自上一页的 next_cursor"},
            },
            "required": ["workspace_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "workspace_download",
        "description": "确认写入停止后，按已复核的 digest 分块下载到本机全新目录（最多 2048 文件 / 10 GiB），写入后最终校验 digest。不覆盖原目录、不自动合并。摘要变化时重新复核。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "minLength": 1},
                "destination": {"type": "string", "description": "本机尚不存在的绝对目录路径"},
                "digest": {"type": "string", "description": "最近一次 workspace_diff 返回的 digest"},
            },
            "required": ["workspace_id", "destination", "digest"],
            "additionalProperties": False,
        },
    },
    {
        "name": "workspace_cleanup",
        "description": "删除远端工作区及其暂存。仅在主控确认任务与子进程已停止写入、成果已取回并验收后传 confirm=true 和复核的 digest。未同步的空目录可按当前摘要回收；状态不明时保留现场。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_id": {"type": "string", "minLength": 1},
                "confirm": {"type": "boolean", "description": "确认远端任务已结束"},
                "digest": {"type": "string", "description": "清理前复核的当前快照 digest"},
            },
            "required": ["workspace_id", "confirm", "digest"],
            "additionalProperties": False,
        },
    },
]


def register(request_json, error_cls):
    handlers = {
        "workspace_create": _create,
        "workspace_sync": _sync,
        "workspace_diff": _diff,
        "workspace_download": _download,
        "workspace_cleanup": _cleanup,
    }

    def make(handler):
        def _call(args):
            if not isinstance(args, dict):
                raise error_cls("arguments 必须是对象")
            return handler(args, request_json, error_cls)

        return _call

    funcs = {name: make(handler) for name, handler in handlers.items()}
    return copy.deepcopy(_TOOLS), funcs
