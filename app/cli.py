from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.db import Database
from app.models import ALLOWED_SCOPES
from app.security import generate_api_key, write_secret_file


def _parse_scopes(raw: str | None, is_admin: bool) -> list[str]:
    scopes: list[str] = []
    if raw:
        for item in raw.split(","):
            s = item.strip()
            if not s:
                continue
            if s not in ALLOWED_SCOPES:
                raise SystemExit(f"不支持的 scope: {s} (可选: {', '.join(ALLOWED_SCOPES)})")
            if s not in scopes:
                scopes.append(s)
    if is_admin and "admin" not in scopes:
        scopes.append("admin")
    if not scopes:
        raise SystemExit("至少需要指定一个 scope 或使用 --admin")
    return scopes


def cmd_init_db() -> int:
    settings = get_settings()
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.db_path)
    try:
        db.init_schema(seed_quota_anchor=(settings.quota_reset_interval_days > 0))
    finally:
        db.close()
    print(json.dumps({"status": "ok", "db_path": str(settings.db_path)}, ensure_ascii=False))
    return 0


def cmd_create_key(args: argparse.Namespace) -> int:
    settings = get_settings()
    scopes = _parse_scopes(args.scopes, args.admin)
    if args.max_call_seconds is not None and args.max_call_seconds <= 0:
        raise SystemExit("--max-call-seconds 必须大于 0")
    if args.max_queue_wait_seconds is not None and args.max_queue_wait_seconds <= 0:
        raise SystemExit("--max-queue-wait-seconds 必须大于 0")
    if args.max_upload_bytes is not None and args.max_upload_bytes < 1024:
        raise SystemExit("--max-upload-bytes 不能小于 1024")
    if args.gpu_seconds_limit is not None and args.gpu_seconds_limit < 0:
        raise SystemExit("--gpu-seconds-limit 不能小于 0")
    if args.traffic_bytes_limit is not None and args.traffic_bytes_limit < 0:
        raise SystemExit("--traffic-bytes-limit 不能小于 0")
    if args.traffic_bytes_bonus is not None and args.traffic_bytes_bonus < 0:
        raise SystemExit("--traffic-bytes-bonus 不能小于 0")

    plaintext, prefix, key_hash = generate_api_key()
    db = Database(settings.db_path)
    try:
        db.init_schema(seed_quota_anchor=(settings.quota_reset_interval_days > 0))
        rec = db.create_key(
            name=args.name.strip(),
            key_prefix=prefix,
            key_hash=key_hash,
            scopes=scopes,
            gpu_seconds_limit=args.gpu_seconds_limit,
            traffic_bytes_limit=args.traffic_bytes_limit,
            traffic_bytes_bonus=args.traffic_bytes_bonus or 0,
            max_call_seconds=args.max_call_seconds or settings.default_max_call_seconds,
            max_queue_wait_seconds=args.max_queue_wait_seconds or settings.default_max_queue_wait_seconds,
            max_upload_bytes=args.max_upload_bytes or settings.default_max_upload_bytes,
            notes=args.notes or "",
        )
        next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
        next_traffic_reset = db.get_next_traffic_reset_at()
    finally:
        db.close()

    meta = rec.to_key_out(
        next_quota_reset_at=next_reset,
        next_traffic_reset_at=next_traffic_reset,
    ).model_dump()
    if args.output_file:
        out_path = Path(args.output_file)
        write_secret_file(out_path, f"{plaintext}\n")
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    else:
        payload = dict(meta)
        payload["api_key"] = plaintext
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_list_keys() -> int:
    settings = get_settings()
    db = Database(settings.db_path)
    try:
        db.init_schema(seed_quota_anchor=(settings.quota_reset_interval_days > 0))
        next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
        next_traffic_reset = db.get_next_traffic_reset_at()
        keys = [
            k.to_key_out(
                next_quota_reset_at=next_reset,
                next_traffic_reset_at=next_traffic_reset,
            ).model_dump()
            for k in db.list_keys()
        ]
    finally:
        db.close()
    print(json.dumps(keys, ensure_ascii=False, indent=2))
    return 0


def cmd_revoke_key(args: argparse.Namespace) -> int:
    settings = get_settings()
    db = Database(settings.db_path)
    try:
        db.init_schema(seed_quota_anchor=(settings.quota_reset_interval_days > 0))
        rec, canceled_count = db.revoke_key(args.id)
        next_reset = db.get_next_quota_reset_at(settings.quota_reset_interval_days)
        next_traffic_reset = db.get_next_traffic_reset_at()
    finally:
        db.close()
    if rec is None:
        print(json.dumps({"error": "API Key 不存在", "id": args.id}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "key": rec.to_key_out(
                    next_quota_reset_at=next_reset,
                    next_traffic_reset_at=next_traffic_reset,
                ).model_dump(),
                "canceled_queued_jobs": canceled_count,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="GPU Gateway 管理 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="初始化数据库与数据目录")

    ck = sub.add_parser("create-key", help="创建新的 API Key")
    ck.add_argument("--name", required=True, help="Key 名称")
    ck.add_argument("--scopes", default="", help="逗号分隔权限: blender,comfyui,ollama,admin")
    ck.add_argument("--admin", action="store_true", help="授予 admin 全权")
    ck.add_argument("--gpu-seconds-limit", type=int, default=None, help="累计 GPU 配额秒数 (留空不限)")
    ck.add_argument("--traffic-bytes-limit", type=int, default=None, help="每月流量配额字节数 (留空不限)")
    ck.add_argument("--traffic-bytes-bonus", type=int, default=None, help="当月额外流量配额字节数")
    ck.add_argument("--max-call-seconds", type=int, default=None, help="单次调用超时上限 (秒)")
    ck.add_argument("--max-queue-wait-seconds", type=int, default=None, help="队列等待超时 (秒)")
    ck.add_argument("--max-upload-bytes", type=int, default=None, help="单次上传大小上限 (字节)")
    ck.add_argument("--notes", default="", help="备注")
    ck.add_argument("--output-file", default=None, help="将明文 Key 写入指定文件 (0600)，stdout 仅输出元数据")

    sub.add_parser("list-keys", help="列出所有 API Key 元数据")

    rk = sub.add_parser("revoke-key", help="吊销指定 API Key")
    rk.add_argument("--id", required=True, help="Key ID")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "init-db":
        return cmd_init_db()
    if args.command == "create-key":
        return cmd_create_key(args)
    if args.command == "list-keys":
        return cmd_list_keys()
    if args.command == "revoke-key":
        return cmd_revoke_key(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
