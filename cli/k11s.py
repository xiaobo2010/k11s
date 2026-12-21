#!/usr/bin/env python3
from __future__ import annotations

import argparse
import atexit
import http.client
import json
import os
import queue
import select
import ssl
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

CLI_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = CLI_DIR / "samples.json"

DEFAULT_BASE_URL = os.environ.get("K11S_BASE_URL", "https://gpuapi.xiaobocloud.fun").rstrip("/")
DEFAULT_KEY_FILE = Path(
    os.environ.get(
        "K11S_API_KEY_FILE",
        "~/.config/opencode/credentials/gpu-gateway-admin-key",
    )
).expanduser()
DEFAULT_LOCAL_ROOT = Path(
    os.environ.get("K11S_LOCAL_ROOT", "/ssd/7a40/assoc-r9-1p7b")
).expanduser()

EOS_IDS = {151643, 151645}
MAX_GENERATE_TOKENS = 4096
DEFAULT_MAX_TOKENS = 1024
MAX_PROMPT_TOKENS = int(os.environ.get("K11S_MAX_PROMPT_TOKENS", "4096"))
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def build_chat_prompt(prompt: str, think: bool) -> str:
    text = f"{IM_START}user\n{prompt}{IM_END}\n{IM_START}assistant\n"
    if not think:
        text += " thinking\n\n</think>\n\n"
    return text


def is_raw_prompt(prompt: str, prompt_format: str) -> bool:
    if prompt_format != "chat" or IM_START in prompt:
        return True
    return prompt.rstrip().endswith("答案：")


@dataclass
class ModelSpec:
    key: str
    title: str
    subtitle: str
    backbone: str
    sidecar: str
    assoc: bool
    accent: str


MODEL_META: dict[str, dict[str, Any]] = {
    "joint": {
        "title": "Joint 1.7B",
        "subtitle": "关联路由开启 · 改版 llama.cpp",
        "backbone": "models/joint-backbone-bf16.gguf",
        "sidecar": "models/assoc.gguf",
        "assoc": True,
        "accent": "bright_blue",
    },
    "dense": {
        "title": "1.7B 后训练",
        "subtitle": "dense 全参数后训练基线",
        "backbone": "models/dense-1p7b-bf16.gguf",
        "sidecar": "-",
        "assoc": False,
        "accent": "bright_magenta",
    },
    "base": {
        "title": "官方 Qwen3-1.7B",
        "subtitle": "post-trained 权重 · 未做本项目训练",
        "backbone": "models/base-1p7b-bf16.gguf",
        "sidecar": "-",
        "assoc": False,
        "accent": "bright_black",
    },
    "joint-0.6b": {
        "title": "Joint 0.6B",
        "subtitle": "关联路由开启 · round8 导出",
        "backbone": "models/joint-0p6b-backbone-bf16.gguf",
        "sidecar": "models/assoc-0p6b.gguf",
        "assoc": True,
        "accent": "green",
    },
    "base-0.6b": {
        "title": "官方 Qwen3-0.6B",
        "subtitle": "post-trained 权重 · 未做本项目训练",
        "backbone": "models/base-0p6b-bf16.gguf",
        "sidecar": "-",
        "assoc": False,
        "accent": "cyan",
    },
}


def default_models(local_root: Path | None = None) -> dict[str, ModelSpec]:
    models: dict[str, ModelSpec] = {}
    for key, meta in MODEL_META.items():
        if local_root is not None:
            backbone = str(local_root / str(meta["backbone"]))
            sidecar_raw = str(meta["sidecar"])
            sidecar = "-" if sidecar_raw == "-" else str(local_root / sidecar_raw)
        else:
            backbone = ""
            sidecar = "-"
        models[key] = ModelSpec(
            key=key,
            title=str(meta["title"]),
            subtitle=str(meta["subtitle"]),
            backbone=backbone,
            sidecar=sidecar,
            assoc=bool(meta["assoc"]),
            accent=str(meta["accent"]),
        )
    return models

ALIASES = {
    "joint06": "joint-0.6b",
    "joint0.6b": "joint-0.6b",
    "joint06b": "joint-0.6b",
    "joint-06": "joint-0.6b",
    "base06": "base-0.6b",
    "base0.6b": "base-0.6b",
    "base06b": "base-0.6b",
    "qwen3-0.6b": "base-0.6b",
    "qwen3-06b": "base-0.6b",
    "qwen3-1.7b": "base",
    "base17": "base",
    "joint17": "joint",
    "dense17": "dense",
}


class BackendError(RuntimeError):
    pass


class Backend:
    def __init__(self, spec: ModelSpec, threads: int, binary: Path) -> None:
        self.spec = spec
        self.threads = threads
        self.binary = binary
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.error: str | None = None
        self.startup_seconds: float | None = None

    @property
    def loaded(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        if self.loaded or self.error:
            return
        backbone = Path(self.spec.backbone)
        sidecar = "-" if self.spec.sidecar == "-" else self.spec.sidecar
        if not self.binary.is_file():
            self.error = f"missing binary: {self.binary}"
            raise BackendError(self.error)
        if not backbone.is_file():
            self.error = f"missing model: {backbone}"
            raise BackendError(self.error)
        if sidecar != "-" and not Path(sidecar).is_file():
            self.error = f"missing sidecar: {sidecar}"
            raise BackendError(self.error)
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(self.threads)
        env["MKL_NUM_THREADS"] = str(self.threads)
        if self.spec.assoc:
            env.setdefault("LLAMA_ASSOC_STATIC_FFN", "auto")
        cmd = [str(self.binary), "--server", "--threads", str(self.threads), str(backbone), sidecar]
        t0 = time.time()
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.binary.parent),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps({"ping": True}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise BackendError("backend exited during startup")
            reply = json.loads(line)
            if not reply.get("pong"):
                raise BackendError(f"unexpected ping reply: {reply!r}")
            self.startup_seconds = round(time.time() - t0, 2)
        except Exception as exc:
            self.error = str(exc)
            self.stop()
            raise BackendError(self.error) from exc

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def call(self, request: dict) -> dict:
        if self.error:
            raise BackendError(self.error)
        with self.lock:
            self.start()
            if self.proc is None or self.proc.poll() is not None:
                raise BackendError("backend not running")
            assert self.proc.stdin is not None and self.proc.stdout is not None
            try:
                self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as exc:
                self.stop()
                self.error = str(exc)
                raise BackendError(str(exc)) from exc
            if not line:
                self.stop()
                self.error = "backend closed stdout"
                raise BackendError(self.error)
            reply = json.loads(line)
            if "error" in reply:
                raise BackendError(str(reply["error"]))
            return reply


def route_summary(path: list[list[int]]) -> list[str]:
    out: list[str] = []
    for step in path or []:
        if not isinstance(step, list) or len(step) != 2:
            continue
        try:
            b, d = int(step[0]), int(step[1])
        except (TypeError, ValueError):
            continue
        out.append("stay" if d == 0 else f"{b}→{b + d}")
    return out


def route_events(trace: list[dict]) -> list[dict]:
    out = []
    for ev in trace or []:
        if not isinstance(ev, dict) or not ev.get("accepted"):
            continue
        out.append({
            "b": ev.get("b"),
            "proposed": ev.get("proposed"),
            "target": ev.get("target"),
            "action_gap": ev.get("action_gap"),
            "slot_gap": ev.get("slot_gap"),
        })
    return out[:16]


def clean_generated(tok: Any, ids: Iterable[int]) -> str:
    keep = []
    for token in ids:
        token = int(token)
        if token in EOS_IDS:
            break
        keep.append(token)
    return tok.decode(keep, skip_special_tokens=False).strip()


class Engine:
    mode = "local"

    def __init__(
        self,
        threads: int,
        tokenizer: Any,
        models: dict[str, ModelSpec],
        binary: Path,
    ) -> None:
        self.threads = threads
        self.tokenizer = tokenizer
        self.models = models
        self.binary = binary
        self.backends = {key: Backend(spec, threads, binary) for key, spec in models.items()}

    def stop_all(self) -> None:
        for backend in self.backends.values():
            backend.stop()

    def set_threads(self, threads: int) -> None:
        self.threads = threads
        self.stop_all()
        self.backends = {
            key: Backend(spec, threads, self.binary) for key, spec in self.models.items()
        }

    def refresh_models(self) -> dict[str, ModelSpec]:
        return self.models

    def prepare_prompt(self, prompt: str, prompt_format: str, think: bool) -> str:
        if is_raw_prompt(prompt, prompt_format):
            return prompt
        return build_chat_prompt(prompt, think)

    def encode(self, prompt: str) -> list[int]:
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("tokenize 后为空")
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"prompt 超过 {MAX_PROMPT_TOKENS} tokens（当前 {len(ids)}）")
        return ids

    def encode_prompt(self, prompt: str, prompt_format: str, think: bool) -> list[int]:
        return self.encode(self.prepare_prompt(prompt, prompt_format, think))

    def prompt_tokens(self, prompt: str, prompt_format: str, think: bool) -> int | None:
        return len(self.encode_prompt(prompt, prompt_format, think))

    def run_one(self, key: str, ids: list[int], max_tokens: int, sampling: dict | None = None) -> dict:
        spec = self.models[key]
        t0 = time.time()
        try:
            request = {"ids": ids, "generate": max_tokens, "eos": sorted(EOS_IDS)}
            if sampling:
                request.update(sampling)
            reply = self.backends[key].call(request)
            elapsed = time.time() - t0
            generated = [int(x) for x in reply.get("generated", [])]
            result = {
                "key": key,
                "ok": True,
                "text": clean_generated(self.tokenizer, generated),
                "generated_ids": generated,
                "generated_tokens": len(generated),
                "elapsed_ms": round(elapsed * 1000, 1),
                "window_ms": (reply.get("timings") or {}).get("window_ms"),
            }
            if spec.assoc:
                path = reply.get("path", [])
                result["path"] = path
                result["route"] = route_summary(path)
                result["route_events"] = route_events(reply.get("trace", []))
            raw = {k: reply.get(k) for k in ("path", "trace", "timings") if k in reply}
            result["raw"] = raw
            return result
        except Exception as exc:
            return {
                "key": key,
                "ok": False,
                "error": str(exc),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }

    def generate(
        self,
        keys: list[str],
        prompt: str,
        max_tokens: int,
        sampling: dict | None,
        prompt_format: str,
        think: bool,
    ) -> tuple[dict[str, dict], int | None]:
        ids = self.encode_prompt(prompt, prompt_format, think)
        results: dict[str, dict] = {}
        if len(keys) == 1:
            results[keys[0]] = self.run_one(keys[0], ids, max_tokens, sampling)
            return results, len(ids)
        with ThreadPoolExecutor(max_workers=len(keys)) as pool:
            futures = {
                pool.submit(self.run_one, key, ids, max_tokens, sampling): key
                for key in keys
            }
            for future, key in futures.items():
                results[key] = future.result()
        return results, len(ids)


class _ConnectionPool:
    def __init__(self, base_url: str) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"非法的网关地址：{base_url}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self._ssl = ssl.create_default_context() if parsed.scheme == "https" else None
        self._idle: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=8)

    def _new(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=60, context=self._ssl
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=60)

    @staticmethod
    def _stale(conn: http.client.HTTPConnection) -> bool:
        sock = conn.sock
        if sock is None:
            return True
        try:
            readable, _, _ = select.select([sock], [], [], 0)
        except Exception:
            return True
        return bool(readable)

    def _borrow(self) -> http.client.HTTPConnection:
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                return self._new()
            if self._stale(conn):
                try:
                    conn.close()
                except Exception:
                    pass
                continue
            return conn

    def _release(self, conn: http.client.HTTPConnection, reusable: bool) -> None:
        if reusable and not self._stale(conn):
            try:
                self._idle.put_nowait(conn)
                return
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                break
            try:
                conn.close()
            except Exception:
                pass

    def request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        data: bytes | None,
        timeout: float,
    ) -> tuple[int, bytes]:
        conn = self._borrow()
        try:
            conn.timeout = timeout
            if conn.sock is not None:
                conn.sock.settimeout(timeout)
            conn.request(method, self.base_path + path, body=data, headers=headers)
            response = conn.getresponse()
            raw = response.read()
            status = response.status
            reusable = not response.will_close
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise
        self._release(conn, reusable)
        return status, raw


class RemoteEngine:
    mode = "remote"

    def __init__(self, base_url: str, api_key: str, models: dict[str, ModelSpec]) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.models = models
        self.available: dict[str, bool] = {}
        self.last_error: str | None = None
        self.threads = 0
        self._pool = _ConnectionPool(self.base_url)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        *,
        timeout: int = 60,
        extra_headers: dict[str, str] | None = None,
    ) -> dict:
        headers = {"Accept": "application/json", "User-Agent": "k11s-cli/1.0"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        if extra_headers:
            headers.update(extra_headers)
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            status, raw = self._pool.request(method, path, headers, data, timeout)
        except Exception as exc:
            raise BackendError(f"连接 k11s 网关失败 ({self.base_url}): {exc}") from exc
        if status >= 400:
            message = f"HTTP {status}"
            try:
                body = json.loads(raw.decode("utf-8", "replace"))
                error = body.get("error") if isinstance(body, dict) else None
                if isinstance(error, dict):
                    message = f"HTTP {status} {error.get('code')}: {error.get('message')}"
            except Exception:
                pass
            raise BackendError(message)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise BackendError("k11s 网关返回非法 JSON") from exc
        if not isinstance(parsed, dict):
            raise BackendError("k11s 网关返回非 JSON 对象")
        return parsed

    def refresh_models(self) -> dict[str, ModelSpec]:
        try:
            reply = self._request("GET", "/v1/llama-assoc/models", timeout=20)
        except BackendError as exc:
            self.last_error = str(exc)
            raise
        items = reply.get("models")
        if not isinstance(items, list):
            raise BackendError("k11s 网关 models 响应非法")
        models: dict[str, ModelSpec] = {}
        available: dict[str, bool] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id", ""))
            if not model_id:
                continue
            meta = MODEL_META.get(model_id, {})
            models[model_id] = ModelSpec(
                key=model_id,
                title=str(item.get("title") or meta.get("title") or model_id),
                subtitle=str(item.get("subtitle") or meta.get("subtitle") or ""),
                backbone="",
                sidecar="",
                assoc=bool(item.get("assoc", meta.get("assoc", False))),
                accent=str(meta.get("accent", "white")),
            )
            available[model_id] = bool(item.get("available", True))
        if not models:
            raise BackendError("k11s 网关未配置 llama-assoc 模型")
        self.models = models
        self.available = available
        self.last_error = None
        return models

    def stop_all(self) -> None:
        self._pool.close()

    def prompt_tokens(self, prompt: str, prompt_format: str, think: bool) -> int | None:
        return None

    def set_threads(self, threads: int) -> None:
        self.threads = threads

    def run_one(
        self,
        key: str,
        prompt: str,
        max_tokens: int,
        sampling: dict | None,
        prompt_format: str,
        think: bool,
    ) -> dict:
        spec = self.models.get(key) or default_models()[key]
        t0 = time.time()
        timeout = min(1700, max(120, int(max_tokens / 3) + 60))
        try:
            payload: dict[str, Any] = {
                "model": key,
                "prompt": prompt,
                "format": prompt_format,
                "think": bool(think),
                "generate": max_tokens,
            }
            if sampling:
                for name in ("temperature", "top_p", "top_k", "repeat_penalty", "repeat_last_n"):
                    if name in sampling:
                        payload[name] = sampling[name]
            reply = self._request(
                "POST",
                "/v1/llama-assoc/chat",
                payload,
                timeout=timeout,
                extra_headers={"X-Timeout-Seconds": str(timeout)},
            )
            elapsed = time.time() - t0
            generated = [int(x) for x in reply.get("generated", [])]
            window_ms = reply.get("window_ms")
            result: dict[str, Any] = {
                "key": key,
                "ok": True,
                "text": str(reply.get("text", "")),
                "generated_ids": generated,
                "generated_tokens": int(reply.get("generated_tokens", len(generated))),
                "elapsed_ms": round(elapsed * 1000, 1),
                "window_ms": window_ms,
            }
            if spec.assoc:
                path = reply.get("path", [])
                result["path"] = path
                result["route"] = route_summary(path)
                result["route_events"] = route_events(reply.get("trace", []))
            raw: dict[str, Any] = {}
            if "path" in reply:
                raw["path"] = reply["path"]
            if "trace" in reply:
                raw["trace"] = reply["trace"]
            if window_ms is not None:
                raw["timings"] = {"window_ms": window_ms}
            result["raw"] = raw
            return result
        except Exception as exc:
            return {
                "key": key,
                "ok": False,
                "error": str(exc),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
            }

    def generate(
        self,
        keys: list[str],
        prompt: str,
        max_tokens: int,
        sampling: dict | None,
        prompt_format: str,
        think: bool,
    ) -> tuple[dict[str, dict], int | None]:
        results: dict[str, dict] = {}
        if len(keys) == 1:
            results[keys[0]] = self.run_one(
                keys[0], prompt, max_tokens, sampling, prompt_format, think
            )
            return results, None
        with ThreadPoolExecutor(max_workers=len(keys)) as pool:
            futures = {
                pool.submit(
                    self.run_one, key, prompt, max_tokens, sampling, prompt_format, think
                ): key
                for key in keys
            }
            for future, key in futures.items():
                results[key] = future.result()
        return results, None


class App:
    def __init__(self, args: argparse.Namespace, console: Console, engine: Any) -> None:
        self.args = args
        self.console = console
        self.engine = engine
        self.models: dict[str, ModelSpec] = engine.models
        atexit.register(self.engine.stop_all)
        self.selected: list[str] = []
        self.max_tokens = args.tokens
        self.show_route = True
        self.show_raw = args.raw
        self.prompt_format = getattr(args, "format", "chat")
        self.think = bool(getattr(args, "think", False))
        self.temperature = getattr(args, "temperature", None)
        self.top_p = float(getattr(args, "top_p", 0.8))
        self.top_k = int(getattr(args, "top_k", 20))
        self.repeat_penalty = float(getattr(args, "repeat_penalty", 1.1))
        self.samples: list[dict] = self._load_samples()
        self.history_path = Path.home() / ".k11s_history"
        self._setup_readline()
        if args.model:
            self.selected = [self._validate_key(args.model)]
        elif args.compare:
            self.selected = [self._validate_key(k) for k in self._parse_keys(args.compare)]
        else:
            defaults = [key for key in ("joint", "dense") if key in self.models]
            self.selected = defaults or list(self.models)[:1]

    def _load_samples(self) -> list[dict]:
        if not SAMPLES_PATH.is_file():
            return []
        try:
            payload = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
        samples = payload.get("samples", [])
        return samples if isinstance(samples, list) else []

    def _setup_readline(self) -> None:
        try:
            import readline
        except Exception:
            return
        try:
            if self.history_path.is_file():
                readline.read_history_file(self.history_path)
            readline.set_history_length(200)
        except Exception:
            pass

    def _save_history(self) -> None:
        try:
            import readline
            readline.write_history_file(self.history_path)
        except Exception:
            pass

    def _validate_key(self, key: str) -> str:
        key = key.strip().lower()
        key = ALIASES.get(key, key)
        if key not in self.models:
            raise SystemExit(f"未知模型：{key}（可选：{', '.join(self.models)}）")
        return key

    def _parse_keys(self, raw: str) -> list[str]:
        parts = raw.replace(",", " ").split()
        keys = []
        for part in parts:
            key = part.strip().lower()
            if key and key not in keys:
                keys.append(self._validate_key(key))
        if not keys:
            raise SystemExit("没有指定模型")
        return keys

    def _model_title(self, key: str) -> str:
        return self.models[key].title

    def model_state(self, key: str) -> str:
        spec = self.models[key]
        if self.engine.mode == "remote":
            if self.engine.last_error and not self.engine.available:
                return "远端不可用"
            return "就绪（远端）" if self.engine.available.get(key, True) else "模型不可用"
        backbone_ok = Path(spec.backbone).is_file()
        sidecar_ok = spec.sidecar == "-" or Path(spec.sidecar).is_file()
        return "就绪" if backbone_ok and sidecar_ok else "缺少权重"

    def _banner(self) -> None:
        lines = []
        for key in self.selected:
            spec = self.models[key]
            state = self.model_state(key)
            lines.append(f"[bold]{spec.title}[/] [dim]·[/] {spec.subtitle} [dim]·[/] {state}")
        body = Text.from_markup("\n".join(lines))
        body.append("\n")
        if self.engine.mode == "remote":
            body.append(f"后端：远端 k11s 网关 {self.engine.base_url}", style="dim")
            body.append("\n")
        else:
            body.append(f"后端：本地 llama.cpp {self.engine.binary}", style="dim")
            body.append("\n")
        body.append("输入提示词开始；/help 查看命令；Ctrl+D 或 /exit 退出", style="dim")
        self.console.print(
            Panel(
                body,
                title="[bold cyan]k11s[/] [dim]· DayDreamer 1.7B[/]",
                border_style="bright_blue",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )

    def _render_text(self, result: dict) -> Panel:
        key = result["key"]
        spec = self.models[key]
        if not result.get("ok"):
            body = Text(result.get("error", "unknown error"), style="bold red")
            return Panel(
                body,
                title=f"[bold]{spec.title}[/]",
                subtitle="出错",
                border_style="red",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        content = result.get("text") or "（空）"
        body = Text(content, style="white")
        meta = Text()
        route = result.get("route") if spec.assoc and self.show_route else None
        if route:
            meta.append("路由 ", style="dim")
            meta.append(" ".join(route), style="cyan")
            meta.append("\n", style="dim")
        meta.append(f"{result.get('generated_tokens', 0)} tok · {float(result.get('elapsed_ms', 0)) / 1000:.2f}s", style="dim")
        if result.get("window_ms") is not None:
            meta.append(f" · 窗口 {float(result['window_ms']):.1f} ms", style="dim")
        parts = [body, Text(""), meta]
        if self.show_raw and result.get("raw"):
            raw_text = json.dumps(result["raw"], ensure_ascii=False, indent=2)
            parts.extend([Text(""), Text(raw_text, style="dim")])
        return Panel(
            Group(*parts),
            title=f"[bold]{spec.title}[/]",
            subtitle=spec.subtitle,
            border_style=spec.accent,
            box=box.ROUNDED,
            padding=(1, 2),
        )

    def render_results(self, results: dict[str, dict]) -> None:
        keys = [key for key in self.selected if key in results]
        panels = [self._render_text(results[key]) for key in keys]
        if not panels:
            return
        if len(panels) == 1:
            self.console.print(panels[0])
            return
        width = self.console.width
        cols = len(panels) if width >= 60 * len(panels) else 1
        if cols == 1:
            for panel in panels:
                self.console.print(panel)
            return
        grid = Table.grid(expand=True, padding=(0, 1))
        for _ in panels:
            grid.add_column(ratio=1)
        grid.add_row(*panels)
        self.console.print(grid)

    def is_raw_prompt(self, prompt: str) -> bool:
        return is_raw_prompt(prompt, self.prompt_format)

    def effective_temperature(self, raw: bool | None = None) -> float:
        if self.temperature is not None:
            return self.temperature
        if raw is None:
            raw = self.prompt_format == "raw"
        return 0.0 if raw else 0.7

    def sampling(self, raw: bool = False) -> dict:
        temperature = self.effective_temperature(raw)
        return {
            "temperature": temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": 1.0 if temperature <= 0.0 else self.repeat_penalty,
            "repeat_last_n": 64,
        }

    def _execute(self, prompt: str, limit: int) -> tuple[dict[str, dict], int | None]:
        sampling = self.sampling(self.is_raw_prompt(prompt))
        return self.engine.generate(
            self.selected,
            prompt,
            limit,
            sampling,
            self.prompt_format,
            self.think,
        )

    def run_prompt(self, prompt: str, max_tokens: int | None = None) -> None:
        if not prompt.strip():
            return
        limit = max_tokens or self.max_tokens
        limit = max(1, min(MAX_GENERATE_TOKENS, int(limit)))
        try:
            sampling = self.sampling(self.is_raw_prompt(prompt))
            prompt_tokens = self.engine.prompt_tokens(prompt, self.prompt_format, self.think)
        except Exception as exc:
            self.console.print(Panel(Text(str(exc), style="bold red"), title="提示错误", border_style="red"))
            return
        labels = " / ".join(self._model_title(k) for k in self.selected)
        self.console.print(Text.assemble(("\n>>> ", "bold cyan"), (prompt, "white")))
        detail = f"{prompt_tokens} prompt tokens · " if prompt_tokens is not None else ""
        with self.console.status(
            f"[cyan]推理中[/] · {labels} · {detail}上限 {limit} tokens",
            spinner="dots",
        ):
            results, _ = self.engine.generate(
                self.selected,
                prompt,
                limit,
                sampling,
                self.prompt_format,
                self.think,
            )
        self.render_results(results)

    def show_models(self) -> None:
        table = Table(title="模型", box=box.ROUNDED, border_style="bright_blue")
        table.add_column("名称", style="bold cyan")
        table.add_column("说明")
        table.add_column("权重")
        table.add_column("状态")
        if self.engine.mode == "remote":
            for key, spec in self.models.items():
                state = self.model_state(key)
                table.add_row(key, spec.title + " · " + spec.subtitle, self.engine.base_url, state)
            self.console.print(table)
            if self.engine.last_error:
                self.console.print(f"[red]网关错误：{self.engine.last_error}[/]")
            return
        for key, spec in self.models.items():
            backend = self.engine.backends[key]
            if backend.loaded:
                state = f"已加载 · {backend.startup_seconds}s"
            elif backend.error:
                state = f"错误：{backend.error}"
            else:
                state = self.model_state(key).replace("就绪", "就绪（未加载）")
            table.add_row(key, spec.title + " · " + spec.subtitle, spec.backbone, state)
        self.console.print(table)

    def show_samples(self) -> None:
        if not self.samples:
            self.console.print("[dim]没有内置样例[/]")
            return
        table = Table(title="内置样例", box=box.ROUNDED, border_style="bright_blue")
        table.add_column("ID", style="bold cyan")
        table.add_column("类别")
        table.add_column("格式")
        table.add_column("tokens", justify="right")
        table.add_column("提示词")
        for sample in self.samples:
            prompt = str(sample.get("prompt", ""))
            preview = prompt.replace("\n", " ")[:80]
            table.add_row(
                str(sample.get("id", "")),
                str(sample.get("category", "")),
                str(sample.get("format", "")),
                str(len(prompt)),
                preview + ("…" if len(prompt.replace("\n", " ")) > 80 else ""),
            )
        self.console.print(table)
        self.console.print("[dim]使用 /sample <ID> 直接运行，例如 /sample CD01[/]")

    def send_sample(self, sample_id: str) -> None:
        sample = next((s for s in self.samples if str(s.get("id")) == sample_id), None)
        if sample is None:
            self.console.print(f"[red]找不到样例：{sample_id}[/]")
            return
        prompt = str(sample.get("prompt", ""))
        limit = int(sample.get("max_new_tokens") or self.max_tokens)
        self.run_prompt(prompt, limit)

    def show_help(self) -> None:
        rows = [
            ("/models", "列出模型与加载状态"),
            ("/model <name>", "切换单模型：" + " / ".join(self.models)),
            ("/compare [a,b]", "切换并排对比；无参数为 joint,dense；/compare off 关闭"),
            ("/tokens <n>", f"设置最多生成 token（当前 {self.max_tokens}，上限 {MAX_GENERATE_TOKENS}）"),
            ("/format chat|raw", f"提示词格式（当前 {self.prompt_format}）；raw 不加对话模板"),
            ("/think on|off", f"思考模式（当前 {'on' if self.think else 'off'}）"),
            ("/temp <x>", f"采样温度（当前 {self.effective_temperature():g}，0 为贪心）"),
            ("/penalty <x>", f"重复惩罚（当前 {self.repeat_penalty:g}）"),
            ("/sampling", "查看当前采样参数"),
            ("/route on|off", "显示或隐藏 Joint 路由路径"),
            ("/raw", "切换原始路由事件显示"),
            (
                "/threads <n>",
                "远端模式线程由网关配置"
                if self.engine.mode == "remote"
                else f"设置每模型线程数并重载（当前 {self.engine.threads}）",
            ),
            ("/samples", "列出内置公开样例"),
            ("/sample <id>", "直接运行内置样例"),
            ("/clear", "清屏"),
            ("/status", "查看后端进程与模型状态"),
            ("/exit, /quit, /bye", "退出"),
        ]
        table = Table(box=box.ROUNDED, border_style="bright_blue", show_header=False)
        table.add_column("命令", style="bold cyan", no_wrap=True)
        table.add_column("说明")
        for cmd, desc in rows:
            table.add_row(cmd, desc)
        self.console.print(table)
        self.console.print("[dim]输入以 \"\"\" 开头可多行输入，以 \"\"\" 结束[/]")

    def handle_command(self, line: str) -> bool:
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if cmd in ("/exit", "/quit", "/bye", "/q"):
            return False
        if cmd in ("/help", "/?", "/h"):
            self.show_help()
        elif cmd in ("/models", "/model", "/status"):
            if cmd == "/model" and arg:
                key = self._validate_key(arg)
                self.selected = [key]
                self.console.print(f"[green]已切换到 {key} · {self.models[key].title}[/]")
            else:
                self.show_models()
        elif cmd == "/compare":
            if not arg:
                self.selected = ["joint", "dense"]
            elif arg.lower() in ("off", "single", "none"):
                self.selected = self.selected[:1] or ["joint"]
            else:
                self.selected = self._parse_keys(arg)
            self.console.print("[green]对比模型：" + " / ".join(f"{k}（{self.models[k].title}）" for k in self.selected) + "[/]")
        elif cmd == "/tokens":
            if not arg:
                self.console.print(f"当前最多生成 {self.max_tokens} tokens")
            else:
                try:
                    value = int(arg)
                except ValueError:
                    self.console.print("[red]请输入正整数[/]")
                    return True
                if not 1 <= value <= MAX_GENERATE_TOKENS:
                    self.console.print(f"[red]范围 1..{MAX_GENERATE_TOKENS}[/]")
                    return True
                self.max_tokens = value
                self.console.print(f"[green]最多生成 {value} tokens[/]")
        elif cmd == "/format":
            if arg.lower() in ("chat", "raw"):
                self.prompt_format = arg.lower()
            else:
                self.prompt_format = "raw" if self.prompt_format == "chat" else "chat"
            self.console.print(f"[green]提示词格式：{self.prompt_format}[/]")
        elif cmd == "/think":
            if arg.lower() in ("on", "off"):
                self.think = arg.lower() == "on"
            else:
                self.think = not self.think
            self.console.print(f"[green]思考模式：{'on' if self.think else 'off'}[/]")
        elif cmd == "/temp":
            if not arg:
                self.console.print(f"当前温度 {self.effective_temperature():g}")
            else:
                try:
                    value = float(arg)
                except ValueError:
                    self.console.print("[red]请输入数值[/]")
                    return True
                if not 0.0 <= value <= 5.0:
                    self.console.print("[red]范围 0..5[/]")
                    return True
                self.temperature = value
                self.console.print(f"[green]温度：{value:g}[/]")
        elif cmd == "/penalty":
            if not arg:
                self.console.print(f"当前重复惩罚 {self.repeat_penalty:g}")
            else:
                try:
                    value = float(arg)
                except ValueError:
                    self.console.print("[red]请输入数值[/]")
                    return True
                if not 1.0 <= value <= 3.0:
                    self.console.print("[red]范围 1..3[/]")
                    return True
                self.repeat_penalty = value
                self.console.print(f"[green]重复惩罚：{value:g}[/]")
        elif cmd == "/sampling":
            self.console.print(
                f"temperature={self.effective_temperature():g} top_p={self.top_p:g} "
                f"top_k={self.top_k} repeat_penalty={self.repeat_penalty:g} "
                f"format={self.prompt_format} think={'on' if self.think else 'off'}"
            )
        elif cmd == "/route":
            if arg.lower() in ("on", "off"):
                self.show_route = arg.lower() == "on"
            else:
                self.show_route = not self.show_route
            self.console.print(f"[green]路由显示：{'开' if self.show_route else '关'}[/]")
        elif cmd == "/raw":
            self.show_raw = not self.show_raw
            self.console.print(f"[green]原始事件显示：{'开' if self.show_raw else '关'}[/]")
        elif cmd == "/threads":
            if self.engine.mode == "remote":
                self.console.print("[dim]远端模式线程数由 k11s 网关配置[/]")
            elif not arg:
                self.console.print(f"当前每模型线程数 {self.engine.threads}")
            else:
                try:
                    value = int(arg)
                except ValueError:
                    self.console.print("[red]请输入正整数[/]")
                    return True
                if not 1 <= value <= 128:
                    self.console.print("[red]范围 1..128[/]")
                    return True
                self.engine.set_threads(value)
                self.console.print(f"[green]每模型线程数已设为 {value}，后端已重置[/]")
        elif cmd == "/samples":
            self.show_samples()
        elif cmd == "/sample":
            if not arg:
                self.show_samples()
            else:
                self.send_sample(arg.split()[0])
        elif cmd == "/clear":
            self.console.clear()
            self._banner()
        else:
            self.console.print(f"[red]未知命令：{cmd}（/help 查看帮助）[/]")
        return True

    def read_prompt(self) -> str | None:
        try:
            line = self.console.input("[bold cyan]>>> [/]")
        except (EOFError, KeyboardInterrupt):
            self.console.print()
            return None
        if line.strip().startswith('"""'):
            buf = [line.strip()[3:]]
            first = buf[0]
            if first.rstrip().endswith('"""') and len(first.rstrip()) >= 3:
                return first.rstrip()[:-3]
            while True:
                try:
                    nxt = self.console.input("[dim]... [/]")
                except (EOFError, KeyboardInterrupt):
                    self.console.print()
                    return None
                if nxt.rstrip().endswith('"""'):
                    buf.append(nxt.rstrip()[:-3])
                    break
                buf.append(nxt)
            return "\n".join(buf)
        return line

    def interactive(self) -> int:
        self._banner()
        while True:
            line = self.read_prompt()
            if line is None:
                break
            if not line.strip():
                continue
            try:
                if line.lstrip().startswith("/"):
                    if not self.handle_command(line.strip()):
                        break
                    continue
                self.run_prompt(line)
            except KeyboardInterrupt:
                self.console.print("\n[dim]已中断[/]")
        self._save_history()
        self.engine.stop_all()
        self.console.print("[dim]已退出[/]")
        return 0

    def one_shot(self, prompt: str) -> int:
        try:
            results, _ = self._execute(prompt, self.max_tokens)
        except Exception as exc:
            self.console.print(Panel(Text(str(exc), style="bold red"), title="提示错误", border_style="red"))
            self.engine.stop_all()
            return 1
        self.render_results(results)
        self.engine.stop_all()
        return 0 if all(r.get("ok") for r in results.values()) else 1


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ("run", "list", "ls"):
        action = raw.pop(0)
        if action == "list" or action == "ls":
            raw = ["--list", *raw]
        elif raw and not raw[0].startswith("-"):
            model = raw.pop(0)
            raw = ["--model", model, *raw]
    argv = raw
    parser = argparse.ArgumentParser(
        prog="k11s",
        description="k11s DayDreamer 命令行 TUI（本地 llama.cpp 或远端 k11s 网关）",
    )
    parser.add_argument("-m", "--model", help="单模型模式")
    parser.add_argument("--compare", nargs="?", const="joint,dense", help="并排对比模型，默认 joint,dense")
    parser.add_argument("-p", "--prompt", help="一次性提示词，不进入交互")
    parser.add_argument("--tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"最多生成 token（默认 {DEFAULT_MAX_TOKENS}）")
    parser.add_argument("--threads", type=int, default=48, help="每模型线程数（本地模式，默认 48）")
    parser.add_argument("--format", choices=("chat", "raw"), default="chat", help="提示词格式（默认 chat 对话模板）")
    parser.add_argument("--think", action="store_true", help="启用 Qwen3 思考模式")
    parser.add_argument("--temperature", type=float, default=None, help="采样温度（默认 chat 0.7 / raw 0 贪心）")
    parser.add_argument("--top-p", type=float, default=0.8, help="top-p（默认 0.8）")
    parser.add_argument("--top-k", type=int, default=20, help="top-k（默认 20）")
    parser.add_argument("--repeat-penalty", type=float, default=1.1, help="重复惩罚（默认 1.1）")
    parser.add_argument("--raw", action="store_true", help="显示原始路由事件")
    parser.add_argument("--list", action="store_true", help="列出模型后退出")
    parser.add_argument(
        "--backend",
        choices=("auto", "local", "remote"),
        default=None,
        help="后端模式：auto/local/remote（默认读取 K11S_BACKEND 或 auto）",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"远端 k11s 网关地址（默认 {DEFAULT_BASE_URL}）")
    parser.add_argument("--api-key-file", default=str(DEFAULT_KEY_FILE), help="远端 API Key 文件路径")
    parser.add_argument("--api-key", default=None, help="远端 API Key（默认读取 K11S_API_KEY 或 key 文件）")
    parser.add_argument("--local-root", default=str(DEFAULT_LOCAL_ROOT), help=f"本地资产根目录（默认 {DEFAULT_LOCAL_ROOT}）")
    parser.add_argument("--binary", default=None, help="本地 llama-assoc 可执行文件路径")
    parser.add_argument("--tokenizer", default=None, help="本地 tokenizer.json 路径")
    args = parser.parse_args(argv)
    args.tokens = max(1, min(MAX_GENERATE_TOKENS, args.tokens))
    args.threads = max(1, min(128, args.threads))

    console = Console()
    local_root = Path(args.local_root).expanduser()
    binary = (
        Path(args.binary).expanduser()
        if args.binary
        else Path(
            os.environ.get(
                "K11S_LOCAL_BINARY",
                str(local_root / "build" / "llama.cpp" / "build" / "bin" / "llama-assoc"),
            )
        ).expanduser()
    )
    tokenizer_path = (
        Path(args.tokenizer).expanduser()
        if args.tokenizer
        else Path(
            os.environ.get(
                "K11S_LOCAL_TOKENIZER",
                str(local_root / "export" / "backbone" / "tokenizer.json"),
            )
        ).expanduser()
    )
    requested = (args.backend or os.environ.get("K11S_BACKEND", "auto")).strip().lower()
    if requested not in ("auto", "local", "remote"):
        console.print(f"[red]未知后端模式：{requested}（可选 auto/local/remote）[/]")
        return 2
    if requested == "auto":
        local_ready = (
            binary.is_file()
            and tokenizer_path.is_file()
            and (local_root / "models" / "joint-backbone-bf16.gguf").is_file()
        )
        mode = "local" if local_ready else "remote"
    else:
        mode = requested

    if mode == "local":
        if not tokenizer_path.is_file():
            console.print(f"[red]缺少 tokenizer：{tokenizer_path}[/]")
            return 1
        if not binary.is_file():
            console.print(f"[red]缺少 llama-assoc 可执行文件：{binary}[/]")
            return 1
        try:
            from tokenizers import Tokenizer
        except Exception as exc:
            console.print("[red]本地模式需要 tokenizers 依赖；可改用 --backend remote[/]")
            return 1
        try:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            console.print(f"[red]加载 tokenizer 失败：{exc}[/]")
            return 1
        models = default_models(local_root)
        engine: Any = Engine(args.threads, tokenizer, models, binary)
    else:
        api_key = (args.api_key or os.environ.get("K11S_API_KEY", "")).strip()
        if not api_key:
            key_path = Path(args.api_key_file).expanduser()
            try:
                api_key = key_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                console.print(f"[red]无法读取 k11s API Key：{key_path}（{exc}）[/]")
                return 1
        try:
            engine = RemoteEngine(args.base_url, api_key, default_models(None))
        except ValueError as exc:
            console.print(f"[red]{exc}[/]")
            return 2
        try:
            engine.refresh_models()
        except BackendError as exc:
            engine.last_error = str(exc)

    try:
        app = App(args, console, engine)
    except SystemExit as exc:
        console.print(f"[red]{exc}[/]")
        return 2
    if args.list:
        app.show_models()
        return 0
    if args.prompt is not None:
        return app.one_shot(args.prompt)
    return app.interactive()


if __name__ == "__main__":
    raise SystemExit(main())
