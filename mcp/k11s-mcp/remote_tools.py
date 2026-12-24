from __future__ import annotations

import json
import os
from pathlib import Path

import mcp_transport

DEFAULT_MEMORY_ALIASES = {
    "xiaobo2010": "opencode_project_11eb7869349d9949",
}
DEFAULT_REMOTE_PROJECT = "xiaobo2010"
VALID_SURFACES = ("local", "remote", "dispatcher")
REMOTE_MEMORY_TOOL_NAMES = ("memory_search", "memory_list", "memory_profile")
MEMORY_TOOL_NAMES = (
    "memory_search",
    "memory_list",
    "memory_get",
    "memory_store",
    "memory_tags",
    "memory_profile",
    "memory_stats",
)
AGY_REMOTE_TOOL_NAMES = (
    "agy_remote_run",
    "agy_remote_run_sync",
    "agy_remote_status",
    "agy_remote_wait",
    "agy_remote_cancel",
    "agy_remote_usage",
    "agy_remote_models",
    "agy_remote_agents",
    "agy_remote_sessions",
)
READ_ONLY_MEMORY_TOOLS = frozenset(
    {
        "memory_search",
        "memory_list",
        "memory_get",
        "memory_tags",
        "memory_profile",
        "memory_stats",
    }
)
READ_ONLY_AGY_TOOLS = frozenset(
    {
        "agy_status",
        "agy_wait",
        "agy_usage",
        "list_models",
        "list_agents",
        "list_sessions",
    }
)
_AGY_REMOTE_UPSTREAM = {
    "agy_remote_run": "agy_run",
    "agy_remote_run_sync": "agy_run_sync",
    "agy_remote_status": "agy_status",
    "agy_remote_wait": "agy_wait",
    "agy_remote_cancel": "agy_cancel",
    "agy_remote_usage": "agy_usage",
    "agy_remote_models": "list_models",
    "agy_remote_agents": "list_agents",
    "agy_remote_sessions": "list_sessions",
}


class RemoteToolError(Exception):
    pass


def resolve_surface(raw):
    value = (raw or "").strip().lower() or "local"
    if value in VALID_SURFACES:
        return value, None
    return "invalid", f"无效的 K11S_SURFACE: {value!r}，允许值: {', '.join(VALID_SURFACES)}"


def default_memory_url(base_url, surface):
    override = os.environ.get("K11S_MEMORY_MCP_URL", "").strip()
    if override:
        return override
    if surface == "remote":
        return base_url.rstrip("/") + "/v1/memory/mcp"
    return "http://127.0.0.1:4748/mcp"


def default_agy_url(base_url):
    override = os.environ.get("K11S_AGY_MCP_URL", "").strip()
    if override:
        return override
    return base_url.rstrip("/") + "/v1/agy/mcp"


def load_api_key_file(error_cls=RemoteToolError):
    raw = os.environ.get("K11S_API_KEY_FILE", "").strip()
    if not raw:
        raise error_cls("需要设置 K11S_API_KEY_FILE")
    path = Path(raw).expanduser()
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise error_cls("无法读取 K11S_API_KEY_FILE 指定的 key 文件") from exc
    if not text:
        raise error_cls("K11S_API_KEY_FILE key 文件为空")
    return text


def memory_aliases(error_cls=RemoteToolError):
    aliases = dict(DEFAULT_MEMORY_ALIASES)
    raw = os.environ.get("K11S_MEMORY_PROJECT_ALIASES", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise error_cls(f"K11S_MEMORY_PROJECT_ALIASES 不是合法 JSON: {exc}") from exc
        if isinstance(parsed, dict):
            aliases.update({str(k): str(v) for k, v in parsed.items()})
    return aliases


def resolve_memory_project(
    tool_name,
    arguments,
    *,
    surface="local",
    aliases=None,
    error_cls=RemoteToolError,
    default_project=None,
):
    args = dict(arguments or {})
    if surface == "remote":
        project_value = args.get("project")
        if project_value is None or (isinstance(project_value, str) and not project_value.strip()):
            args["project"] = default_project or DEFAULT_REMOTE_PROJECT
    project = args.pop("project", None)
    if project is None:
        return args
    key = str(project).strip()
    if not key:
        raise error_cls("project 不能为空")
    if aliases is None:
        aliases = memory_aliases(error_cls=error_cls)
    tag = aliases.get(key)
    if not tag:
        raise error_cls(
            f"未登记的项目别名: {key}。可用别名: {', '.join(sorted(aliases))}；也可直接传 tag/projectPath"
        )
    if tool_name == "memory_store":
        if args.get("containerTag") and args.get("containerTag") != tag:
            raise error_cls("project 与 containerTag 冲突")
        args["containerTag"] = tag
        if (
            surface != "remote"
            and key == DEFAULT_REMOTE_PROJECT
            and aliases.get(DEFAULT_REMOTE_PROJECT) == DEFAULT_MEMORY_ALIASES[DEFAULT_REMOTE_PROJECT]
            and not args.get("projectPath")
        ):
            args["projectPath"] = "/home/xiaobo2010"
    else:
        existing = args.get("tag")
        if existing:
            tags = list(existing) if isinstance(existing, list) else [existing]
            if tag not in tags:
                tags.append(tag)
            args["tag"] = tags
        else:
            args["tag"] = tag
    return args


def prepare_memory_arguments(
    tool_name,
    arguments,
    *,
    surface,
    aliases=None,
    aliases_provider=None,
    error_cls=RemoteToolError,
):
    raw_args = arguments or {}
    needs_aliases = surface == "remote" or raw_args.get("project") is not None
    if aliases is None and needs_aliases:
        aliases = aliases_provider() if aliases_provider is not None else memory_aliases(error_cls=error_cls)
    args = resolve_memory_project(
        tool_name,
        arguments,
        surface=surface,
        aliases=aliases,
        error_cls=error_cls,
    )
    if surface != "remote" and tool_name == "memory_store" and not (args.get("containerTag") or args.get("projectPath")):
        raise error_cls("memory_store 需要 project（别名）、containerTag 或 projectPath 之一，避免写入无主容器")
    return args


def _is_tool_allowed_local_or_surface(surface, tool_name):
    if surface == "remote":
        return tool_name in REMOTE_MEMORY_TOOL_NAMES
    if surface == "dispatcher":
        return tool_name in AGY_REMOTE_TOOL_NAMES
    if surface == "local":
        return True
    return False


def is_tool_allowed(surface, tool_name):
    return _is_tool_allowed_local_or_surface(surface, tool_name)


def rejection_message(surface, tool_name):
    if surface == "remote":
        return f"当前 k11s 为 remote 面（只读记忆），未开放工具: {tool_name}"
    if surface == "dispatcher":
        return f"当前 k11s 为 dispatcher 面（仅 agy_remote_*），未开放工具: {tool_name}"
    if surface == "invalid":
        return "K11S_SURFACE 配置无效，工具面已关闭"
    return f"未开放工具: {tool_name}"


def instructions(surface, surface_error=None):
    if surface == "remote":
        return (
            "k11s remote 面（只读记忆）：仅开放指定项目的 memory_search、memory_list、memory_profile；"
            "未指定 project 时默认使用 xiaobo2010 别名；使用 K11S_API_KEY_FILE 专用 key；"
            "不提供 GPU 网关、容器、acemusic、工作区或 AGY 工具。"
            " 远端记忆仅限指定项目，不跨库、不写入、不递归检索；不可选择用户或切换记忆库；"
            "画像为本机用户全局精简画像（非项目专属），仅限指定项目权限读取，仅返回 preferences/patterns/workflows 精简条目并过滤敏感文本；"
            "自动捕获与画像更新由本机完成，远端无写权限；工具可见不代表服务就绪。"
            " 本地 AGY 与远端 AGY 分开：默认不得自动启用远端、自动登录或失败跨节点改派。"
        )
    if surface == "dispatcher":
        return (
            "k11s dispatcher 面：仅负责调度远端 AGY（agy_remote_*）；使用 K11S_API_KEY_FILE 专属 key；"
            "不提供本地 GPU、记忆或工作区工具。"
            " 调度由 OpenCode 独立 antigravity 子代理或 Codex 主代理管理，ocgo 不得外派；远端无写权限。"
            " 本地 AGY 与远端 AGY 分开：默认不得自动启用远端、自动登录或失败跨节点改派。"
            " 派发前必须取得明确授权，确认账号与工作区就绪并先查询额度；异步优先；"
            "使用同步返回的 cwd；网络中断先查询原任务，禁止重复下发；工具可见不代表服务就绪。"
        )
    if surface == "invalid":
        detail = f"（{surface_error}）" if surface_error else ""
        return f"k11s K11S_SURFACE 配置无效{detail}，工具面已关闭。允许值: local、remote、dispatcher。"
    return (
        "k11s local 面：提供 GPU gateway 与 acemusic 工具、本机 memory_*、工作区工具及远端 AGY 调度工具 agy_remote_*。"
        "Shared RTX 4090 has no arbitration between gateway and acemusic: check overview and stop acemusic before submitting GPU gateway jobs."
        " 本地 AGY 与远端 AGY 分开：默认不得自动启用远端、自动登录或失败跨节点改派。"
        " 远端 AGY 派发前必须取得明确授权，确认账号与工作区就绪并先查询额度；异步优先；使用同步返回的 cwd；"
        "网络中断先查询原任务，禁止重复下发；工具可见不代表服务就绪。"
        " 本机记忆默认直连本机 bridge，不是跨机共享库；离线时不换库、不写入、不递归检索。"
        " 自动捕获与画像更新由本机完成，远端无写权限。"
    )


def surface_tools(surface, gpu_tools, workspace_tools=()):
    if surface == "local":
        return list(gpu_tools) + list(MEMORY_TOOLS) + list(AGY_REMOTE_TOOLS) + list(workspace_tools)
    if surface == "remote":
        return list(REMOTE_MEMORY_TOOLS)
    if surface == "dispatcher":
        return list(AGY_REMOTE_TOOLS)
    return []


def call_memory_tool(
    tool_name,
    arguments,
    *,
    surface,
    memory_url,
    token=None,
    token_provider=None,
    aliases=None,
    aliases_provider=None,
    error_cls=RemoteToolError,
    transport_call=None,
    timeout=90,
):
    if surface not in ("local", "remote"):
        raise error_cls(f"当前 k11s 面不开放记忆工具: {surface}")
    if surface == "remote" and tool_name not in REMOTE_MEMORY_TOOL_NAMES:
        raise error_cls(f"remote 面仅开放只读工具: {', '.join(REMOTE_MEMORY_TOOL_NAMES)}，拒绝调用: {tool_name}")
    if surface == "local" and tool_name not in MEMORY_TOOL_NAMES:
        raise error_cls(f"未知记忆工具: {tool_name}")
    if arguments is not None and not isinstance(arguments, dict):
        raise error_cls("arguments 必须是对象")
    if surface == "remote":
        allowed = _REMOTE_MEMORY_ALLOWED_ARGS[tool_name]
        for key in (arguments or {}):
            if key not in allowed:
                raise error_cls(f"remote 面不支持参数: {key}")
    if token is None and token_provider is not None:
        token = token_provider()
    if surface == "remote" and not token:
        raise error_cls("remote 面需要有效的 K11S_API_KEY_FILE")
    args = prepare_memory_arguments(
        tool_name,
        arguments,
        surface=surface,
        aliases=aliases,
        aliases_provider=aliases_provider,
        error_cls=error_cls,
    )
    safe_retry = tool_name in READ_ONLY_MEMORY_TOOLS
    caller = transport_call or mcp_transport.mcp_call_tool
    return caller(
        memory_url,
        tool_name,
        args,
        token=token,
        timeout=timeout,
        safe_retry=safe_retry,
        error_cls=error_cls,
    )


def _validate_dispatcher_cwd(cwd, base, error_cls):
    if not isinstance(cwd, str) or not cwd.startswith("/") or "\\" in cwd or "\x00" in cwd:
        raise error_cls("dispatcher cwd 必须是绝对路径")
    base = (base or "").strip().rstrip("/")
    if not base or not base.startswith("/"):
        raise error_cls("AGY_REMOTE_CWD 配置无效")
    if os.path.normpath(cwd) != cwd:
        raise error_cls("dispatcher cwd 不允许穿越或冗余路径")
    prefix = base + "/"
    if not cwd.startswith(prefix):
        raise error_cls("dispatcher cwd 必须位于 AGY_REMOTE_CWD 下")
    parts = cwd[len(prefix):].split("/")
    if len(parts) != 2 or parts[1] != "work" or not parts[0] or parts[0] in (".", ".."):
        raise error_cls("dispatcher cwd 必须形如 {AGY_REMOTE_CWD}/<任务目录>/work")


def call_agy_tool(
    tool_name,
    arguments,
    *,
    surface,
    agy_url,
    agy_cwd=None,
    token=None,
    token_provider=None,
    error_cls=RemoteToolError,
    transport_call=None,
):
    if surface not in ("local", "dispatcher"):
        raise error_cls(f"当前 k11s 面不开放 agy_remote_* 工具: {surface}")
    if tool_name not in AGY_REMOTE_TOOL_NAMES:
        raise error_cls(f"未知 AGY 工具: {tool_name}")
    if arguments is not None and not isinstance(arguments, dict):
        raise error_cls("arguments 必须是对象")
    upstream_name = _AGY_REMOTE_UPSTREAM.get(tool_name, tool_name)
    args = dict(arguments or {})
    if surface == "dispatcher":
        if "dirs" in args and args.get("dirs") is not None:
            raise error_cls("dispatcher 面拒绝 dirs 参数")
        if upstream_name in ("agy_run", "agy_run_sync"):
            cwd = args.get("cwd")
            if not isinstance(cwd, str) or not cwd:
                raise error_cls("dispatcher 面 run/run_sync 必须显式传入 cwd")
            _validate_dispatcher_cwd(cwd, agy_cwd, error_cls)
    if token is None and token_provider is not None:
        token = token_provider()
    if surface == "dispatcher" and not token:
        raise error_cls("dispatcher 面需要有效的 K11S_API_KEY_FILE")
    if upstream_name in ("agy_run", "agy_run_sync", "list_agents") and not args.get("cwd"):
        if agy_cwd:
            args["cwd"] = agy_cwd
    base_timeout = 120 if upstream_name in ("agy_run_sync", "agy_wait") else 60
    if upstream_name == "agy_usage":
        base_timeout = 45
    timeout = mcp_transport.coordinate_timeout(base_timeout, args)
    safe_retry = upstream_name in READ_ONLY_AGY_TOOLS
    caller = transport_call or mcp_transport.mcp_call_tool
    return caller(
        agy_url,
        upstream_name,
        args,
        token=token,
        timeout=timeout,
        safe_retry=safe_retry,
        error_cls=error_cls,
    )


_MEMORY_EXTRA_PROPS = {
    "project": {
        "type": "string",
        "description": "项目别名（如 xiaobo2010），映射到稳定的 opencode-mem 容器标签",
    },
}
MEMORY_TOOLS = [
    {
        "name": "memory_search",
        "description": "语义搜索本机 bridge 的 opencode-mem 记忆库（默认直连本机 bridge，非跨机共享）。只读，结果经敏感信息过滤并受 UTF-8 字节上限裁剪。可用 project 别名做项目过滤。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "project": _MEMORY_EXTRA_PROPS["project"],
                "projectPath": {"type": "string"},
                "tag": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "pageSize": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_list",
        "description": "列出本机 bridge 的 opencode-mem 记忆（时间线分页），可按 project 别名/标签过滤。只读，结果经敏感信息过滤并受 UTF-8 字节上限裁剪。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": _MEMORY_EXTRA_PROPS["project"],
                "projectPath": {"type": "string"},
                "tag": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "pageSize": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
                "includePrompts": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "memory_get",
        "description": "按记忆 ID 获取本机 bridge 单条记忆完整内容与元数据。只读。",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string", "minLength": 1}},
            "required": ["id"],
        },
    },
    {
        "name": "memory_store",
        "description": "向本机 bridge 的 opencode-mem 记忆库写入一条新记忆。必须提供 project（别名）、containerTag 或 projectPath 之一。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "minLength": 1},
                "project": _MEMORY_EXTRA_PROPS["project"],
                "projectPath": {"type": "string"},
                "containerTag": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "type": {"type": "string"},
                "displayName": {"type": "string"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_tags",
        "description": "列出本机 bridge 的 opencode-mem 项目与用户容器标签。只读。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_profile",
        "description": "获取本机 bridge 的 opencode-mem 本机用户全局精简画像（非项目专属；仅 preferences/patterns/workflows 精简条目，过滤敏感文本并限制条目数与字节数）。只读，画像学习由本机完成。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_stats",
        "description": "获取本机 bridge 的 opencode-mem 统计信息（记忆数、分片、画像、每日统计）。只读。",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

REMOTE_MEMORY_TOOLS = [
    {
        "name": "memory_search",
        "description": "只读搜索远端指定项目记忆。project 默认 xiaobo2010；不跨库、不写入、不递归检索；结果经敏感信息过滤并受 UTF-8 字节上限裁剪。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "project": _MEMORY_EXTRA_PROPS["project"],
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "pageSize": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_list",
        "description": "只读列出远端指定项目记忆。project 默认 xiaobo2010；不跨库、不写入、不递归检索；结果经敏感信息过滤并受 UTF-8 字节上限裁剪。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": _MEMORY_EXTRA_PROPS["project"],
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "pageSize": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_profile",
        "description": "只读获取本机用户全局精简画像（非项目专属），仅在已配置的单项目权限下读取；仅返回 preferences/patterns/workflows 精简条目并过滤敏感文本。project 默认 xiaobo2010；不可选择用户或跨库，不写入、不递归检索；自动捕获与画像更新由本机完成，远端无写权限。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": _MEMORY_EXTRA_PROPS["project"],
            },
            "additionalProperties": False,
        },
    },
]
_REMOTE_MEMORY_ALLOWED_ARGS = {
    "memory_search": frozenset({"query", "project", "page", "pageSize"}),
    "memory_list": frozenset({"project", "page", "pageSize"}),
    "memory_profile": frozenset({"project"}),
}
_AGY_RUN_PROPS = {
    "prompt": {"type": "string"},
    "model": {"type": "string"},
    "effort": {"type": "string", "enum": ["low", "medium", "high", "xhigh"]},
    "mode": {"type": "string", "enum": ["accept-edits"]},
    "agent": {"type": "string"},
    "sandbox": {"type": "boolean"},
    "dirs": {"type": ["array", "null"], "items": {"type": "string"}},
    "project_rules": {"type": ["boolean", "null"]},
    "conversation_id": {"type": "string"},
    "continue_latest": {"type": "boolean"},
    "cwd": {"type": "string"},
    "timeout": {"type": "string"},
    "json_schema": {"type": "string"},
    "priority": {"type": "string", "enum": ["normal", "optional"]},
    "idempotency_key": {"type": "string"},
}
AGY_REMOTE_TOOLS = [
    {
        "name": "agy_remote_run",
        "description": "在远端 AGY 上异步外派任务（经网关代理）。返回 job_id。仅在明确授权、账号与工作区就绪并查询额度后使用；网络中断先查询原任务，禁止重复下发。",
        "inputSchema": {
            "type": "object",
            "properties": dict(_AGY_RUN_PROPS),
            "required": ["prompt"],
        },
    },
    {
        "name": "agy_remote_run_sync",
        "description": "在远端 AGY 上同步外派任务并等待结果（受 wait 上限约束）。异步优先；使用同步返回的 cwd；仅在明确授权、账号与工作区就绪并查询额度后使用；网络中断先查询原任务，禁止重复下发。",
        "inputSchema": {
            "type": "object",
            "properties": {**_AGY_RUN_PROPS, "wait": {"type": "string"}},
            "required": ["prompt"],
        },
    },
    {
        "name": "agy_remote_status",
        "description": "查询远端 AGY 任务状态（非阻塞）。网络中断后先查询原任务确认状态。",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "agy_remote_wait",
        "description": "阻塞等待远端 AGY 任务完成（受 wait 上限约束）。",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}, "wait": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "agy_remote_cancel",
        "description": "取消远端 AGY 任务。",
        "inputSchema": {
            "type": "object",
            "properties": {"job_id": {"type": "string"}},
            "required": ["job_id"],
        },
    },
    {
        "name": "agy_remote_usage",
        "description": "查询远端 AGY 账号配额余量。派发前先查询额度。",
        "inputSchema": {
            "type": "object",
            "properties": {"max_age": {"type": "string"}},
        },
    },
    {
        "name": "agy_remote_models",
        "description": "列出远端 AGY 可用模型 id。",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "agy_remote_agents",
        "description": "列出远端 AGY 可用 agent 名称。",
        "inputSchema": {
            "type": "object",
            "properties": {"cwd": {"type": "string"}},
        },
    },
    {
        "name": "agy_remote_sessions",
        "description": "列出远端 AGY 会话（工作区目录 → conversation id）。",
        "inputSchema": {
            "type": "object",
            "properties": {"dir": {"type": "string"}},
        },
    },
]
