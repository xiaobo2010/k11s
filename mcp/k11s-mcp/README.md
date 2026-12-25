# k11s MCP 接入指南

[返回项目首页](../../README.md) · [可复制的提示词](PROMPTS.md) · [网关部署与回滚](../../docs/AGY_REMOTE.md)

客户端在本机启动 [server.py](server.py)，通过标准输入输出交换 JSON-RPC 消息。它按工具选择网关、本机记忆桥或 SSH。`/v1/agy/mcp` 只代理上游 AGY，直接连接该地址拿不到 k11s 的 GPU 或工作区工具。

## 先离线检查

使用 Linux 和 Python 3.12+。保留整个 `mcp/k11s-mcp/` 目录，单独复制 `server.py` 会缺少同目录的模块。以下命令从仓库根目录运行，不读凭据、不请求网关或模型：

```bash
env -i PATH="$PATH" HOME=/nonexistent K11S_BASE_URL=http://127.0.0.1:1 \
  K11S_SURFACE=remote python3 -IB mcp/k11s-mcp/server.py <<'JSONL'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"offline-check","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
JSONL
```

第一条响应包含 `serverInfo.name=k11s` 和当前角色的 `instructions`。第二条只应列出 `memory_search`、`memory_list`、`memory_profile`。这只能证明本地进程和工具清单正常，不能证明账号、回源或网关可用。

## 选择角色

| `K11S_SURFACE` | 附加变量 | 工具数 | `K11S_API_KEY_FILE` 的用途 |
|---|---|---:|---|
| `local` | `K11S_SPLIT_DISPATCH=1` | 31 | OpenCode 主控的 GPU 业务。工作区另用 `K11S_WORKSPACE_KEY_FILE` |
| `dispatcher` | 无 | 9 | OpenCode 调度员专用 `agy` |
| `dispatcher` | `K11S_DISPATCH_WORKSPACES=1` | 14 | Codex 主代理专用 `agy`。工作区另用 `K11S_WORKSPACE_KEY_FILE` |
| `remote` | 无 | 3 | 远端执行者专用 `memory`，仅在网关启用只读回源后分发 |
| `local`（默认） | 无 | 40 | 兼容模式，GPU、工作区和远端调度共用网关凭据，不适合分权 |

两个工作区入口都要求单独的 `agy` 凭据文件，缺失时不会改用主凭据。网关的 `agy` scope 同时允许工作区和调度；分发两把 Key 便于分别撤销，但不会把服务端权限拆成两种。操作同一工作区要沿用创建它的工作区 Key。`memory_relay` 仅供[本机回源进程](../../scripts/memory_relay.py)使用。

## 客户端配置

将 `/opt/k11s`、`/etc/k11s/keys/`、示例网关域名及工作区根目录换成自己的绝对路径和地址。凭据文件只允许运行账号读取，配置只写路径。`local` 下环境变量 `K11S_API_KEY` 优先于文件；避免继承其他项目的环境变量。务必显式设置 `K11S_BASE_URL` 和凭据路径，源码默认值面向原部署。

### OpenCode 主控和调度员

合并到 [OpenCode V2 的 `mcp.servers`](https://opencode.ai/docs/mcp-servers)。先只注册 `k11s` 即可管理工作区。示例将 `remote_dispatch` 保持禁用；在客户端配置权限，仅允许 `antigravity` 使用 `remote_dispatch_*`，确认授权后再移除 `disabled`。不要让主控或桥接会话继承调度工具。OpenCode Slim 会为未授权的 MCP server 生成 `<name>_*` deny，并在子会话权限尾部重新追加；调度 server 名不要以其它 server 名加下划线开头（例如 `k11s_` 会覆盖 `k11s_dispatch_*`），本仓库约定使用 `remote_dispatch`。

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "k11s": {
        "type": "local",
        "command": ["/usr/bin/python3", "-IB", "/opt/k11s/mcp/k11s-mcp/server.py"],
        "environment": {
          "K11S_SURFACE": "local",
          "K11S_SPLIT_DISPATCH": "1",
          "K11S_BASE_URL": "https://gpu.example.com",
          "K11S_API_KEY_FILE": "/etc/k11s/keys/gpu",
          "K11S_WORKSPACE_KEY_FILE": "/etc/k11s/keys/workspace",
          "K11S_SSH_HOST": "gpu-host"
        }
      },
      "remote_dispatch": {
        "type": "local",
        "disabled": true,
        "codemode": false,
        "command": ["/usr/bin/python3", "-IB", "/opt/k11s/mcp/k11s-mcp/server.py"],
        "environment": {
          "K11S_SURFACE": "dispatcher",
          "K11S_BASE_URL": "https://gpu.example.com",
          "K11S_API_KEY_FILE": "/etc/k11s/keys/dispatch",
          "K11S_AGY_REMOTE_CWD": "/srv/agy/workspaces"
        }
      }
    }
  }
}
```

### Codex 主代理

合并到本机 `config.toml`。只授权主代理使用此入口。工作区根目录 `K11S_AGY_REMOTE_CWD` 必须与网关的 `AGY_WORKSPACE_ROOT` 一致，派发时另传 `workspace_sync` 返回的具体 `cwd`。

```toml
[mcp_servers.k11s_remote]
command = "/usr/bin/python3"
args = ["-IB", "/opt/k11s/mcp/k11s-mcp/server.py"]
startup_timeout_sec = 20
tool_timeout_sec = 43200

[mcp_servers.k11s_remote.env]
K11S_SURFACE = "dispatcher"
K11S_DISPATCH_WORKSPACES = "1"
K11S_BASE_URL = "https://gpu.example.com"
K11S_API_KEY_FILE = "/etc/k11s/keys/dispatch"
K11S_WORKSPACE_KEY_FILE = "/etc/k11s/keys/workspace"
K11S_AGY_REMOTE_CWD = "/srv/agy/workspaces"
```

### 远端 AGY 只读记忆

此例假设网关与远端执行者同机。只在执行节点合并以下 `mcpServers` 片段，用 `env -i` 隔离继承的环境变量，按实际账号修改 `HOME`。示例 `demo` 对应本机项目 `/srv/projects/demo`，调用时显式传 `project: "demo"`。换项目要同时替换别名映射、网关 `MEMORY_RELAY_TAG` 和本机回源配置，按[项目标签生成规则](../../docs/AGY_REMOTE.md#本机主动回源)核对。

```json
{
  "mcpServers": {
    "k11s": {
      "command": "/usr/bin/env",
      "args": [
        "-i", "HOME=/home/ocremote", "PATH=/usr/bin:/bin",
        "K11S_SURFACE=remote",
        "K11S_BASE_URL=http://127.0.0.1:8787",
        "K11S_API_KEY_FILE=/etc/k11s/keys/memory-read",
        "K11S_MEMORY_PROJECT_ALIASES={\"demo\":\"opencode_project_459f750a7cb4d244\"}",
        "/usr/bin/python3", "-IB", "/opt/k11s/mcp/k11s-mcp/server.py"
      ]
    }
  }
}
```

本机 `memory_*` 默认访问 `127.0.0.1:4748/mcp`。远端通过 `/v1/memory/mcp` 查询；本机回源进程主动领取请求，不必暴露本机端口。`memory_profile` 返回精简的全局偏好、模式和工作流，不能当作项目授权。

可选终态捕获：核对 [agy_capture.py](agy_capture.py) 的 `LOCAL_PROJECT` 和 `BRIDGE_URL` 后，才在本机调度入口设 `K11S_AGY_CAPTURE=1`。这两项不会随上面的项目别名改变。客户端看到明确终态后尝试写入一次摘要，不保存原始指令或输出。未跟踪到终态或写入回执不明时可能漏记，不自动重放。

## 工具清单

表中使用 `tools/list` 返回的原名。客户端可能加注册名前缀，例如 `remote_dispatch_agy_remote_status`。参数以当前进程返回的 `inputSchema` 为准。

| 用途 | 工具 |
|---|---|
| 概览与通用 JSON 请求 | `overview`、`api` |
| GPU 作业与产物 | `jobs`、`job_get`、`job_cancel`、`job_download` |
| 训练与脚本 | `training_capabilities`、`training_submit`、`scripts` |
| 受管容器 | `containers`、`container_create`、`container_action`、`container_proxy`、`container_files` |
| acemusic | `acemusic_status`、`acemusic_start`、`acemusic_stop`、`acemusic_generate`、`acemusic_library` |
| 本机记忆 | `memory_search`、`memory_list`、`memory_get`、`memory_store`、`memory_tags`、`memory_profile`、`memory_stats` |
| 工作区 | `workspace_create`、`workspace_sync`、`workspace_diff`、`workspace_download`、`workspace_cleanup` |
| 远端 AGY 查询 | `agy_remote_usage`、`agy_remote_models`、`agy_remote_agents`、`agy_remote_sessions` |
| 远端 AGY 作业 | `agy_remote_run`、`agy_remote_run_sync`、`agy_remote_status`、`agy_remote_wait`、`agy_remote_cancel` |

`overview` 需要 `/v1/admin/status` 权限，并通过 SSH 查询 acemusic。仅核对普通 Key 时，用 `api` 发 `GET /v1/me`，无须增加管理员权限。`container_files` 和 acemusic 依赖 SSH，迁移前核对 [server.py](server.py) 中的远端 CLI、模型、输出和卷路径。工作区、AGY 调度和记忆回源不要求 SSH。

## 常见问题

| 现象 | 处理 |
|---|---|
| 主控看见 40 项工具 | 核对 `K11S_SPLIT_DISPATCH=1` 是否传入主控进程。调度员只应有 9 项 |
| `503 agy_dispatch_paused` | 网关暂停了 AGY 代理。不要重试派发或改走 `api`；工作区可独立使用 |
| `503 memory_relay_offline` | 检查本机回源服务及 `/v1/memory/status` 的 `relay.online`，勿切到另一记忆库 |
| 同步或派发时连接中断 | 同步查 `workspace_diff` 的 `synced`；作业查原 `job_id`。无法确认时保留现场，不重复提交 |
| 下载或清理时摘要不符 | 确认所有写入停止，从第一页重新检查 `workspace_diff`，不要跳过摘要校验 |
