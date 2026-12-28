<h1 align="center">k11s — GPU 统一服务 API 网关</h1>

<p align="center">
  <b>把单机单卡的 GPU 工作负载统一收拢到一个 HTTPS + Bearer Key 入口</b><br/>
  Blender 渲染 · ComfyUI 工作流 · Ollama / llama.cpp · 受管容器 · 白名单训练 · MCP 与远端工作区
</p>

<p align="center">
  <a href="https://github.com/xiaobo2010/k11s/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/xiaobo2010/k11s/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-red.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white">
</p>

面向单机单卡（如 RTX 4090 24GB）环境的 FastAPI 网关，把 GPU 工作负载统一收拢到同一个 HTTPS + Bearer Key 入口：Blender 无头渲染（Docker 隔离 + 可选 ffmpeg NVENC 转码）、ComfyUI 工作流任务、Ollama / llama.cpp 推理、受管容器与白名单训练作业。单进程内通过全局 FIFO 租约仲裁，保证同一时间只有一个独占任务占用 GPU，并按实际持有租约的墙钟时间计费。

用 OpenCode 或 Codex 管理任务？从 [MCP 接入指南](mcp/k11s-mcp/README.md) 开始，按角色选用[提示词](mcp/k11s-mcp/PROMPTS.md)。只需要传文件或查询项目记忆时，可以保持远端 AGY 调度暂停。

<p align="center">
  <img src="docs/assets/console.png" alt="k11s 控制台预览" width="920">
  <br/>
  <sub>控制台预览（示意数据）：概览、配额、GPU 仲裁、主机负载与后端状态</sub>
</p>

## 核心能力

| 能力 | 说明 |
|---|---|
| Blender 无头渲染 | Docker 隔离（`--network none` + `--gpus all`）执行 `.blend` 渲染，AgX 色彩管理，支持 `PNG` / `JPEG` / `OPEN_EXR` 帧序列与可选的 ffmpeg NVENC 编码 |
| ComfyUI 工作流 | 上传工作流与输入文件，提交、轮询、超时中断与产物回收；按需拉起并在结束后释放显存 |
| 视频处理（ffmpeg NVENC） | 宿主机 `ffmpeg` CUDA/NVENC 执行 `transcode` / `cut` / `concat` / `overlay` 作业，输出 `result.mp4` 与 `video.log`，复用全局 GPU 租约与配额 |
| Ollama / llama.cpp | 白名单下的原生与 OpenAI 兼容推理代理、流式透传、推理结束自动卸载；支持实验性推理参数注入 |
| llama-assoc / k11s CLI | `/v1/llama-assoc/infer`（token ID）与 `/v1/llama-assoc/chat`（文本 prompt，网关 tokenize/decode、多模型切换、采样与 EOS 提前停止）；配套 `cli/k11s.py` 命令行 TUI 支持本地 llama.cpp 或远端 k11s 网关 |
| 受管容器 | 镜像白名单、CPU/内存/GPU 配额账本、幂等控制、端口发布与受鉴权代理、日志、空闲休眠与自动销毁 |
| 白名单训练 | `assoc_train` / `assoc_retriever` / `assoc_probe` 作业，资产哈希校验、断点恢复、隔离执行与产物下载 |
| MCP 与 AGY | 同一个 stdio 入口按角色提供 GPU 管理、工作区交付、远端作业调度或只读记忆查询。AGY 作业独立于 GPU 队列 |
| 远端工作区 | 按文件清单分块同步，单工作树最多 10 GiB、2,048 个文件。按摘要复核差异，下载到新目录后再验收 |
| 配额与公平调度 | 单 worker 全局 FIFO GPU 租约、按墙钟时间计费、周期自动重置、排队上限与取消/超时语义 |
| 控制台与 SSO | 自包含深色 SPA（无外部 CDN），Authentik `forward_auth` 登录、Key 绑定门禁与管理员后台 |
| 安全与归档 | Bearer Key 哈希存储、路径防穿越、防符号链接、CSP / HSTS、上传自动解包与产物 zip 打包 |

## 目录

- [核心能力](#核心能力)
- [架构与调度机制](#架构与调度机制)
- [快速开始](#快速开始)
- [相关文档](#相关文档)
- [MCP 接入与提示词](#mcp-接入与提示词)
- [API 与调用示例](#api-与调用示例)
- [统一错误格式与常见状态码](#统一错误格式与常见状态码)
- [配额、超时与取消语义](#配额超时与取消语义)
- [配置说明](#配置说明)
- [服务器部署步骤](#服务器部署步骤)
- [管理面板与安全防护](#管理面板与安全防护)
- [SSO 接入、Key 绑定制度与迁移说明](#sso-接入key-绑定制度与迁移说明)
- [目录结构](#目录结构)
- [已知限制](#已知限制)
- [许可证](#许可证)

## 架构与调度机制

```mermaid
flowchart LR
  Client["脚本 / APP<br/>Bearer gpuk_..."] --> Edge
  Browser["浏览器<br/>SSO 控制台"] --> Edge
  Agent["OpenCode / Codex"] -->|stdio| MCP["k11s MCP"]
  MCP --> Edge
  Edge["Caddy / Authentik / frpc<br/>HTTPS · forward_auth · 隧道"] --> API

  subgraph GW["k11s 网关进程（--workers 1）"]
    API["FastAPI"] --> Auth["Bearer / SSO 鉴权"]
    Auth --> Arbiter["GPU FIFO 仲裁与配额"]
    Auth --> Workspace["工作区与私有基线"]
    Auth --> Proxy["AGY MCP 代理"]
    Auth --> Relay["项目记忆请求队列（可选）"]
    Arbiter --> Jobs["JobManager / ContainerManager"]
    Jobs --> DB[(SQLite WAL)]
    Jobs --> Transfer["上传解包 / 产物打包"]
  end

  Proxy -. 授权后 .-> AGY["远端 agy-mcp"]
  LocalRelay["本机回源服务"] -->|主动长轮询| Edge
  LocalRelay --> Memory["本机记忆桥"]
  Jobs --> Blender["Blender 渲染<br/>Docker + ffmpeg NVENC"]
  Jobs --> Video["视频处理<br/>宿主机 ffmpeg NVENC"]
  Jobs --> ComfyUI["ComfyUI"]
  Jobs --> Ollama["Ollama / llama.cpp"]
  Jobs --> Containers["受管 Docker 容器"]
  Jobs --> Training["白名单训练容器"]
```

- 运行模式：Uvicorn 单 worker（`--workers 1`），进程内维护 `GpuArbiter` FIFO 队列和 `JobManager` 后台调度协程。
- 状态持久化：使用 Python 标准库 `sqlite3`（WAL 模式），记录 API Key、任务状态（`queued` / `running` / `succeeded` / `failed` / `canceled` / `timed_out`）以及每次租约的 `usage_events`。
- 重启恢复：网关启动时将数据库中遗留的 `running` 任务标记为 `failed`（`error_code: gateway_restarted`），将 `queued` 任务按创建时间顺序重新入队。
- 后端按需启停：ComfyUI 和 Ollama 在租约内按需通过 `sudo -n /usr/bin/systemctl start` 拉起；Ollama 只读 GET 在服务未运行且 `OLLAMA_AUTO_START=true` 时也会按需拉起（不取 GPU 租约、不计费）；ComfyUI 任务结束后调用 `/free` 释放显存并按配置停止 `comfyui.service`；Ollama 每次推理请求结束后发送 `{"model": ..., "keep_alive": 0}` 卸载模型。
- Blender 隔离：通过 `docker run --rm --network none --gpus all` 启动容器执行渲染，强制 `--factory-startup --disable-autoexec` 和 AgX 色彩管理。

## 快速开始

```bash
git clone https://github.com/xiaobo2010/k11s.git
cd k11s

python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python -m app.cli init-db
python -m app.cli create-key \
  --name dev-client \
  --scopes blender,comfyui,ollama \
  --gpu-seconds-limit 3600 \
  --max-call-seconds 600

uvicorn app.main:app --host 127.0.0.1 --port 8787 --workers 1
```

启动后：

- `GET /healthz` 返回 `{"status":"ok"}`；
- `GET /docs` 提供 Swagger UI，`GET /openapi.json` 提供 OpenAPI Schema；
- 浏览器访问 `/admin`（`Accept: text/html` 访问 `/`）打开控制台；生产控制台需按[部署步骤](#服务器部署步骤)与 [SSO 接入](#sso-接入key-绑定制度与迁移说明)配置反代身份头；
- 运行离线测试：`pip install -r requirements-dev.txt && python -m pytest -q`。

生产环境请使用 systemd 模板 [deploy/gpu-gateway.service](deploy/gpu-gateway.service) 与 sudoers 模板 [deploy/sudoers.gpugw](deploy/sudoers.gpugw)，完整步骤见[服务器部署步骤](#服务器部署步骤)。

## 相关文档

| 文档 | 内容 |
|---|---|
| [docs/TRAINING_API.md](docs/TRAINING_API.md) | 训练任务 API：能力查询、作业提交、恢复训练、metrics / logs / checkpoint 下载 |
| [docs/CONTAINER_HOST_API.md](docs/CONTAINER_HOST_API.md) | 容器托管 Host API 设计与接口说明：配额、生命周期、幂等、端口代理与审计 |
| [docs/CONTAINER_HOST_ROADMAP.md](docs/CONTAINER_HOST_ROADMAP.md) | 容器托管 API 演进规划 |
| [docs/AGY_REMOTE.md](docs/AGY_REMOTE.md) | AGY 任务工作区、记忆回源、验收与回滚 |
| [docs/GOOGLE_DRIVE.md](docs/GOOGLE_DRIVE.md) | OCI-ARM 上的 Google Drive 网关、OAuth 准备、出口路由与验证 |
| [MCP 接入指南](mcp/k11s-mcp/README.md) | OpenCode、Codex 和远端 AGY 配置，工具清单与离线自检 |
| [MCP 提示词](mcp/k11s-mcp/PROMPTS.md) | 主控、调度员、执行者的规则以及任务简报示例 |
| 运行时 `/docs`、`/openapi.json` | 由 FastAPI 自动生成的交互式接口文档与 OpenAPI Schema |

## MCP 接入与提示词

将整个 [`mcp/k11s-mcp/`](mcp/k11s-mcp/) 放在运行客户端的机器上，由客户端用 Python 3.12+ 启动 `server.py`。stdio 服务只依赖标准库，不用启动本地 FastAPI。先按[接入指南](mcp/k11s-mcp/README.md)离线枚举工具，再配置自己的网关地址和专用凭据文件。

| 角色 | 注册名 | 工具数 | 谁做什么 |
|---|---|---:|---|
| OpenCode 主控 | `k11s` | 31 | 管理 GPU、本机记忆和工作区，负责最终验收 |
| OpenCode 的 `antigravity` 子代理 | `remote_dispatch` | 9 | 仅管理远端 AGY 作业 |
| Codex 主代理 | `k11s_remote` | 14 | 直接管理工作区与远端作业，不经 OpenCode 转派 |
| 远端 AGY | `k11s` | 3 | 只读授权项目记忆和精简的全局用户画像 |

未分工的 `local` 默认列出 40 项工具。上表需要显式配置角色及客户端权限，注册名和[提示词](mcp/k11s-mcp/PROMPTS.md)本身不限制权限。共享 GPU 时，先查 `overview`，确认 acemusic 已停再提交 GPU 作业。

[网关配置模板](deploy/gpu-gateway.service.d/20-agy-workspaces.conf)显式设 `AGY_DISPATCH_PAUSED=true`，只拦截 `/v1/agy/mcp`。这不会停掉上游服务的后台任务。首次启用前请核对[账号、资源限制和记忆回源](docs/AGY_REMOTE.md)。

## API 与调用示例

### API 路由总览

| 类别 | 路径 | 鉴权 |
|---|---|---|
| 服务发现 | `GET /`、`GET /healthz`、`GET /admin`、`GET /docs`、`GET /openapi.json` | 公开（`/` 按 `Accept` 返回 SPA 或 JSON） |
| 自身信息 | `GET /v1/me`、`GET /v1/capabilities` | Bearer |
| AGY | `/v1/agy/mcp`、`/v1/agy/workspaces` 及子路径 | Bearer + `agy` scope |
| 项目记忆 | `/v1/memory/mcp`、`/v1/memory/status` | Bearer + `memory` scope |
| 本机回源 | `/v1/memory/relay/next`、`/v1/memory/relay/reply` | Bearer + `memory_relay` scope |
| Blender | `POST /v1/blender/jobs` | Bearer + `blender` scope |
| ComfyUI | `POST /v1/comfyui/jobs` | Bearer + `comfyui` scope |
| 视频处理 | `POST /v1/video/jobs`、`GET /v1/video/capabilities` | Bearer + `video` scope（仅管理员授予） |
| 统一任务 | `/v1/jobs`、`/v1/jobs/{id}`、`/v1/jobs/{id}/cancel`、`/v1/jobs/{id}/artifacts/{name}`、`/v1/jobs/{id}/artifacts.zip` | Bearer |
| Ollama 代理 | `/v1/ollama/*`（只读 GET 白名单 + 推理 POST 白名单） | Bearer + `ollama` scope |
| llama-assoc | `/v1/llama-assoc/infer`、`/v1/llama-assoc/chat`、`/v1/llama-assoc/models` | Bearer + `ollama` scope |
| 受管容器 | `/v1/containers`、`/v1/containers/quota`、`/v1/containers/batch`、`/v1/containers/{id}/*` | Bearer + `containers` scope |
| 训练作业 | `/v1/training/jobs`、`/v1/training/capabilities`、`/v1/training/jobs/{id}/*` | Bearer + `training` scope |
| 管理接口 | `/v1/admin/*`（Key、任务、状态、容器镜像、审计、训练资产） | Bearer + `admin` scope |
| SSO 控制台 | `/v1/sso/*`（用户自助、绑定门禁、管理员接口） | Authentik 身份头 + 代理密钥 |

### 查询自身配额与能力

`GET /v1/me` 及 `/v1/admin/keys`（含创建、更新、查询、列表）均返回只读字段 `next_quota_reset_at`（UTC ISO 时间或禁用时为 `null`）与流量配额字段：`traffic_bytes_limit`（每月基础上限，`null` 表示不限）、`traffic_bytes_bonus`（当月额外配额，按 UTC 自然月重置清零）、`traffic_bytes_used`（当月进站 + 出站字节数）、`traffic_ingress_bytes`、`traffic_egress_bytes`、`traffic_bytes_remaining` 与 `next_traffic_reset_at`。`GET /v1/admin/status` 额外返回 `quota_reset` 对象（`last_quota_reset_at`、`next_quota_reset_at`、`interval_days` 与 `pending`，到期但因 GPU 占用等待时为 `true`，禁用时为 `false`）以及 `traffic_quota_reset`（当前 UTC 月份 `month` 与 `next_reset_at`）。

```bash
curl -sS https://gpu.example.com/v1/me \
  -H "Authorization: Bearer gpuk_xxx"
```

### 提交 Blender 渲染任务并下载产物

`params` 为可选 JSON 字符串，支持字段：`frames`、`step`、`samples`、`resolution`、`look`、`exposure`、`format`（`PNG` / `JPEG` / `OPEN_EXR`）、`denoise`、`film_transparent`、`fps`、`encode`、`codec`（`h264` / `hevc` / `av1`）、`crf`、`timeout_seconds`。注意 `encode=true` 仅支持 `PNG` 或 `JPEG`，选择 `OPEN_EXR` 时会在提交阶段被拒绝。

```bash
curl -sS -X POST https://gpu.example.com/v1/blender/jobs \
  -H "Authorization: Bearer gpuk_xxx" \
  -F "blend=@scene.blend" \
  -F 'params={"frames":"1-120","samples":64,"resolution":"1920x1080","look":"AgX - Medium High Contrast","format":"PNG","encode":true,"codec":"h264","crf":19,"fps":24}'

curl -sS https://gpu.example.com/v1/jobs/<job_id> \
  -H "Authorization: Bearer gpuk_xxx"

curl -sS -O https://gpu.example.com/v1/jobs/<job_id>/artifacts/render.mp4 \
  -H "Authorization: Bearer gpuk_xxx"
```

### 提交 ComfyUI 任务

```bash
curl -sS -X POST https://gpu.example.com/v1/comfyui/jobs \
  -H "Authorization: Bearer gpuk_xxx" \
  -F 'workflow={"3":{"class_type":"KSampler","inputs":{}}}' \
  -F "files=@input.png"
```

### 提交视频处理任务（ffmpeg NVENC）

`video` scope 仅可由管理员授予（普通用户不能通过 SSO 自助申请）。上传字节总量（`input` + 可选 `overlay`）受 Key 的 `max_upload_bytes` 限制，任务复用全局 FIFO GPU 租约，产物固定为 `result.mp4` 与 `video.log`（总大小受 `MAX_OUTPUT_BYTES` 限制）。共享 RTX 4090 时网关与 acemusic 之间无仲裁，提交视频任务前需先停止 acemusic。

- `GET /v1/video/capabilities`：返回支持的 `ops`、`ffmpeg` 版本、编码器探测结果、GPU 信息、当前 Key 限额与画质档位。
- `POST /v1/video/jobs`（`multipart/form-data`）：`input`（必填；`transcode`/`cut`/`overlay` 传视频文件，`concat` 传 `.zip`/`.tar.gz`/`.tgz` 归档；`overlay` 未传独立 `overlay` 文件时也可传包含主片与叠加物的归档）、`overlay`（可选，图片或视频）、`params`（必填 JSON 字符串，含 `op` 与对应参数）。

```bash
curl -sS -X POST https://gpu.example.com/v1/video/jobs \
  -H "Authorization: Bearer gpuk_xxx" \
  -F "input=@input.mp4" \
  -F 'params={"op":"transcode","codec":"h264","quality":"high","scale":"1280x720"}'
```

### 文件上传/下载自动打包压缩

启用后（`TRANSFER_ARCHIVE_ENABLED=true`，默认开启）：

- **Blender 上传**：`POST /v1/blender/jobs` 的 `blend` 字段除 `.blend` 外，还接受 `.zip` / `.tar.gz` / `.tgz`。归档会被安全解包到任务的 `input` 目录，自动定位 `.blend` 并规范为 `scene.blend`；若 `.blend` 位于子目录（如 `project/scene.blend`），会把该目录内容提升到 `input` 根目录以保留相对纹理路径。归档内必须包含且仅包含一个同级（最浅层）`.blend` 文件。
- **ComfyUI 上传**：`files` 字段中的 `.zip` / `.tar.gz` / `.tgz` 会被自动解包为扁平输入文件（保留 basename，重名自动加数字前缀），无需逐个 multipart 上传，`params_summary.input_files` 会列出解包后的文件名。
- **产物打包下载**：`GET /v1/jobs/{job_id}/artifacts.zip`（Bearer）与 `GET /v1/sso/jobs/{job_id}/artifacts.zip`（SSO）会把任务当前所有产物打成 zip 返回；权限与单文件下载一致。zip 内文本类文件按 `TRANSFER_COMPRESS_LEVEL` 做 deflate，图片/视频/音频/已压缩格式直接 `STORED`，避免无意义的 CPU 消耗。
- **CPU 与安全限制**：解包/打包在后台线程执行，并受 `TRANSFER_COMPRESS_MAX_CONCURRENCY` 信号量限制；归档拒绝路径穿越、绝对路径、符号链接/硬链接/特殊文件、加密 zip；上传压缩字节数与解压后总大小均不超过 Key 的 `max_upload_bytes`，条目数不超过 `TRANSFER_ARCHIVE_MAX_FILES`。下载临时 zip 在 `data/tmp` 下生成，响应结束后删除，异常残留超过 24 小时在启动时清理。
- **关闭方式**：设置 `TRANSFER_ARCHIVE_ENABLED=false` 后，Blender 不再接受归档扩展名（返回 `400 archive_disabled`），ComfyUI 的 `.zip` 按普通输入文件上传，产物打包接口返回 `503 archive_disabled`。
- 归档错误码：`400 invalid_archive`（损坏、越界路径、符号链接、加密、多个同级 `.blend` 等）、`413 payload_too_large`（解压后大小超限）、`503 archive_disabled`（功能关闭时请求打包下载）。

### 调用 Ollama 推理与 OpenAI SDK

只读 GET 白名单：`/v1/ollama/v1/models`、`/v1/ollama/api/tags`、`/v1/ollama/api/ps`、`/v1/ollama/api/version`。
推理 POST 白名单：`/v1/ollama/v1/chat/completions`、`/v1/ollama/v1/completions`、`/v1/ollama/v1/embeddings`、`/v1/ollama/completion`、`/v1/ollama/api/chat`、`/v1/ollama/api/generate`、`/v1/ollama/api/embed`、`/v1/ollama/api/embeddings`。其余路径（包括 `/api/pull`、`/api/delete`、`/api/create`、`/api/push` 等）一律返回 `403`。

推理参数实验支持（`OLLAMA_PARAM_INJECTION_ENABLED=true` 时）：

- 请求体可带 `inference_params` 对象，或请求头 `X-Inference-Params`（JSON 对象字符串），两者合并时请求体优先；也可使用环境变量 `OLLAMA_DEFAULT_OPTIONS` 配置全局默认参数。注入字段会在转发前从 payload 中移除。
- 目标路径映射：`/api/chat`、`/api/generate`、`/api/embed`、`/api/embeddings` 参数合并进 `options`（优先级：默认参数 < 请求已有 `options` < 注入参数）；`/completion` 与 `/v1/*`（OpenAI 兼容）合并到 JSON 顶层（`/v1/*` 下 `num_predict` 自动映射为 `max_tokens`）。
- 参数键不设固定白名单，以兼容修改版 llama.cpp/Ollama 的实验参数；值仅支持字符串、数字（有限）、布尔、null 或标量数组，单次最多 `OLLAMA_MAX_INFERENCE_PARAMS` 个键，禁止覆盖 `model`、`messages`、`prompt`、`stream`、`keep_alive`、`options` 等保留字段。非法参数返回 `400 invalid_inference_params`。
- 探测就绪依次尝试 `/api/version`、`/api/tags`、`/v1/models`；后端服务名由 `OLLAMA_SERVICE_NAME` 指定；额外只读路径用 `OLLAMA_EXTRA_READONLY_PATHS` 添加。

```bash
# 修改推理参数（Ollama 原生接口）
curl -sS https://gpu.example.com/v1/ollama/api/generate \
  -H "Authorization: Bearer gpuk_xxx" -H "Content-Type: application/json" \
  -H 'X-Inference-Params: {"seed":42}' \
  -d '{"model":"qwen2.5:7b","prompt":"你好","stream":false,"inference_params":{"temperature":0.2,"top_p":0.9,"top_k":40,"num_ctx":8192,"min_p":0.05}}'
```

```bash
curl -sS https://gpu.example.com/v1/ollama/v1/chat/completions \
  -H "Authorization: Bearer gpuk_xxx" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:7b","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

OpenAI Python SDK 可将 `base_url` 设为 `https://gpu.example.com/v1/ollama/v1`，`api_key` 填入网关颁发的 `gpuk_...` Key。

### llama-assoc 对话推理与 `k11s` CLI

`llama-assoc` 接口默认关闭（`LLAMA_ASSOC_ENABLED=false`）；开启并配置 `LLAMA_ASSOC_BINARY`、`LLAMA_ASSOC_TOKENIZER` 与 `LLAMA_ASSOC_MODELS` 后提供：

- `GET /v1/llama-assoc/models`：返回已配置模型列表（`id`、`title`、`subtitle`、`assoc`、`available`）。
- `POST /v1/llama-assoc/chat`：文本 prompt 推理。请求字段 `model`、`prompt`，可选 `format`（`chat` 默认 / `raw`）、`think`（默认 `false`）、`generate`（默认 1024，上限 `LLAMA_ASSOC_MAX_GENERATE_TOKENS`）、`temperature`、`top_p`、`top_k`、`repeat_penalty`、`repeat_last_n`。以 `答案：` 结尾的 prompt 自动按 raw 处理；返回 `model`、`text`、`generated`、`generated_tokens`、`stopped`、`elapsed_ms`、`window_ms`、`path`、`trace`。
- `POST /v1/llama-assoc/infer`：兼容旧版的纯 token ID 接口（`ids`、`generate`），行为不变。
- 两个推理接口共用全局 FIFO GPU 租约（`kind="llama_assoc"`）与配额计费；请求仍在单进程锁下串行执行。`llama-assoc --server` 子进程按模型做 LRU 常驻缓存（`LLAMA_ASSOC_MAX_RESIDENT_MODELS`，默认 2），重复请求和 `--compare` 来回切换同一组模型时无需反复加载权重；超过上限时淘汰最久未用模型。

CLI 位于 `cli/k11s.py`，自动选择后端：检测到本地资产时用本地 llama.cpp 子进程，否则连接远端 k11s 网关（`--backend auto|local|remote` 可强制）。本地和远端引擎共用统一的 `generate`/`prompt_tokens` 接口；远端模式复用 HTTP keep-alive 连接池，避免每次推理重复 TLS 握手。本地模式默认 `--threads 48`。

```bash
k11s list
k11s run base-0.6b
k11s --compare joint,dense
k11s --compare joint-0.6b,base-0.6b -p '用两句话解释光合作用' --tokens 256
k11s --backend local list                       # xiaoboserver 上用本地 llama.cpp
k11s --backend remote --base-url https://gpuapi.xiaobocloud.fun run base
```

CLI 环境变量：`K11S_BACKEND`（`auto`）、`K11S_BASE_URL`（默认 `https://gpuapi.xiaobocloud.fun`）、`K11S_API_KEY_FILE`（默认 `~/.config/opencode/credentials/gpu-gateway-admin-key`）、`K11S_API_KEY`（优先于 key 文件）、`K11S_LOCAL_ROOT`（默认 `/ssd/7a40/assoc-r9-1p7b`）、`K11S_LOCAL_BINARY`、`K11S_LOCAL_TOKENIZER`。本地模式需要 Python `rich` 与 `tokenizers`；远端模式只需要 `rich` 和标准库。

## 统一错误格式与常见状态码

所有错误响应采用统一 JSON 结构：

```json
{
  "error": {
    "code": "quota_exceeded",
    "message": "GPU 配额已耗尽"
  }
}
```

| HTTP 状态码 | code | 说明 |
|---|---|---|
| `400` | `invalid_request` / `invalid_timeout` / `invalid_archive` / `archive_disabled` | 非法文件名、空文件、JSON 格式错误、无效超时值、归档损坏/不安全/含多个同级 `.blend`，或关闭压缩功能后上传归档 |
| `401` | `unauthorized` / `key_revoked` | 缺少 Token、格式错误、Key 不存在或已吊销 |
| `402` | `quota_exceeded` | GPU 配额已耗尽或剩余不足 1 秒 |
| `429` | `traffic_quota_exceeded` | 当月流量配额（进站 + 出站）已耗尽或请求 `Content-Length` 超出剩余额度，附带 `Retry-After`（距离下月重置的秒数） |
| `403` | `forbidden` / `insufficient_scope` / `key_disabled` | 缺少对应 scope、访问他人任务、Key 已禁用或调用 Ollama 禁止路径 |
| `404` | `not_found` | 任务、Key 或产物文件不存在 |
| `409` | `conflict` | 任务已处于终态，无法取消 |
| `413` | `payload_too_large` | 上传文件或请求体超出限制 |
| `422` | `validation_error` | 参数白名单或范围校验失败 |
| `502` | `backend_unavailable` | 无法连接到后端服务 |
| `503` | `gpu_busy` / `backend_unavailable` / `archive_disabled` | 排队等待租约超时（带 `Retry-After`）、未开启自动启动、后端启动失败或关闭压缩功能后请求产物打包下载 |
| `504` | `backend_timeout` | 等待服务就绪或同步推理上游响应超时 |

## 配额、超时与取消语义

1. 租约与计费范围：
   - 必须持有 GPU 租约的操作：Blender 任务、ComfyUI 任务、Ollama 推理 POST 请求。
   - 不取租约也不扣配额的操作：Ollama 只读 GET（`/v1/models`、`/api/tags`、`/api/ps`、`/api/version`）、任务查询、产物下载、管理接口。若 Ollama 尚未运行且 `OLLAMA_AUTO_START=true`，只读 GET 会先拉起 `ollama.service` 并轮询 `/api/version` 就绪后转发（仍不取租约、不计费）；未开启自动启动或启动失败返回 `503`（`backend_unavailable`），等待就绪超时返回 `504`（`backend_timeout`）。
   - 租约交接与计费：GPU 仲裁采用显式预留交接机制，租约释放时将名额直接预留给队列头部等待者，交接期间新请求必须排队，防止双持有；排队及交接唤醒等待时间不计入配额，从真正持有租约到释放租约的实际墙钟时间按秒向上取整（至少 1 秒）计入 `gpu_seconds_used` 并写入 `usage_events`。
2. 有效超时计算：
   - 每次调用的有效超时为 `min(请求指定的 timeout_seconds, key.max_call_seconds, 剩余配额秒数)`。
   - 剩余配额 `<= 0` 时直接返回 `402`（`quota_exceeded`）。
   - 任务出队拿到租约后若发现剩余配额不足 1 秒，立即标记 `timed_out` 并释放租约。
   - 执行过程中触及有效超时：Blender 强制 `docker rm -f` 并终止 `ffmpeg`，ComfyUI 调用 `/interrupt`，Ollama 关闭上游流或返回 `504`；已消耗的墙钟秒数照常结算。
3. Ollama 排队超时：
   - 同步推理请求等待 GPU 租约超过 `key.max_queue_wait_seconds` 时，返回 `503`（`error.code: gpu_busy`）并附带 `Retry-After: 5`。
4. 取消与吊销：
   - 取消 `queued` 任务直接变为 `canceled`；取消 `running` 任务会通知后端终止容器/编码或发送 `/interrupt`。
   - 吊销 API Key 后，后续请求立即返回 `401`（`key_revoked`），该 Key 名下所有处于 `queued` 状态的任务自动取消；正在 `running` 的任务会继续执行直到完成或超时，并正常记录用量。
5. 周期性配额自动重置：
   - 每个 API Key 的 `gpu_seconds_limit` 为单周期累计配额上限，网关默认每 7 天（`QUOTA_RESET_INTERVAL_DAYS=7`）自动将所有 Key 的 `gpu_seconds_used` 清零，`gpu_seconds_limit` 保持不变。
   - 重置锚点 `last_quota_reset_at`（UTC ISO）持久化在 SQLite `meta` 表中。首次新建数据库初始化时写入当前时间且不立刻清零；网关重启后按持久化锚点判断是否已到 `last_quota_reset_at + interval_days`，若已到期（即使跨越多个周期）在启动后执行一次重置并将锚点推进到当前执行时间，避免重启漏重置或重复重置。
   - 当 `QUOTA_RESET_INTERVAL_DAYS <= 0` 时禁用自动重置，不更新锚点、不执行清零，所有 Key 与状态接口返回的 `next_quota_reset_at` 均为 `null`；若之后重新启用且库中尚无锚点，首次运行时补写当前时间为锚点而不清零。
   - 到期检查时若 GPU 租约正被占用或排队中（`arbiter.is_busy`），本次自动重置会延后到下一次空闲检查时执行（期间 `pending=true`），避免跨重置点执行的任务把整段耗时错误计入新周期；若在非占用窗口极短时间内存在即将释放的计费租约，释放时的 `add_key_gpu_usage` 计入新周期。
   - 手动调用 `POST /v1/admin/keys/{id}/reset-usage` 清零指定 Key 的 `gpu_seconds_used` 以及当月流量统计（`traffic_bytes_used`、`traffic_ingress_bytes`、`traffic_egress_bytes`），不清除流量上限/当月额外配额，不影响全局 `last_quota_reset_at`；自动重置也不会删除历史 `usage_events` 明细。
6. 流量配额（按 API Key、按月）：
   - 网关对带有效 Bearer API Key 的 HTTP 请求统计真实传输的请求体字节（进站）与响应体字节（出站），两者合计写入 `traffic_bytes_used`，同时分别记录 `traffic_ingress_bytes`、`traffic_egress_bytes`；未认证请求、SSO 控制台请求与本地回环代理流量不归入任何 Key。流式响应/中断请求按实际收发字节结算。
   - 每个 Key 的生效上限为 `traffic_bytes_limit + traffic_bytes_bonus`（`traffic_bytes_limit=null` 表示不限）；`traffic_bytes_bonus` 用于临时追加当月额度，UTC 自然月切换时自动清零，基础上限 `traffic_bytes_limit` 保持不变。
   - 额度耗尽或请求 `Content-Length` 大于剩余额度时返回 `429`（`error.code: traffic_quota_exceeded`，带 `Retry-After`）；`/v1/me` 仍可访问用于查询用量，但同样计入流量。配额在请求边界检查，已开始的请求/流会完整结束并在结束后记账，因此单次请求可能小幅超出剩余额度。
   - 月度锚点 `traffic_quota_month`（UTC `YYYY-MM`）持久化在 SQLite `meta` 表；网关启动及每个 HTTP 请求处理前会自动检测并清零所有 Key 的 `traffic_bytes_used`、`traffic_ingress_bytes`、`traffic_egress_bytes` 与 `traffic_bytes_bonus`。管理接口 `PATCH /v1/admin/keys/{id}` 支持设置 `traffic_bytes_limit`、`traffic_bytes_bonus` 或 `clear_traffic_bytes_limit=true`。

## 配置说明

网关按以下顺序读取配置，真实环境变量优先于项目根目录下的 `.env` 文件：

<details>
<summary><b>展开网关环境变量列表</b></summary>

| 变量名 | 默认值 | 说明 |
|---|---|---|
| `GPU_GATEWAY_DATA_DIR` | `<项目目录>/data` | SQLite 数据库与任务工作目录根路径（`.env.example` 示例为 `/opt/gpu-gateway/data`） |
| `GPU_GATEWAY_BIND` | `127.0.0.1` | 监听地址 |
| `GPU_GATEWAY_PORT` | `8787` | 监听端口 |
| `AGY_WORKSPACE_ROOT` | 空 | 独立的工作区根目录，必须为绝对路径。未设置时工作区接口返回 503 |
| `AGY_DISPATCH_PAUSED` | `false` | 设为 `true` 暂停 AGY 代理；仓库内的工作区 drop-in 已设为 `true` |
| `AGY_MCP_URL` | `http://127.0.0.1:8765/mcp` | 网关访问的 AGY 上游 |
| `AGY_MCP_HTTP_TOKEN_FILE` | 空 | 上游认证文件路径；环境变量 `AGY_MCP_HTTP_TOKEN` 非空时优先 |
| `MEMORY_RELAY_TAG` | 空 | 指定单项目标签后启用只读回源。留空走直连代理，不保证只读 |
| `MEMORY_MCP_URL` | `http://127.0.0.1:4748/mcp` | 仅直连模式使用的记忆上游 |
| `MEMORY_MCP_TOKEN_FILE` | 空 | 直连上游认证文件路径；环境变量 `MEMORY_MCP_TOKEN` 非空时优先 |
| `GPU_GATEWAY_PUBLIC_BASE_URL` | `http://127.0.0.1:8787` | 对外入口地址（用于 `/` 返回信息；`.env.example` 示例为 `https://gpu.example.com`） |
| `COMFYUI_URL` | `http://127.0.0.1:8188` | ComfyUI 本地地址 |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama/llama.cpp 兼容后端地址 |
| `COMFYUI_AUTO_START` | `true` | 任务需要时自动拉起 `comfyui.service` |
| `COMFYUI_STOP_AFTER_JOB` | `true` | ComfyUI 任务结束后停止服务释放显存 |
| `OLLAMA_AUTO_START` | `true` | 请求时按需自动拉起 `OLLAMA_SERVICE_NAME`（含推理与只读接口） |
| `OLLAMA_SERVICE_NAME` | `ollama.service` | 自动拉起与探测的后端 systemd 服务名；如改为自定义名称，需同步在 `deploy/sudoers.gpugw` 中授权对应服务名 |
| `OLLAMA_UNLOAD_AFTER_REQUEST` | `true` | 推理结束后发送 `keep_alive: 0` 卸载模型 |
| `OLLAMA_EXTRA_READONLY_PATHS` | 空 | 额外只读 GET 白名单路径（逗号分隔，如 `/props,/health`） |
| `OLLAMA_PARAM_INJECTION_ENABLED` | `true` | 是否接受 `inference_params` 对象或 `X-Inference-Params` 请求头注入/覆盖推理参数 |
| `OLLAMA_MAX_INFERENCE_PARAMS` | `64` | 单次注入推理参数最大键数（1..256） |
| `OLLAMA_DEFAULT_OPTIONS` | 空 | 网关级默认推理参数 JSON 对象（请求参数优先于默认值） |
| `LLAMA_ASSOC_ENABLED` | `false` | 是否启用 `/v1/llama-assoc/*`；关闭时返回 `503 llama_assoc_disabled` |
| `LLAMA_ASSOC_BINARY` | `/usr/local/bin/llama-assoc` | 修改版 `llama-assoc` 可执行文件绝对路径（启用时必填） |
| `LLAMA_ASSOC_BACKBONE` / `LLAMA_ASSOC_SIDECAR` | 空 / `-` | 旧版单模型 `/v1/llama-assoc/infer` 使用的 backbone 与 sidecar（`-` 表示无关联参数） |
| `LLAMA_ASSOC_TOKENIZER` | 空 | `/v1/llama-assoc/chat` 使用的 `tokenizer.json` 绝对路径（需安装 `tokenizers`） |
| `LLAMA_ASSOC_MODELS` | 空 | 多模型注册表 JSON：`{ "<id>": { "backbone": "<abs>", "sidecar": "<abs 或 ->", "title": "...", "subtitle": "..." } }` |
| `LLAMA_ASSOC_THREADS` | `0` | 子进程 `--threads`；`0` 表示交给 llama.cpp 默认 |
| `LLAMA_ASSOC_MAX_RESIDENT_MODELS` | `2` | LRU 常驻 `llama-assoc --server` 进程数上限（1..16）；单模型约 4 GiB（1.7B） |
| `LLAMA_ASSOC_MAX_PROMPT_TOKENS` | `8192` | 单次 prompt token 上限 |
| `LLAMA_ASSOC_MAX_GENERATE_TOKENS` | `4096` | 单次生成 token 上限（1..4096） |
| `LLAMA_ASSOC_MAX_TOTAL_TOKENS` | `40960` | prompt 与生成 token 总上限 |
| `LLAMA_ASSOC_MAX_BODY_BYTES` / `LLAMA_ASSOC_MAX_RESPONSE_BYTES` | `1048576` / `4194304` | 请求体与子进程响应字节上限 |
| `BLENDER_CONTAINER_IMAGE` | `ghcr.io/linuxserver/blender:latest` | Blender 容器镜像 |
| `BLENDER_CONTAINER_USER` | 空 | 容器运行用户 `uid:gid`；留空则使用网关进程当前 `uid:gid` |
| `BLENDER_RENDER_SETUP` | `scripts/render_setup.py` | 注入到容器的渲染配置脚本路径 |
| `JOB_RETENTION_DAYS` | `7` | 已结束任务的目录与数据库记录保留天数 |
| `ARTIFACT_RETENTION_HOURS` | `24` | 渲染/工作流产物本地保留小时数（`<=0` 关闭产物自动清理）；到期删除 `work/output` 并清空任务的 `artifacts`，写入 `artifacts_cleaned_at` |
| `ARTIFACT_CLEANUP_INTERVAL_SECONDS` | `300` | 后台检查并清理过期产物的周期（秒，最小 30） |
| `DEFAULT_MAX_UPLOAD_BYTES` | `536870912` | 新建 Key 的默认单次上传上限（512 MiB） |
| `MAX_OUTPUT_BYTES` | `17179869184` | 单个 Blender/ComfyUI 任务输出产物总大小上限（16 GiB），超限任务标记为 `output_too_large` |
| `DEFAULT_MAX_QUEUE_WAIT_SECONDS` | `300` | 新建 Key 的默认排队等待上限 |
| `DEFAULT_MAX_CALL_SECONDS` | `1800` | 新建 Key 的默认单次执行上限 |
| `SERVICE_START_TIMEOUT_SECONDS` | `120` | 等待 ComfyUI / Ollama 拉起就绪的超时秒数 |
| `OLLAMA_MAX_BODY_BYTES` | `10485760` | Ollama 请求 JSON 体上限（10 MiB） |
| `USE_SUDO_SYSTEMCTL` | `true` | 是否通过 `sudo -n /usr/bin/systemctl` 启停服务 |
| `QUOTA_RESET_INTERVAL_DAYS` | `7` | 每隔 N 天自动清零所有 Key 的 `gpu_seconds_used`（`<=0` 表示禁用） |
| `QUOTA_RESET_CHECK_INTERVAL_SECONDS` | `60` | 后台检查配额重置到期的周期（秒，必须 `>0`，非法值回退 60） |
| `SSO_ENABLED` | `true` | 是否启用 `/v1/sso/*` 接口；设为 `false` 时统一返回 `403`（`sso_disabled`） |
| `SSO_PROXY_SECRET` | 空 | 反代注入的共享密钥；非空时使用 `hmac.compare_digest` 校验，不匹配或缺失返回 `403`（`sso_secret_invalid`）；留空且未显式开启 `SSO_ALLOW_UNVERIFIED_HEADERS` 时 `/v1/sso/*` 返回 `503`（`sso_misconfigured`） |
| `SSO_PROXY_SECRET_HEADER` | `X-Gateway-SSO-Secret` | 承载 `SSO_PROXY_SECRET` 的请求头名称（大小写不敏感） |
| `SSO_ALLOW_UNVERIFIED_HEADERS` | `false` | 仅本地测试用开关；设为 `true` 且 `SSO_PROXY_SECRET` 为空时才信任 `X-Authentik-*` 身份头，生产环境禁止开启 |
| `SSO_ADMIN_GROUPS` | `admins` | 逗号分隔的管理员组名列表，与用户所属组存在交集即判定为管理员 |
| `SSO_SELF_SERVICE_DEFAULT_GPU_SECONDS` | `3600` | 普通用户自建 Key 的默认周期 GPU 配额（秒） |
| `SSO_SELF_SERVICE_DEFAULT_MAX_CALL_SECONDS` | `1800` | 普通用户自建 Key 的默认单次调用超时上限（秒） |
| `CONTAINER_ENABLED` | `false` | 是否启用容器托管（`false` 时 `/v1/containers*`、`/v1/admin/containers*`、`/v1/admin/audit` 返回 `503` `containers_disabled`） |
| `CONTAINER_IMAGE_ALLOWLIST` | 空 | 允许使用的容器镜像白名单（逗号分隔，支持精确和末尾 `*` 前缀；留空拒绝全部镜像） |
| `CONTAINER_PULL_POLICY` | `never` | 镜像拉取策略：`never` / `if-not-present` / `always` |
| `CONTAINER_NETWORK_MODE` | `none` | 容器网络模式：`none` / `bridge` |
| `CONTAINER_MAX_RUNNING_PER_KEY` | `5` | 单个 Key 同时运行/占用资源的容器上限 |
| `CONTAINER_DEFAULT_MAX_TOTAL_PER_KEY` | `20` | 单 Key 未单独配置时允许的非销毁容器总数上限 |
| `CONTAINER_DEFAULT_CPU_CORES_PER_KEY` | `8.0` | 单 Key 未单独配置时运行中容器 CPU 核数总配额 |
| `CONTAINER_DEFAULT_MEMORY_MIB_PER_KEY` | `8192` | 单 Key 未单独配置时运行中容器内存总配额（MiB） |
| `CONTAINER_TEST_IDLE_SLEEP_SECONDS` | `600` | `profile=test` 默认空闲休眠秒数（0 禁用） |
| `CONTAINER_TEST_DESTROY_AFTER_SECONDS` | `3600` | `profile=test` 停止后自动销毁秒数（0 禁用） |
| `CONTAINER_PRODUCTION_IDLE_SLEEP_SECONDS` | `0` | `profile=production` 默认空闲休眠秒数（0 禁用） |
| `CONTAINER_PRODUCTION_DESTROY_AFTER_SECONDS` | `0` | `profile=production` 默认停止后自动销毁秒数（0 禁用） |
| `CONTAINER_HOST_CPU_RESERVE_CORES` | `2.0` | 宿主机保留 CPU 核数 |
| `CONTAINER_HOST_MEMORY_RESERVE_MIB` | `4096` | 宿主机保留内存（MiB） |
| `CONTAINER_DEFAULT_MAX_RUNTIME_SECONDS` | `3600` | 容器默认最大运行秒数 |
| `CONTAINER_MAX_RUNTIME_SECONDS` | `86400` | 容器允许申请的最大运行秒数上限 |
| `CONTAINER_RECONCILE_INTERVAL_SECONDS` | `15.0` | 容器对账与超时检查间隔（秒） |
| `CONTAINER_RUN_USER` | 空 | 非空时传入 `docker run --user`（`uid:gid` 或用户名） |
| `CONTAINER_DOCKER_BIN` | `docker` | Docker CLI 二进制路径 |
| `CONTAINER_IDEMPOTENCY_TTL_SECONDS` | `86400` | `Idempotency-Key` 幂等记录 TTL（秒，`<=0` 禁用清理但保留幂等校验） |
| `CONTAINER_VOLUME_QUOTA_MIB` | `10240` | 单容器受管卷容量上限（MiB，`<=0` 不限） |
| `CONTAINER_VOLUME_RETENTION_DAYS` | `7` | 已销毁容器保留卷自动清理天数（`<=0` 不清理） |
| `TRANSFER_ARCHIVE_ENABLED` | `true` | 是否启用上传自动解包与产物打包下载；设为 `false` 时恢复原始单文件传输行为 |
| `TRANSFER_COMPRESS_LEVEL` | `1` | 产物 zip 打包的 deflate 压缩等级（`1..9`，1 最省 CPU；已压缩格式直接存储） |
| `TRANSFER_COMPRESS_MAX_CONCURRENCY` | `1` | 同时进行的解包/打包任务上限（`1..8`），用于限制少量 CPU 占用 |
| `TRANSFER_ARCHIVE_MAX_FILES` | `1000` | 单个上传归档允许包含的最大文件数 |
| `TRAINING_ENABLED` | `false` | 是否启用训练任务 API（`false` 时返回 `503 training_disabled`） |
| `TRAINING_RUNTIME_PROFILE` | `cuda-assoc-v1` | 训练 runtime profile 标识，恢复 checkpoint 时要求一致 |
| `TRAINING_DEVICE` | `cuda` | 训练脚本 device（`cuda` / `cpu`） |
| `TRAINING_IMAGE` | 空 | 预装 CUDA PyTorch 与训练依赖的白名单训练镜像 |
| `TRAINING_DOCKER_BIN` | `docker` | Docker CLI 路径 |
| `TRAINING_GPUS` | `all` | 传给 `docker run --gpus` 的值 |
| `TRAINING_DIR` | `<data_dir>/training` | 训练数据根目录 |
| `TRAINING_PROJECT_DIR` | `<TRAINING_DIR>/project` | 只读挂载的训练项目目录（含 `scripts/`、`src/`） |
| `TRAINING_MODELS_DIR` | `<TRAINING_DIR>/models` | 基模目录（每个子目录一个模型名） |
| `TRAINING_DATASETS_DIR` | `<TRAINING_DIR>/datasets` | 数据集目录（每个子目录含 manifest 与 jsonl） |
| `TRAINING_RUN_USER` | 空 | 训练容器 `--user`（留空使用当前网关进程 uid:gid） |
| `TRAINING_CPU_CORES` | `8.0` | 训练容器 CPU 限额 |
| `TRAINING_MEMORY_MIB` | `32768` | 训练容器内存限额（MiB） |
| `TRAINING_PIDS_LIMIT` | `256` | 训练容器进程数限额 |
| `TRAINING_SHM_SIZE_MIB` | `8192` | 训练容器 `/dev/shm` 大小（MiB） |
| `TRAINING_MAX_RUNTIME_SECONDS` | `3600` | 单训练作业最大运行秒数上限 |
| `TRAINING_MAX_CHECKPOINT_BYTES` | `4294967296` | 可登记 checkpoint 单文件大小上限 |
| `TRAINING_MAX_OUTPUT_BYTES` | `17179869184` | 训练输出目录大小上限，超限终止 |

</details>

## 服务器部署步骤

以下操作假设代码已同步到目标服务器的 `/opt/gpu-gateway` 目录。

1. 创建运行用户并配置权限：

```bash
sudo useradd --system --home-dir /opt/gpu-gateway --shell /usr/sbin/nologin gpugw
sudo usermod -aG docker gpugw
sudo chown -R gpugw:gpugw /opt/gpu-gateway
```

2. 创建虚拟环境并安装依赖：

```bash
sudo -u gpugw python3 -m venv /opt/gpu-gateway/.venv
sudo -u gpugw /opt/gpu-gateway/.venv/bin/pip install -r /opt/gpu-gateway/requirements.txt
```

3. 准备配置文件与数据目录：

```bash
sudo -u gpugw cp /opt/gpu-gateway/.env.example /opt/gpu-gateway/.env
sudo -u gpugw mkdir -p /opt/gpu-gateway/data/jobs
sudo -u gpugw /opt/gpu-gateway/.venv/bin/python -m app.cli init-db
```

4. 生成管理员 Key 与业务 Key（使用 `--output-file` 时明文直接以 `0600` 权限落盘，不在终端输出）：

```bash
sudo -u gpugw /opt/gpu-gateway/.venv/bin/python -m app.cli create-key \
  --name bootstrap-admin \
  --admin \
  --output-file /opt/gpu-gateway/data/admin.key

sudo -u gpugw /opt/gpu-gateway/.venv/bin/python -m app.cli create-key \
  --name client-demo \
  --scopes blender,comfyui,ollama \
  --gpu-seconds-limit 3600 \
  --max-call-seconds 600
```

5. 安装 sudoers 规则并校验语法：

```bash
sudo cp /opt/gpu-gateway/deploy/sudoers.gpugw /etc/sudoers.d/gpugw
sudo chmod 0440 /etc/sudoers.d/gpugw
sudo visudo -cf /etc/sudoers.d/gpugw
```

6. 安装并启动 systemd 服务：

```bash
sudo cp /opt/gpu-gateway/deploy/gpu-gateway.service /etc/systemd/system/gpu-gateway.service
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-gateway.service
curl -fsS http://127.0.0.1:8787/healthz
```

7. 反向代理与隧道注意事项：
   - 网关只绑定 `127.0.0.1:8787`，HTTPS 证书与公网终止由上层反代处理。
   - 若通过反代或隧道上传大型 `.blend` 文件，需调大反代的请求体大小上限（如 Caddy `request_body` 或 Nginx `client_max_body_size`）及长连接读取超时，避免渲染或流式推理被中间层提前断开。

## 管理面板与安全防护

- 浏览器访问 `/`（请求头 `Accept` 包含 `text/html`）或 `/admin` 打开原生自包含 SPA（`app/static/index.html`、`app.css`、`app.js`）；直接请求 `/`（如 `curl` / `Accept: application/json`）仍返回服务发现 JSON。
- 界面无外部 CDN 依赖、不保存 Key 明文到 `localStorage` 或 `sessionStorage`，新生成的 API Key 仅在创建响应中展示一次。
- 服务端默认附加 `X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer` 与 `Content-Security-Policy`（对外地址为 HTTPS 时附加 HSTS）；JSON 请求体默认限制 4 MiB、`/proxy/` 限制 64 MiB，上传与 Ollama 由各自处理器限额。
- API Key 在数据库内只保存前缀与 SHA-256 摘要，校验采用 `hmac.compare_digest`；网关日志与任务摘要不输出明文 Key、`Authorization` 头及服务器本地路径。
- 上传文件采用分块流式落盘并在超限时立即删除；产物下载（含 `/v1/jobs/*` 与 `/v1/sso/jobs/*`）严格校验路径仍在任务 `output` 目录内并拒绝任何符号链接；过期清理同样不跟随符号链接。
- 产物保留策略：已结束任务的渲染/工作流产物默认在本地保留 `ARTIFACT_RETENTION_HOURS=24` 小时。后台每 `ARTIFACT_CLEANUP_INTERVAL_SECONDS=300` 秒（以及启动时）检查一次，到期安全删除该任务的 `work/output` 目录，清空数据库中的 `artifacts` 列表并记录 `artifacts_cleaned_at`；任务元数据、用量与错误信息继续保留至 `JOB_RETENTION_DAYS`（默认 7 天）。清理后任务详情显示产物已清理，原下载链接返回 `404`；`queued` / `running` 任务不会被清理。设置 `ARTIFACT_RETENTION_HOURS<=0` 可关闭产物自动清理。

## SSO 接入、Key 绑定制度与迁移说明

### Authentik `forward_auth` 与 Caddy 反代要求

网关通过上层反代（Caddy + Authentik outpost `forward_auth`）传递的身份请求头识别 SSO 用户：

- 身份头：`X-Authentik-Uid`（必填，缺失或为空返回 `401` `unauthorized`）、`X-Authentik-Username`、`X-Authentik-Email`、`X-Authentik-Name`、`X-Authentik-Groups`（多个组名使用 `|` 或 `,` 分隔）。
- 反代覆盖范围：Caddy 必须对 `/`、`/admin`、`/static/*`、`/v1/sso*` 启用 `forward_auth`，将 Authentik 返回的 `X-Authentik-*` 头转发到后端，并注入 `X-Gateway-SSO-Secret`（值为 `SSO_PROXY_SECRET`）。
- 防伪造要求：上游 Caddy **必须先清除或覆盖客户端原始传入的 `X-Authentik-*` 与 `X-Gateway-SSO-Secret` 头**，绝不能直接透传不可信客户端头；Bearer API 路由（`/v1/me`、`/v1/capabilities`、`/v1/blender/*`、`/v1/comfyui/*`、`/v1/ollama/*`、`/v1/llama-assoc/*`、`/v1/jobs/*`、`/v1/containers`、`/v1/containers/*`、`/v1/training/*`、`/v1/admin/*`）继续走 `Authorization: Bearer gpuk_...` 鉴权，不应强制登录跳转（注意在 Caddy Bearer 直通白名单中需加入 `/v1/containers`、`/v1/containers/*` 与 `/v1/llama-assoc/*`）。
- `SSO_ENABLED=false` 时，所有 `/v1/sso/*` 接口返回 `403`（`error.code: sso_disabled`）。
- 需要跨机接入时，按需将 `/v1/agy/*`、`/v1/memory/*` 纳入 Bearer 鉴权路由，不对 MCP 请求返回 SSO 登录页。`agy`、`memory` 和 `memory_relay` 由管理员分别签发，普通用户不能自助申请。

### SSO 页面与 API 路由清单

<details>
<summary><b>展开路由清单</b></summary>

- 页面与静态资源：
  - `GET /`：`Accept` 含 `text/html` 返回控制台 SPA，否则返回服务信息 JSON
  - `GET /admin`：返回控制台 SPA
  - `GET /static/*`：静态资源（`app.css`、`app.js`）
- 普通用户与通用接口（`/v1/sso/*`）：
  - `GET /v1/sso/me`（**不受绑定门禁**）：当前 SSO 用户信息、`binding_required`、`bound_key_count`、自建默认限额、名下配额汇总与周期重置状态
  - `POST /v1/sso/keys/bind`（**不受绑定门禁**）：提交 `{"api_key": "gpuk_..."}` 绑定已有 API Key 到当前 SSO 账号（普通用户用于解锁门禁，管理员可作可选绑定）
  - `GET /v1/sso/overview`（**仅非管理员受绑定门禁**）：GPU 仲裁/队列状态、显卡信息、后端健康状态与 `host` 主机指标（非管理员会隐藏他人租约敏感 ID）
  - `GET /v1/sso/keys`（**不受绑定门禁**）：Key 列表（非管理员仅见自己名下；未绑定时返回 `[]`；管理员可见全部，支持 `?mine=true` 与 `?owner_id=`）
  - `POST /v1/sso/keys`（**仅非管理员受绑定门禁**）：创建 Key（非管理员自动绑定本人，仅限 `blender`/`comfyui`/`ollama`；管理员不受门禁限制）
  - `GET /v1/sso/keys/{key_id}` / `PATCH /v1/sso/keys/{key_id}` / `POST /v1/sso/keys/{key_id}/revoke`（**不受绑定门禁**）：查看、修改、吊销 Key（越权或不存在均返回 `404`）
  - `GET /v1/sso/jobs` / `GET /v1/sso/jobs/{job_id}` / `GET /v1/sso/jobs/{job_id}/artifacts` / `GET /v1/sso/jobs/{job_id}/artifacts/{name}` / `POST /v1/sso/jobs/{job_id}/cancel`（**仅非管理员受绑定门禁**）：查看/取消名下任务与下载产物
  - `GET /v1/sso/containers` / `POST /v1/sso/containers` / `POST /v1/sso/containers/batch` / `GET/PATCH /v1/sso/containers/{id}` / `POST /v1/sso/containers/{id}/start|stop|destroy` / `GET /v1/sso/containers/{id}/logs` / `/v1/sso/containers/{id}/proxy/{port}[/{path}]`（**仅非管理员受绑定门禁**）：管理与代理名下 Key 关联容器
- 管理员专属接口（需组名命中 `SSO_ADMIN_GROUPS`，否则 `403`；**全部豁免绑定门禁**）：
  - `GET /v1/sso/admin/users`：查看所有登录过的 SSO 用户与名下 Key 数量
  - `GET /v1/sso/admin/status`：完整系统状态、用量统计与 `host` 主机指标
  - `GET /v1/sso/admin/keys` / `POST /v1/sso/admin/keys` / `PATCH /v1/sso/admin/keys/{key_id}` / `POST /v1/sso/admin/keys/{key_id}/revoke` / `POST /v1/sso/admin/keys/{key_id}/reset-usage` / `POST /v1/sso/admin/keys/{key_id}/owner`：管理全部 Key（含未绑定旧 Key）、代建 Key、清零用量、绑定/解绑已登录 SSO 用户
  - `POST /v1/sso/keys/{key_id}/reset-usage` / `POST /v1/sso/keys/{key_id}/owner`：管理员重置用量与绑定/解绑快捷端点（保留 admin 校验，不做绑定门禁）
  - `GET /v1/sso/admin/jobs` / `POST /v1/sso/admin/jobs/{job_id}/cancel`：查看与取消全部任务
  - `GET /v1/sso/admin/containers` / `GET /v1/sso/admin/audit` / `GET /v1/sso/admin/containers/images` / `POST /v1/sso/admin/containers/images/pull`：全局容器查询、审计日志、镜像列表与受控拉取

</details>

### 强制绑定 API Key 门禁与绑定接口

- **适用范围与鉴权边界**：
  - SSO 仅面向人类浏览器控制台；APP 与脚本继续使用 `Authorization: Bearer gpuk_...` 调用 `/v1/me`、`/v1/capabilities`、`/v1/blender/*`、`/v1/comfyui/*`、`/v1/ollama/*`、`/v1/jobs/*`、`/v1/containers`、`/v1/containers/*` 与 `/v1/admin/*`，所有 Bearer API 完全不变，不要求 SSO 登录或 Key 绑定。
- **口径说明**：
  - `bound_key_count`：当前 SSO 用户名下**已绑定且未吊销**（`revoked_at IS NULL`，包含 `enabled=false` 的已禁用 Key）的 API Key 数量。
  - `binding_required`：当 `bound_key_count == 0`（无任何已绑定的未吊销 Key，或名下 Key 已全部吊销）时为 `true`，否则为 `false`。
- **门禁行为（仅约束普通 SSO 用户，管理员豁免）**：
  - **普通 SSO 用户**（未命中 `SSO_ADMIN_GROUPS`）在 `binding_required == true` 时，访问 `GET /v1/sso/overview`、`POST /v1/sso/keys`、`/v1/sso/jobs*` 以及所有 `/v1/sso/containers*` 接口均返回 `403`（`error.code: key_binding_required`）；前端 SPA 隐藏控制台各标签页，仅展示绑定引导页（顶部保留用户信息与退出链接）。绑定成功后 `binding_required` 变为 `false`，全部功能解锁。
  - **SSO 管理员**（命中 `SSO_ADMIN_GROUPS`）**不受绑定门禁限制**：即使名下尚未绑定个人 Key（`/v1/sso/me` 仍会返回 `binding_required=true`、`bound_key_count=0` 作为可选绑定提示），仍可正常访问 `GET /v1/sso/overview`（含 `host`/`gpus`）、`POST /v1/sso/keys`、`/v1/sso/jobs*` 以及全部 `/v1/sso/admin/*` 接口，前端直接进入完整控制台并显示管理后台；管理员也可随时通过 `POST /v1/sso/keys/bind` 或前端「我的 API Key」页可选绑定自己的 Key。
- **绑定接口 `POST /v1/sso/keys/bind`**：
  - 请求体：`{"api_key": "gpuk_..."}`，内部调用 `parse_api_key_token` 与 `verify_api_key_hash` 校验。
  - 格式非法或前缀/哈希不匹配统一返回 `401`（`unauthorized`），不泄露 Key 是否存在。
  - 已绑定其他 SSO 账号返回 `409`（`key_already_bound`），禁止抢绑。
  - 已吊销 Key 返回 `409`（`key_revoked`），已禁用 Key（`enabled=false`）返回 `403`（`key_disabled`），均不可用于绑定解锁。
  - 已绑定当前用户则幂等返回 `200` 及 `KeyOut`；未绑定且有效则写入 `owner_id` 并返回 `200` 及 `KeyOut`（不含明文 secret），之后 `/v1/sso/keys` 与 `/v1/me.owner` 立即可见。

### 主机 CPU / RAM 指标（`host` 字段）

`GET /v1/sso/overview` 与 `GET /v1/sso/admin/status` 均包含只读顶层 `host` 字段（基于 `/proc/stat`、`/proc/meminfo`、`/proc/loadavg`、`/proc/uptime` 与 `os.cpu_count()`，无第三方依赖，异常时 best-effort 返回 `null`）：

```json
{
  "cpu": { "usage_percent": 12.5, "cores": 16 },
  "memory": { "total_mib": 65536, "available_mib": 48120, "used_mib": 17416, "used_percent": 26.6 },
  "load": { "load_1": 0.85, "load_5": 0.92, "load_15": 0.78 },
  "uptime_seconds": 123456.7
}
```

- `cpu.usage_percent` 采用进程内带锁的 `/proc/stat` 两次采样差分计算；进程启动后首次采样无前序样本时返回 `null`（前端显示「首次采样中」），后续调用返回 `0.0`–`100.0` 的百分比。

### 训练任务 API（daydreamer-ai / assoc-skip-routing）

- 详细说明与请求示例见 [docs/TRAINING_API.md](docs/TRAINING_API.md)。
- Bearer 路由（需 `training` scope，`admin` 自动具备）：`POST /v1/training/jobs`、`GET /v1/training/capabilities`、`GET /v1/training/jobs`、`GET /v1/training/jobs/{id}`、`GET /v1/training/jobs/{id}/metrics|logs|checkpoints|artifacts|artifacts.zip|artifacts/{name}`、`POST /v1/training/jobs/{id}/cancel`；管理员路由：`POST/GET /v1/admin/training/assets`、`GET /v1/admin/training/jobs`。Bearer 直通白名单请加入 `/v1/training/*` 与 `/v1/admin/training/*`。
- 作业类型：`assoc_train`（`scripts/train.py`）、`assoc_retriever`（`scripts/train_retriever.py`）、`assoc_probe`（`scripts/probe.py`）以及自定义 `custom`（上传脚本后通过 `script_id` 提交，见 `docs/TRAINING_API.md`）。自定义脚本通过 `POST /v1/training/scripts` 上传 `.py` 或归档，支持 `GET/DELETE /v1/training/scripts*` 管理；提交只接收 recipe/脚本参数与已登记模型/数据集/探针作业 ID，不接收本地路径或 CLI 参数；服务端校验脚本/资产哈希，复用现有单 GPU FIFO 租约、超时/取消与 GPU 秒计费，并在固定镜像内以 `--network none`、非 root、只读输入挂载和输出大小上限隔离运行。
- 恢复训练：`assoc_train`/`assoc_retriever` 支持 `resume_checkpoint_id`，服务端校验 checkpoint 来源/哈希/任务类型、settings（含 runtime profile、模型/数据/探针哈希与超参）完全一致且目标 `steps`/`epochs` 严格大于 checkpoint 记录，新作业使用新空输出目录并记录 lineage；不提供任意 `.pt` 上传、不覆盖旧 checkpoint。`GET /v1/training/jobs/{job_id}/result` 聚合返回 `exit_code`、`summary.json`、metrics、artifacts 与日志尾部。
- 训练产物（manifest、metrics.jsonl、summary.json、checkpoint-*.pt）通过作业 artifacts 下载并受现有 https 鉴权约束；训练作业不参与 7 天任务清理与 24 小时渲染产物清理。训练产出是项目内部 PyTorch checkpoint，不是可直接部署的 GGUF/HF 权重；Qwen3 主干续训仍不在当前脚本能力内。

### 容器托管 Host API 与规划文档

- 已落地的容器注册、资源/GPU 配额（含 `shared` 共享 GPU）与分段计费、写接口 `Idempotency-Key` 幂等、受管卷容量上限与过期清理、`127.0.0.1` 端口发布与受鉴权 HTTP 代理、日志查询、镜像列表/拉取、SSO/Bearer 容器控制与审计日志规范见 [docs/CONTAINER_HOST_API.md](docs/CONTAINER_HOST_API.md)。
- Bearer 路由：`/v1/containers`（`POST`/`GET`）、`/v1/containers/quota`（`GET`）、`/v1/containers/batch`（`POST`）、`/v1/containers/{id}`（`GET`/`PATCH`）、`/v1/containers/{id}/start|stop|destroy|heartbeat`（`POST`）、`/v1/containers/{id}/logs`（`GET`）、`/v1/containers/{id}/proxy/{port}[/{path}]`（HTTP 代理）；管理员路由：`GET /v1/admin/containers`、`GET /v1/admin/audit`、`GET /v1/admin/containers/images`、`POST /v1/admin/containers/images/pull`。
- 容器配额：每个 Key 支持容器总数、运行中容器数、运行中 CPU 核数与内存总量四类配额（`container_max_running`、`container_max_total`、`container_max_cpu_cores`、`container_max_memory_mib`，未设置时取全局默认；admin 可在创建/`PATCH /v1/admin/keys/{id}` 时设置或 `clear_container_quota=true` 清除）。`GET /v1/containers/quota` 返回当前 Key 的生效限额与用量。超限返回 `409 container_quota_exceeded`（运行数量上限仍为 `container_limit_exceeded`）。
- 生命周期策略：容器支持 `profile`（`test` 默认 / `production`）、`persistent`（默认 `test=false`、`production=true`）、`auto_sleep_seconds` 与 `destroy_after_seconds`（均可建容器时指定、`PATCH` 修改或 clear 恢复默认；`persistent=true` 强制禁止自动销毁）。`test` 默认空闲 600 秒自动休眠（停止但保留配置与卷）、停止 3600 秒后自动销毁并删除受管卷；`production` 默认无自动休眠/销毁。代理访问与 `POST /v1/containers/{id}/heartbeat` 会刷新 `last_active_at`；`last_stop_reason` 记录最近停止原因（如 `idle_sleep`、`auto_destroy`、`max_runtime_exceeded`）。
- 运行前置：`CONTAINER_ENABLED=true` 且 `gpugw` 用户已加入 `docker` 组具备执行 `docker` CLI 的权限；`CONTAINER_IMAGE_ALLOWLIST` 必须显式配置允许镜像；开启端口发布（`CONTAINER_PORTS_ENABLED=true`）时 Docker 需支持 `--opt com.docker.network.bridge.enable_icc=false`。
- 后续演进计划见 [docs/CONTAINER_HOST_ROADMAP.md](docs/CONTAINER_HOST_ROADMAP.md)。

### Key 绑定制度、自建默认值与数据迁移

- **自建限制**：普通用户通过 `POST /v1/sso/keys` 创建的 Key 自动设 `owner_id = 当前用户 ID`，scopes 仅允许 `blender`、`comfyui`、`ollama` 的非空子集（含 `admin` 会被拒绝 `403`）；默认配额 `SSO_SELF_SERVICE_DEFAULT_GPU_SECONDS`（3600 秒）、默认单次上限 `SSO_SELF_SERVICE_DEFAULT_MAX_CALL_SECONDS`（1800 秒）、默认排队上限 `DEFAULT_MAX_QUEUE_WAIT_SECONDS`（300 秒）、默认上传上限 `DEFAULT_MAX_UPLOAD_BYTES`（512 MiB）；普通用户传入自定义限额、配额、备注或 `owner_id` 会被拒绝 `403`。
- **操作权限边界**：普通用户对自有 Key 仅允许重命名（`name`）、启用/禁用（`enabled`）和吊销（`revoke`），传入其他修改字段返回 `403`；访问他人 Key、任务或产物返回 `404`（不泄露存在性）。管理员可管理全部 Key 与任务，且可将 Key 绑定到已登录过的 SSO 用户或解绑为未绑定状态。
- **兼容性与幂等迁移**：`Database.init_schema()` 会幂等创建 `sso_users` 表，并通过 `PRAGMA table_info(api_keys)` 检查后为旧库追加 `owner_id` 列与 `idx_api_keys_owner` 索引；可重复执行、不丢数据、无需停机。历史未绑定 Key 保持 `owner_id = NULL` 且照常可用，`/v1/me` 与 `/v1/admin/keys` 返回只读字段 `owner_id` 与 `owner`（未绑定时均为 `null`），原有 Bearer `/v1/admin/*` 与每周配额重置机制保持完全兼容。

## 目录结构

<details>
<summary><b>展开项目目录树</b></summary>

```text
k11s/
├── app/
│   ├── main.py              # FastAPI 入口、lifespan、安全响应头
│   ├── config.py            # 环境变量与 .env 读取
│   ├── db.py                # SQLite WAL 存储层
│   ├── security.py          # Key 哈希校验、路径防穿越与防 symlink 清理
│   ├── auth.py              # Bearer 鉴权与 scope 依赖注入
│   ├── sso.py               # Authentik forward_auth 身份解析、代理密钥校验与用户 upsert
│   ├── host.py              # 宿主机 CPU、内存、负载与运行时长指标采集（/proc）
│   ├── gpu.py               # 全局 GPU FIFO 租约仲裁、配额与有效超时计算
│   ├── jobs.py              # 任务队列、状态流转、过期清理
│   ├── memory_relay.py      # 单项目记忆队列与结果筛选
│   ├── containers.py        # 容器运行时抽象、安全封装、容量账本与周期对账
│   ├── training.py          # 训练资产登记、recipe/resume 校验与产物检查
│   ├── transfer.py          # 上传解包、产物打包与临时文件清理
│   ├── models.py            # 请求与响应 Schema、参数白名单校验
│   ├── errors.py            # 统一 JSON 错误体与异常映射
│   ├── cli.py               # 密钥与数据库初始化 CLI
│   ├── backends/
│   │   ├── systemd.py       # systemctl 启停封装、nvidia-smi 只读探测
│   │   ├── blender.py       # Docker 渲染与 ffmpeg NVENC 编码
│   │   ├── video.py         # 宿主机 ffmpeg NVENC 视频处理（transcode/cut/concat/overlay）
│   │   ├── comfyui.py       # ComfyUI 上传、提交、轮询、中断与产物回收
│   │   ├── ollama.py        # Ollama 白名单代理、流式透传与模型卸载
│   │   ├── llama_assoc.py   # llama-assoc 子进程、多模型切换、采样与 tokenize/decode
│   │   ├── training.py      # 训练容器隔离执行与 checkpoint 登记
│   │   └── artifacts.py     # 产物目录扫描
│   ├── routers/
│   │   ├── public.py        # /, /healthz, /admin, /v1/me, /v1/capabilities
│   │   ├── sso.py           # /v1/sso/* 用户自助与 SSO 管理员接口
│   │   ├── admin.py         # /v1/admin/* 管理接口
│   │   ├── agy_workspaces.py # 工作区、基线与分块传输
│   │   ├── external_mcp.py  # AGY 代理、记忆代理与长轮询接口
│   │   ├── jobs.py          # /v1/jobs/* 统一任务查询与产物下载
│   │   ├── containers.py    # /v1/containers* 容器托管 Bearer 接口
│   │   ├── training.py      # /v1/training/* 与 /v1/admin/training/* 训练接口
│   │   ├── blender.py       # POST /v1/blender/jobs
│   │   ├── video.py         # POST /v1/video/jobs, GET /v1/video/capabilities
│   │   ├── comfyui.py       # POST /v1/comfyui/jobs
│   │   ├── llama_assoc.py   # /v1/llama-assoc/* 推理与模型列表
│   │   └── ollama.py        # /v1/ollama/* 白名单代理
│   └── static/
│       ├── index.html       # 自包含 SSO 管理与自助 SPA（无外部 CDN）
│       ├── app.css          # 运维控制台主题与响应式样式
│       └── app.js           # 前端交互逻辑
├── cli/
│   ├── k11s.py              # k11s 命令行 TUI（本地 llama.cpp / 远端 k11s 网关）
│   └── samples.json         # TUI 内置公开样例
├── scripts/
│   ├── memory_relay.py      # 本机主动回源
│   └── render_setup.py      # Blender 无头渲染参数注入脚本
├── mcp/
│   └── k11s-mcp/
│       ├── README.md        # 接入说明与工具清单
│       ├── PROMPTS.md       # 分角色提示词
│       ├── agy_capture.py   # 本机任务终态摘要与去重账本
│       ├── mcp_transport.py # MCP HTTP 与 SSE
│       ├── remote_tools.py  # AGY 与记忆工具
│       ├── workspaces.py    # 工作区快照与取回
│       └── server.py        # stdio 入口、网关任务、容器与 acemusic
├── deploy/
│   ├── agy-mcp-remote.service.d/ # AGY 资源限制模板
│   ├── gpu-gateway.service.d/    # 工作区与暂停开关模板
│   ├── k11s-memory-relay.service # 本机用户服务
│   ├── gpu-gateway.service  # systemd 服务单元模板
│   └── sudoers.gpugw        # gpugw 专用 sudoers 规则模板
├── docs/
│   ├── AGY_REMOTE.md             # 工作区与记忆回源部署
│   ├── assets/console.png         # 控制台界面预览截图
│   ├── CONTAINER_HOST_API.md      # 容器托管 Host API 设计与接口说明
│   ├── CONTAINER_HOST_ROADMAP.md  # 容器托管 API 演进规划
│   └── TRAINING_API.md            # 训练任务 API 说明
├── .github/workflows/ci.yml       # GitHub Actions 离线测试
├── tests/                   # 离线 pytest 测试集
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── .env.example
```

</details>

## 已知限制

- 必须以单 worker（`--workers 1`）运行，因为全局 GPU 租约锁与任务队列位于进程内存中，多 worker 会破坏互斥与队列状态。
- Blender 宿主机目录挂载依赖 `BLENDER_CONTAINER_USER`（默认当前进程 `uid:gid`）对 `GPU_GATEWAY_DATA_DIR` 具备读写权限，同时 `gpugw` 用户需要有执行 `docker` 命令的权限（属于 `docker` 组）。
- `ffmpeg` NVENC 转码默认匹配 `render_%04d.png` 或 `render_%04d.jpg` 文件序列，如果 `.blend` 文件本身或 `step` 参数跳帧导致序列号不连续，可能影响编码结果。
- `video` 后端直接调用宿主机 `ffmpeg`/`ffprobe`，与 acemusic 等外部 GPU 服务无仲裁机制，调用前需确认 GPU 空闲；`video` 产物总大小同样受 `MAX_OUTPUT_BYTES` 限制。

## 许可证

本项目采用 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE，仅排除 Anthropic 及其关联方，属 source-available）。
