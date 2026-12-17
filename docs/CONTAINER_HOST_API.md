# 容器托管 Host API（Container Host）设计说明

本文档描述 `gpu-gateway` 容器托管 Host API（含 M1、M2 与 M3 后端增强）的架构、配置项、权限模型、幂等机制、端口发布与代理、日志、镜像管理、资源与共享/独占 GPU 计费规则、卷配额/回收、Docker 安全边界以及对账机制。

## 1. 架构概览

- **控制面入口**：[app/routers/containers.py](../app/routers/containers.py) 提供 `/v1/containers*` Bearer 接口；[app/routers/admin.py](../app/routers/admin.py) 提供 `/v1/admin/containers*` 与 `/v1/admin/audit`；[app/routers/sso.py](../app/routers/sso.py) 提供 `/v1/sso/containers*` 与 `/v1/sso/admin/containers*`、`/v1/sso/admin/audit`。
- **生命周期管理与对账**：[app/containers.py](../app/containers.py) 中的 `ContainerManager` 负责注册、配置修改、启停/销毁/批量编排、宿主容量校验、GPU 租约协调、端口与日志/镜像交互、启动对账与周期性后台对账。内部通过 `asyncio.Lock` 串行化状态变更与资源检查。
- **运行时抽象**：`ContainerRuntime` 协议与默认 `DockerRuntime` 通过 `asyncio.create_subprocess_exec` 调用宿主机 Docker CLI，不使用 shell；测试环境可通过 `create_app(..., container_runtime=..., container_proxy_transport=..., host_capacity_provider=...)` 注入假实现。
- **持久化存储**：SQLite WAL 模式下的 `containers`、`audit_events` 与 `idempotency_keys` 表（由 `Database.init_schema()` 幂等创建）。

## 2. 配置项清单

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `CONTAINER_ENABLED` | `false` | 是否启用容器托管。`false` 时不实例化运行时、不启动对账任务，且 `/v1/containers*`、`/v1/admin/containers*`、`/v1/admin/audit` 统一返回 `503`（`containers_disabled`） |
| `CONTAINER_IMAGE_ALLOWLIST` | 空 | 允许注册/修改/启动的镜像白名单（逗号分隔）；支持精确匹配与末尾 `*` 前缀匹配；**留空时拒绝所有镜像**（`400` `image_not_allowed`） |
| `CONTAINER_PULL_POLICY` | `never` | 镜像拉取策略：`never`（`--pull=never`）、`if-not-present`（`--pull=missing`）、`always`（`--pull=always`） |
| `CONTAINER_NETWORK_MODE` | `none` | 容器网络模式：`none` 或 `bridge` |
| `CONTAINER_MAX_RUNNING_PER_KEY` | `5` | 单个 API Key 允许同时处于占用资源状态（`creating`/`starting`/`running`/`stopping`）的最大容器数 |
| `CONTAINER_HOST_CPU_RESERVE_CORES` | `2.0` | 宿主机保留给系统与网关的 CPU 核数 |
| `CONTAINER_HOST_MEMORY_RESERVE_MIB` | `4096` | 宿主机保留给系统与网关的内存（MiB） |
| `CONTAINER_DEFAULT_MAX_RUNTIME_SECONDS` | `3600` | 容器未指定 `max_runtime_seconds` 时的默认运行时长上限（秒） |
| `CONTAINER_MAX_RUNTIME_SECONDS` | `86400` | 容器允许申请的最大运行时长上限（秒） |
| `CONTAINER_RECONCILE_INTERVAL_SECONDS` | `15.0` | 后台周期对账与超时检查间隔（秒） |
| `CONTAINER_RUN_USER` | 空 | 非空时传入 `docker run --user <val>`（需符合 `uid:gid` 或合法用户名格式） |
| `CONTAINER_DOCKER_BIN` | `docker` | Docker 可执行文件名或路径 |
| `CONTAINER_IDEMPOTENCY_TTL_SECONDS` | `86400` | `Idempotency-Key` 幂等快照保留时长（秒）。`<=0` 时禁用 TTL 清理但幂等校验与重放仍生效 |
| `CONTAINER_VOLUME_QUOTA_MIB` | `10240` | 单个容器受管卷目录总大小上限（MiB，递归 `lstat` 不跟随 symlink）；`<=0` 表示不限制 |
| `CONTAINER_VOLUME_RETENTION_DAYS` | `7` | 已销毁（`destroyed`）容器保留卷超过该天数后在对账中自动清理；`<=0` 表示不自动清理 |
| `CONTAINER_PORTS_ENABLED` | `false` | 是否允许容器声明 `ports` 并发布到 `127.0.0.1` 及启用 HTTP 代理；`false` 时注册/修改/启动带非空 `ports` 返回 `503`（`ports_disabled`） |
| `CONTAINER_PORT_NETWORK` | `gpugw-ports` | 带发布端口的容器专用隔离 bridge 网络名称；启动前自动执行 `docker network create --driver bridge --opt com.docker.network.bridge.enable_icc=false`（无端口容器仍沿用 `CONTAINER_NETWORK_MODE`） |
| `CONTAINER_IMAGE_PULL_ENABLED` | `false` | 是否允许管理员通过接口触发 `docker pull`；`false` 时拉取接口返回 `503`（`image_pull_disabled`） |
| `CONTAINER_SHARED_GPU_ENABLED` | `false` | 是否允许 `gpu_mode=shared` 容器；`false` 时注册/修改/启动 `shared` 模式返回 `503`（`shared_gpu_disabled`） |
| `CONTAINER_SHARED_VRAM_BUDGET_MIB` | `8192` | `shared` 模式共享 GPU 显存预算总账本上限（MiB）；单容器 `vram_budget_mib` 不得超过该值 |
| `CONTAINER_DEFAULT_MAX_TOTAL_PER_KEY` | `20` | 单 Key 默认非销毁容器总数上限 |
| `CONTAINER_DEFAULT_CPU_CORES_PER_KEY` | `8.0` | 单 Key 默认运行中容器 CPU 核数配额 |
| `CONTAINER_DEFAULT_MEMORY_MIB_PER_KEY` | `8192` | 单 Key 默认运行中容器内存配额（MiB） |
| `CONTAINER_TEST_IDLE_SLEEP_SECONDS` | `600` | `profile=test` 默认空闲休眠秒数（0 关闭） |
| `CONTAINER_TEST_DESTROY_AFTER_SECONDS` | `3600` | `profile=test` 默认停止后自动销毁秒数（0 关闭） |
| `CONTAINER_PRODUCTION_IDLE_SLEEP_SECONDS` | `0` | `profile=production` 默认空闲休眠秒数（0 关闭） |
| `CONTAINER_PRODUCTION_DESTROY_AFTER_SECONDS` | `0` | `profile=production` 默认停止后自动销毁秒数（0 关闭） |

宿主机目录布局：
- 受管卷目录：`<GPU_GATEWAY_DATA_DIR>/containers/volumes/<container_id>/<volume_name>`
- 临时环境变量目录：`<GPU_GATEWAY_DATA_DIR>/containers/runtime/<container_id>/env`（`0o600` 权限，容器停止或销毁时清理）

## 3. 权限模型与 Scope

- `ALLOWED_SCOPES` 新增 `containers`（可选：`admin`、`blender`、`comfyui`、`ollama`、`containers`）。
- **普通 SSO 用户**：通过 `POST /v1/sso/keys` 自建 Key 仅允许 `blender`/`comfyui`/`ollama`，申请 `containers` 会返回 `403`。
- **管理员授权**：可通过 `/v1/admin/keys`、`/v1/sso/admin/keys` 或 SSO 管理后台复选框为 Key 授予/移除 `containers`。
- **Bearer API 访问边界**：
  - `/v1/containers*` 需要 `containers` 或 `admin` scope（缺少返回 `403` `insufficient_scope`）。
  - 普通 Key 仅能访问自己 `key_id` 创建的容器，越权访问他人容器返回 `404`（`not_found`，不泄露存在性）；`admin` Key 可访问和操作全部容器。
  - `/v1/admin/containers*` 与 `/v1/admin/audit` 需要 `admin` scope。
- **SSO 容器 API 权限与绑定门禁（`/v1/sso/containers*`、`/v1/sso/admin/containers*`）**：
  - 普通 SSO 用户调用 `/v1/sso/containers*` 受绑定门禁约束（未绑定有效 API Key 返回 `403` `key_binding_required`）；SSO 管理员豁免绑定门禁。
  - 普通 SSO 用户仅可列出、查看与操作归属于本人名下 Key（`api_keys.owner_id == user.id`）的容器，越权访问他人容器返回 `404`；SSO 管理员可操作任意容器。
  - `POST /v1/sso/containers?key_id=`：`key_id` 可选。省略时若名下恰有 1 个启用且未吊销并具备 `containers`/`admin` scope 的 Key 则自动选用；有多个则返回 `409`（`key_id_required`）；无可用 Key 返回 `403`（`insufficient_scope`）。指定 `key_id` 时校验归属（管理员任意）、未吊销、已启用且具备 `containers`/`admin` scope。SSO 容器接口不强制 `Idempotency-Key`。

## 4. 数据模型与幂等迁移

`Database.init_schema()` 幂等执行：
- `containers` 表：主键 `id`（`ct_<16hex>`）、`name`、`key_id`、`owner_id`（创建时快照 Key 的 `owner_id`）、`image`、`command`、`args`、`working_dir`、`env`（仅入库，API 响应绝不回显明文，仅返回 `env_keys`）、`volumes`、`ports_json`、`assigned_ports_json`、`cpu_cores`、`memory_mib`、`gpu_mode`、`vram_budget_mib`、`pids_limit`、`shm_size_mib`、`max_runtime_seconds`、`effective_max_runtime_seconds`、`desired_state`、`actual_state`、`container_name`（固定 `gpugw-ct-<id>`）、时间与错误字段。
  - 对已有旧库通过 `PRAGMA table_info(containers)` 幂等补齐 `ports_json` 与 `assigned_ports_json`（默认 `'[]'`）。
  - 部分唯一索引 `idx_containers_key_name_active`：同一 `key_id` 下非 `destroyed` 容器的 `name` 必须唯一，冲突返回 `409`（`container_name_exists`）。
- `audit_events` 表：自增主键 `id`、`actor_type`（`api_key`/`sso`/`system`）、`actor_id`、`action`、`target_type`、`target_id`、`result`（`ok`/`error`）、`detail`（JSON，不含 `env` 值）、`created_at`。
- `idempotency_keys` 表：主键 `id`、`key_id`、`idempotency_key`、`method`、`path`、`request_hash`、`state`（`pending`/`completed`）、`status_code`、`response_json`、`created_at`、`updated_at`、`expires_at`（`NULL` 表示永不过期）；唯一约束 `UNIQUE(key_id, idempotency_key)`，索引 `idx_idempotency_expires(expires_at)`。

### 5.0 写请求 `Idempotency-Key` 幂等语义
以下容器写接口支持可选请求头 `Idempotency-Key`（`GET` 查询接口不使用）：`POST /v1/containers`、`PATCH /v1/containers/{id}`、`POST /v1/containers/{id}/start`、`POST /v1/containers/{id}/stop`、`POST /v1/containers/{id}/destroy`、`POST /v1/containers/batch`。
- **格式校验**：长度 1..128，仅允许 `[A-Za-z0-9._:-]`；若传入但格式非法，返回 `400`（`invalid_request`）。
- **指纹计算**：在认证、权限与请求参数校验通过后，按 `method + 实际请求 path + sort_keys 规范化 JSON 请求体` 计算 SHA-256（空请求体按 `{}` 规范化）；仅存储摘要与 `ContainerOut` 响应快照，不存储任何 `env` 明文。
- **行为规则**（按 `(key_id, idempotency_key)` 隔离，不同 API Key 互不影响）：
  - 已有未过期 `completed` 记录且指纹一致：直接重放原 HTTP 状态码与 JSON 响应体，不重复执行，并附加响应头 `Idempotent-Replayed: true`。
  - 已有未过期记录但指纹不一致：返回 `409`（`idempotency_key_conflict`）。
  - 已有未过期 `pending` 记录：返回 `409`（`idempotency_in_progress`），并附带 `Retry-After: 1`。
  - 执行过程抛出异常或返回 4xx/5xx：自动删除 `pending` 记录（不缓存错误），允许调用方原样重试；仅 2xx 成功响应落库为 `completed`。
  - 过期条目（`expires_at <= now`）在周期对账或启动对账中被清理，若清理前再次收到同 Key 请求也会直接视作新请求处理。`CONTAINER_IDEMPOTENCY_TTL_SECONDS <= 0` 时不设置 `expires_at` 也不做 TTL 清理。

## 5. HTTP API 规范

所有接口均遵循统一错误体 `{"error": {"code": "...", "message": "..."}}`。

### 5.1 注册容器 `POST /v1/containers`
仅校验并入库（状态 `desired_state=stopped`、`actual_state=stopped`），不触发 Docker。

请求示例：
```json
{
  "name": "worker-1",
  "image": "ghcr.io/example/worker:v1",
  "command": ["python3"],
  "args": ["-m", "http.server", "8080"],
  "working_dir": "/workspace",
  "env": {"APP_ENV": "prod", "SECRET_TOKEN": "top-secret"},
  "volumes": [
    {"name": "workspace", "mount_path": "/workspace", "read_only": false}
  ],
  "ports": [
    {"container_port": 8080, "protocol": "tcp"}
  ],
  "cpu_cores": 2.0,
  "memory_mib": 1024,
  "gpu_mode": "none",
  "vram_budget_mib": null,
  "pids_limit": 128,
  "shm_size_mib": 64,
  "max_runtime_seconds": 3600
}
```

响应示例（`201 Created`）：
```json
{
  "id": "ct_1a2b3c4d5e6f7a8b",
  "name": "worker-1",
  "key_id": "key_...",
  "owner_id": "uid-alice",
  "image": "ghcr.io/example/worker:v1",
  "command": ["python3"],
  "args": ["-m", "http.server", "8080"],
  "working_dir": "/workspace",
  "env_keys": ["APP_ENV", "SECRET_TOKEN"],
  "volumes": [{"name": "workspace", "mount_path": "/workspace", "read_only": false}],
  "ports": [{"container_port": 8080, "protocol": "tcp"}],
  "assigned_ports": [],
  "cpu_cores": 2.0,
  "memory_mib": 1024,
  "gpu_mode": "none",
  "vram_budget_mib": null,
  "pids_limit": 128,
  "shm_size_mib": 64,
  "max_runtime_seconds": 3600,
  "effective_max_runtime_seconds": null,
  "desired_state": "stopped",
  "actual_state": "stopped",
  "container_name": "gpugw-ct-ct_1a2b3c4d5e6f7a8b",
  "created_at": "2026-12-15T09:00:00+00:00",
  "updated_at": "2026-12-15T09:00:00+00:00",
  "started_at": null,
  "stopped_at": null,
  "last_error_code": null,
  "last_error_message": null,
  "last_exit_code": null
}
```

### 5.2 查询、修改、启停、销毁与批量操作
- `GET /v1/containers?actual_state=&include_destroyed=false&all=false&limit=50&offset=0`：普通 Key 仅见自己名下（默认不含 `destroyed`）；`admin` Key 传 `all=true` 可查看全部 Key 容器。
- `GET /v1/containers/{id}`：查看单个容器详情；非管理员访问他人容器返回 `404`。
- `PATCH /v1/containers/{id}`：仅非运行/非过渡态且非 `destroyed` 容器允许修改 spec（运行/过渡中返回 `409` `container_running`，已销毁返回 `409` `container_destroyed`）；支持 `clear_working_dir` 与 `clear_vram_budget`。
- `POST /v1/containers/{id}/start`：幂等启动（已 `running` 直接返回当前记录；已 `destroyed` 返回 `409` `container_destroyed`）。
- `POST /v1/containers/{id}/stop`：停止并移除 Docker 容器、释放 GPU 租约并计费、清理临时 `--env-file` 目录；对已 `stopped`/`exited`/`failed`/`missing` 容器幂等返回 `200`；对已 `destroyed` 容器返回 `409`（`container_destroyed`）。
- `POST /v1/containers/{id}/destroy`：可选请求体 `{"remove_volumes": false}`；若运行中则先停止并结算 GPU 租约，再标记 `destroyed`（幂等）；`remove_volumes=true` 时调用 `safe_rmtree_no_follow` 清理受管卷目录并拒绝符号链接。
- `POST /v1/containers/batch`：
  ```json
  {
    "action": "start",
    "container_ids": ["ct_1", "ct_2"],
    "best_effort": true,
    "remove_volumes": false
  }
  ```
  - `action` 支持 `start`、`stop`、`destroy`、`restart`（`restart` 为先 stop 计费再 start 重检资源/租约）；单次最多 50 个。
  - `best_effort=false` 时遇到首个失败项立即中止，未处理的后续项不再执行（不出现在 `results` 中）。
  - 返回 `{"ok": bool, "results": [{"container_id", "ok", "container", "error"}]}`。

### 5.3 管理员接口（Bearer 与 SSO 管理端）
- Bearer：`GET /v1/admin/containers?key_id=&actual_state=&include_destroyed=true&limit=50&offset=0`
- Bearer：`GET /v1/admin/audit?target_type=&target_id=&action=&limit=50&offset=0`
- Bearer：`GET /v1/admin/containers/images` / `POST /v1/admin/containers/images/pull`
- SSO 管理员：`GET /v1/sso/admin/containers`、`GET /v1/sso/admin/audit`、`GET /v1/sso/admin/containers/images`、`POST /v1/sso/admin/containers/images/pull`
- 镜像列表通过 `docker images` 过滤 `<none>:<none>` 后返回 `{"items": [{"image", "id", "size", "allowed"}]}`；镜像拉取需同时开启 `CONTAINER_IMAGE_PULL_ENABLED=true` 且镜像命中 `CONTAINER_IMAGE_ALLOWLIST`（超时上限 600 秒），成功写入 `container.image_pull` 审计事件。

### 5.4 端口发布、受鉴权 HTTP 代理与日志查询
- **端口发布**：`ports` 最多 5 项且端口（1..65535）不重复，仅支持 `tcp`。启动时通过 `--publish 127.0.0.1::<port>/tcp` 绑定宿主机回环随机端口并接入 `enable_icc=false` 的 `CONTAINER_PORT_NETWORK`；启动后与无 GPU 启动接管后通过 `docker port` 写入 `assigned_ports`（`[{"container_port": 8080, "host_ip": "127.0.0.1", "host_port": 49153}]`），停止/销毁/对账停止时清空为 `[]`。
- **HTTP 代理（不含 WebSocket）**：
  - Bearer：`ANY /v1/containers/{id}/proxy/{port}` 与 `/v1/containers/{id}/proxy/{port}/{path:path}`（无需 `Idempotency-Key`）。
  - SSO：`ANY /v1/sso/containers/{id}/proxy/{port}` 与 `/v1/sso/containers/{id}/proxy/{port}/{path:path}`。
  - 支持 `GET`/`POST`/`PUT`/`PATCH`/`DELETE`/`HEAD`/`OPTIONS`，超时 30 秒，流式返回响应体，保留 `Location` 不改写；容器未运行返回 `409`（`container_not_running`），端口未发布返回 `404`（`port_not_published`），上游连接失败返回 `502`（`container_proxy_error`）。
  - **请求头安全剥离**：转发前强制移除 `Authorization`、`Cookie`、`Host`、所有 `X-Authentik-*`、`X-Gateway-SSO-Secret`（及配置的自定义 secret header）与 hop-by-hop 头；响应侧过滤 hop-by-hop 头。
- **日志查询**：
  - Bearer：`GET /v1/containers/{id}/logs?tail=200&timestamps=false`（`tail` 范围 `1..2000`）
  - SSO：`GET /v1/sso/containers/{id}/logs?tail=200&timestamps=false`
  - 返回 `{"container_id", "container_name", "tail", "timestamps", "truncated", "text"}`；合并 stdout+stderr，单次超过 256 KiB 保留末尾并设 `truncated=true`。容器未运行返回 `409`（`container_not_running`）。

### 5.5 SSO 用户容器接口
- `GET /v1/sso/containers?actual_state=&include_destroyed=false&all=false&limit=50&offset=0`
- `POST /v1/sso/containers?key_id=`
- `POST /v1/sso/containers/batch`（跨同一用户多个 Key 的容器按项解析所属 Key 执行，最多 50 项）
- `GET /v1/sso/containers/{id}`、`PATCH /v1/sso/containers/{id}`、`POST /v1/sso/containers/{id}/start|stop|destroy`、`GET /v1/sso/containers/{id}/logs`、`ANY /v1/sso/containers/{id}/proxy/{port}[/{path}]`

## 6. 资源账本、GPU 仲裁与计费语义

- **CPU / RAM 容量校验**：启动前在 `ContainerManager` 锁内统计所有 `actual_state IN ('creating','starting','running','stopping')` 容器占用的 `cpu_cores` 与 `memory_mib`，需满足：
  - `sum_cpu + new_cpu + CONTAINER_HOST_CPU_RESERVE_CORES <= host_cpu`
  - `sum_mem + new_mem + CONTAINER_HOST_MEMORY_RESERVE_MIB <= host_mem`
  不满足返回 `409`（`insufficient_resources`）；无法读取宿主机容量时返回 `503`（`host_capacity_unavailable`）；单 Key 运行中容器数达到 `CONTAINER_MAX_RUNNING_PER_KEY` 返回 `409`（`container_limit_exceeded`）。
- **GPU 独占、共享与非独占**：
  - `gpu_mode="none"`：不申请 `GpuArbiter` 租约、不扣减 `gpu_seconds_used`，可与其他容器和 GPU 任务并发；`effective_max_runtime_seconds = max_runtime_seconds`。
  - `gpu_mode="exclusive"`：
    1. 使用 `compute_effective_timeout(requested_timeout=max_runtime_seconds, max_call_seconds=key.max_call_seconds, remaining_gpu_seconds=key.remaining_gpu_seconds())` 计算有效运行时长上限（配额不足返回 `402` `quota_exceeded`）。
    2. 调用 `GpuArbiter.try_acquire(kind="container", key_id=key.id)` 获取非阻塞独占租约；若当前有独占持有者、共享租约、预留者或排队等待者，遵守现有 FIFO 语义不插队，直接返回 `503`（`gpu_busy`，带 `Retry-After: 5`）。
    3. `docker run` 失败时立即释放租约且不计费（`bill=False`）；运行期间周期对账通过 `GpuLease.bill_progress(status="partial")` 按累计挂钟 `ceil(elapsed)` 与已结算秒数的差额增量写入 `usage_events`（`kind="container"`，`status="partial"`）并累加 `api_keys.gpu_seconds_used`；正常停止、销毁、超时或对账停止时由 `release()` 仅补扣剩余差额，保证分段合计严格等于最终 `ceil(总时长)`，不重复计费（既有 Blender/ComfyUI/Ollama 任务不调用分段，行为完全不变）。
    4. 周期对账发现运行中 GPU 容器（`exclusive` 与 `shared`）在 `bill_progress()` 后 Key 剩余配额 `<= 0`，立即自动停止并标记 `last_error_code="quota_exceeded"`、写入审计 `container.quota_exceeded_stopped`；注：在离散对账周期下若容器在周期内耗尽配额，本次结算按实际已运行整秒数记账，`remaining_gpu_seconds()` 钳位为 `0` 不为负；网关重启后所有 GPU 容器已由启动对账停止，不补扣停机期间费用。
  - `gpu_mode="shared"`（受控共享 GPU）：
    1. 需开启 `CONTAINER_SHARED_GPU_ENABLED=true`，且 `vram_budget_mib` 必填（`>= 256` 且 `<= CONTAINER_SHARED_VRAM_BUDGET_MIB`）。
    2. 调用 `GpuArbiter.try_acquire_shared(...)`：仅当当前无独占持有者且无独占预留/等待者（防止共享任务让独占队列饥饿）且已分配共享显存 + 当前请求 `<= CONTAINER_SHARED_VRAM_BUDGET_MIB` 时成功，支持多个 `shared` 容器并存；独占占用或排队时返回 `503`（`gpu_busy`），显存预算不足返回 `409`（`shared_vram_budget_exceeded`）。
    3. 当存在活跃共享租约时，新的独占 `try_acquire` 返回 `503`（`gpu_busy`），独占 `acquire` 进入 FIFO 队列等待直到全部共享租约释放（不抢占）。
    4. 运行计费、有效时长上限、配额耗尽停止及重启清理语义与 `exclusive` 一致。
  - `vram_budget_mib`：本阶段在 `exclusive` 与 `shared` 中均仅用于网关级预算账本与提示，传入 `--gpus all`，不在消费级 GPU Docker 层执行 MPS/MIG 硬显存隔离。
- **受管卷配额与过期保留回收**：
  - 启动前与周期对账均按递归 `lstat`（不跟随符号链接）统计 `<volumes_dir>/<container_id>` 常规文件总字节数；超过 `CONTAINER_VOLUME_QUOTA_MIB`（`>0` 时）启动前返回 `409`（`volume_quota_exceeded`），运行中超限由对账自动停止并标记 `last_error_code="volume_quota_exceeded"`、写入审计 `container.volume_quota_exceeded_stopped`。
  - 对 `actual_state="destroyed"` 且 `stopped_at`（缺失回退 `updated_at`）早于 `CONTAINER_VOLUME_RETENTION_DAYS` 天的容器，周期对账调用 `safe_rmtree_no_follow` 自动删除 `<volumes_dir>/<container_id>` 并写入审计 `container.volumes_retention_removed`（保留数据库记录；目录已不存在则跳过不重复审计）。

## 7. Docker 安全参数与输入校验

每次 `docker run -d` 固定强制注入以下参数（外部不可覆盖）：
- 标签：`--label managed_by=gpu-gateway --label gw_container_id=<id> --label gw_key_id=<key_id>`
- 权限隔离：`--cap-drop=ALL --security-opt=no-new-privileges`
- 网络与资源：无端口容器使用 `--network <CONTAINER_NETWORK_MODE>`，有端口容器自动加入启用 `enable_icc=false` 的 `<CONTAINER_PORT_NETWORK>` 并强制只绑定 `--publish 127.0.0.1::<port>/tcp`；同时注入 `--cpus`、`--memory` + `--memory-swap`（禁用额外 swap）、`--pids-limit`、`--shm-size`、`--pull=<never|missing|always>`
- 环境变量：仅在 `env` 非空时生成 `0o600` 权限临时文件并通过 `--env-file` 传入，明文绝不进入命令 `argv` 与 API 响应；`env` 键名受 `^[A-Za-z_][A-Za-z0-9_]*$` 限制且值禁止 NUL 与换行符。
- 挂载卷：仅允许受管卷目录映射，禁止宿主任意路径挂载；`mount_path` 拒绝 `/` 及系统敏感路径前缀（`/proc`、`/sys`、`/dev`、`/etc`、`/bin`、`/sbin`、`/usr`、`/boot`、`/lib`、`/lib64`、`/run`、`/var/run`、`/var/lib/docker`）。

## 8. 对账与故障恢复语义

- **启动对账（`reconcile_startup`）**：
  - `gpu_mode` 为 `exclusive` 或 `shared` 且 DB 记录 `running`：因重启丢失内存租约，停止并清理容器，更新为 `stopped`（`last_error_code=gateway_restarted`，清空 `assigned_ports`）。
  - `gpu_mode=none` 且 DB 记录 `running`：Docker 仍在运行则接管保留 `running` 与原 `started_at`（如有端口则刷新 `assigned_ports`）；若缺失或已退出则标记 `stopped`（`container_missing` / `container_exited`）。
  - 过渡态（`creating`/`starting`/`stopping`/`destroying`）残留统一收敛清理。
  - Docker 中带 `managed_by=gpu-gateway` 标签但 DB 无记录或非运行状态的孤儿容器直接 `rm -f` 并记录 `container.orphan_removed` 审计事件。
- **周期对账（`reconcile_once` / `check_expirations`）**：
  - 对运行中 `gpu_mode` 为 `exclusive` 或 `shared` 的容器先执行 `bill_progress()` 分段结算，若 Key 剩余配额 `<= 0` 自动停止并标记 `quota_exceeded`。
  - 超过 `started_at + effective_max_runtime_seconds` 自动停止并标记 `max_runtime_exceeded`，结算 GPU 租约。
  - 关联 Key 被吊销或禁用时自动停止并标记 `key_revoked` / `key_disabled`，结算 GPU 租约。
  - 运行中受管卷目录超出 `CONTAINER_VOLUME_QUOTA_MIB` 时自动停止并标记 `volume_quota_exceeded`。
  - 同步检测缺失/退出容器与孤儿容器并写入审计日志；清理过期 `destroyed` 容器卷目录及过期 `idempotency_keys` 记录。

## 9. 常见错误码

| HTTP 状态码 | error.code | 说明 |
|---|---|---|
| `400` | `image_not_allowed` / `invalid_request` | 镜像不在允许白名单内或参数非法 |
| `402` | `quota_exceeded` | 独占 GPU 容器所需配额不足 |
| `403` | `insufficient_scope` / `key_disabled` | 缺少 `containers` scope 或关联 Key 已禁用 |
| `404` | `not_found` / `port_not_published` | 容器不存在、无权访问他人容器，或目标端口未发布 |
| `409` | `container_name_exists` / `container_running` / `container_not_running` / `container_destroyed` / `container_limit_exceeded` / `insufficient_resources` / `volume_quota_exceeded` / `shared_vram_budget_exceeded` / `key_id_required` / `idempotency_key_conflict` / `idempotency_in_progress` | 重名、状态冲突、超运行数/宿主资源/卷容量/共享显存预算上限、多 Key 未指定 `key_id`，或幂等键冲突/处理中 |
| `502` | `container_runtime_error` / `container_proxy_error` | Docker 运行时调用失败/超时，或容器代理连接上游失败 |
| `503` | `containers_disabled` / `ports_disabled` / `image_pull_disabled` / `shared_gpu_disabled` / `gpu_busy` / `host_capacity_unavailable` | 未启用容器托管/端口/拉取/共享 GPU、GPU 繁忙或无法读取宿主机容量 |

## 10. 后续路线（M3 前端与扩展规划）

M3 后端与控制面 API 已全部落地，以下前端与扩展能力留在下一阶段推进，详见 [docs/CONTAINER_HOST_ROADMAP.md](../docs/CONTAINER_HOST_ROADMAP.md)：
- 前端控制台「容器」管理页与镜像拉取 UI（调用上述 `/v1/sso/containers*` 与 `/v1/sso/admin/containers*` 接口）
- WebSocket 代理隧道支持


## 容器配额、生命周期策略与心跳（后续增强）

### 容器配额（按 API Key）
- 每个 API Key 支持四类容器配额覆盖字段：`container_max_running`、`container_max_total`、`container_max_cpu_cores`、`container_max_memory_mib`，为 `NULL` 时分别回落到 `CONTAINER_MAX_RUNNING_PER_KEY`、`CONTAINER_DEFAULT_MAX_TOTAL_PER_KEY`、`CONTAINER_DEFAULT_CPU_CORES_PER_KEY`、`CONTAINER_DEFAULT_MEMORY_MIB_PER_KEY`。
- 管理接口：Bearer `POST /v1/admin/keys`、`PATCH /v1/admin/keys/{key_id}` 与 SSO `POST /v1/sso/admin/keys`、`PATCH /v1/sso/admin/keys/{key_id}`（或 `PATCH /v1/sso/keys/{key_id}` 管理员）均可设置上述字段；`clear_container_quota=true` 清除全部覆盖值。普通 SSO 用户自建 Key 不可指定这些字段（返回 `403`）。
- 配额校验点：
  - 注册容器：非销毁容器总数 <= `container_max_total`，单容器 `cpu_cores` / `memory_mib` 不得超过 Key 配额（`409 container_quota_exceeded`）。
  - 启动容器：运行中容器数 < `container_max_running`（`409 container_limit_exceeded`）；运行中容器 CPU 与内存累计 + 本次不得超过 Key 配额（`409 container_quota_exceeded`）；随后仍受宿主机容量账本约束（`insufficient_resources`）。
  - GPU 秒配额沿用 Key 级 `gpu_seconds_limit` / `gpu_seconds_used`、`max_call_seconds` 与租约计费。
- 查询接口：`GET /v1/containers/quota`（Bearer，需 `containers` scope）与 `GET /v1/sso/containers/quota?key_id=` 返回：
  - `limits`：`container_max_running`、`container_max_total`、`container_max_cpu_cores`、`container_max_memory_mib`、`gpu_seconds_limit`
  - `usage`：`total_containers`、`running_containers`、`active_cpu_cores`、`active_memory_mib`、`gpu_seconds_used`、`gpu_seconds_remaining`

### 自动休眠 / 自动销毁与 persistent
- 容器新增字段：`profile`（`test` | `production`，默认 `test`）、`persistent`（bool，未显式指定时 `test=false`、`production=true`）、`auto_sleep_seconds`、`destroy_after_seconds`、`last_active_at`、`last_stop_reason`。未指定 `auto_sleep_seconds` / `destroy_after_seconds` 时创建（或 PATCH clear）按 profile 取全局默认值；`persistent=true` 时 `destroy_after_seconds` 强制保留为 `0`（永不自动销毁）。
- 默认策略：`test` 空闲 600 秒自动休眠（停止容器并删除运行时 env 目录，保留对外定义与受管卷，可再次 start），停止 3600 秒后自动销毁并清理受管卷；`production` 默认既不自动休眠也不自动销毁。`PATCH /v1/containers/{id}` 可在非运行/过渡态修改 `profile`、`persistent`、`auto_sleep_seconds`、`destroy_after_seconds`（`clear_auto_sleep_seconds`/`clear_destroy_after_seconds` 恢复 profile 默认）。
- 空闲判定：`last_active_at` 在每次成功 start、受鉴权容器 HTTP 代理请求以及 `POST /v1/containers/{id}/heartbeat`（SSO：`POST /v1/sso/containers/{id}/heartbeat`）时刷新，空闲时长从 `max(last_active_at, started_at)` 计算；后台对账每 `CONTAINER_RECONCILE_INTERVAL_SECONDS` 执行一次检查。
  - 运行中容器：空闲达到 `auto_sleep_seconds` 时自动休眠（`last_stop_reason=idle_sleep`，审计 `container.auto_sleep`）；若未启用休眠或 `destroy_after_seconds <= auto_sleep_seconds` 且空闲达到销毁阈值，则直接自动销毁（`last_stop_reason=auto_destroy`）。
  - 已停止/退出/失败容器：非 persistent 且停止时间达到 `destroy_after_seconds` 时自动销毁并删除受管卷（审计 `container.auto_destroy`）。
  - 自动销毁与自动休眠同样遵守 Key 吊销/禁用、GPU 配额耗尽、`max_runtime_seconds` 超时、受管卷超限等既有停止/清理逻辑。
