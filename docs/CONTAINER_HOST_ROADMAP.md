# 容器托管（Container Host API）演进规划

本文档面向 `gpu-gateway` 后续扩展「远端容器托管与生命周期编排 API」提供可执行技术路线图，仅作架构与实施规划，不包含实现代码。

## 1. 目标与非目标

### 目标
- 允许已鉴权调用方通过统一 REST API 注册、批量启停、销毁与重建持久化或长稳运行容器工作负载（如开发沙箱、推理常驻容器、批处理环境）。
- 将容器工作负载的 GPU、CPU、内存与存储配额纳入现有的 API Key + SSO 归属体系与统一计费/审计框架。
- 在单机单卡（RTX 4090 24GB）环境下，保持与现有 Blender / ComfyUI / Ollama 三类 GPU 工作负载的资源互斥与安全边界。

### 非目标
- 不建设多节点 Kubernetes / Nomad 集群调度器；定位仍为单宿主机轻量容器控制面。
- 不直接暴露宿主机 Docker socket 给用户，不直接向公网暴露容器端口。
- 不支持任意特权容器（`--privileged`）、宿主机根文件系统挂载或 `network=host`（除非未来管理员显式白名单审批）。

## 2. 远端容器注册与 API 模型设计

### 2.1 工作负载定义（Workload Spec）
远端调用方通过 `POST /v1/containers` 注册工作负载声明，核心字段：
- **标识与元数据**：`name`（同一 `owner_id` 或 `key_id` 下唯一）、`labels`、`description`、`idempotency_key`。
- **镜像与启动参数**：`image`（受允许仓库/前缀白名单约束）、`command` / `args`（数组形式，禁止 shell 拼接）、`working_dir`、`env`（环境变量键值表，敏感字段脱敏存储，仅返回键名或掩码）。
- **挂载卷（Volumes）**：仅允许网关受管目录（如 `<data_dir>/volumes/<owner_or_key>/<volume_name>`）绑定到容器内非敏感路径；禁止任意宿主机路径映射，清理复用 `safe_resolve_under` 与 `safe_rmtree_no_follow`。
- **端口声明**：声明容器内监听端口（如 `8080/tcp`），由网关动态分配或映射 `127.0.0.1:<ephemeral_port>`，对外统一通过网关反向代理或受鉴权转发路径暴露。
- **资源配额（Resources）**：`cpu_cores`（如 `2.0`，映射到 `--cpus`）、`memory_mib`（映射到 `--memory` 与 `--memory-swap`）、`gpu_mode`（`none` / `exclusive` / `shared`）、`vram_budget_mib`（预留显存预算）、`pids_limit`、`shm_size_mib`。
- **运行策略**：`restart_policy`（`no` / `on-failure`）、`auto_stop_idle_seconds`（空闲自动回收）、`max_runtime_seconds`（单次运行上限）。

### 2.2 权限 Scope 与归属集成
- 在 `ALLOWED_SCOPES` 中新增 `containers`（管理员可在 `/v1/admin/*` 与 `/v1/sso/admin/*` 授权；普通用户自建 Key 默认不含或按配置决定是否开放）。
- 资源归属沿用当前 Key 绑定制度：容器实例记录 `key_id` 与创建时的 `owner_id`（解析自 Key 的 `owner_id`）；非管理员 SSO 用户仅能操作名下 Key 关联的容器，管理员可查看与管理全部容器。

## 3. 资源分配与 GPU 仲裁整合

### 3.1 与现有 GPU 负载互斥与共享策略
当前 `GpuArbiter` 采用全局单卡租约锁保障 Blender / ComfyUI / Ollama 互斥。引入托管容器后，GPU 分配分为三档：
1. **无 GPU 容器（`gpu_mode=none`）**：不进入 `GpuArbiter`，仅受 CPU/RAM 预算池约束，可与任意 GPU 任务并发运行。
2. **独占 GPU 容器（`gpu_mode=exclusive`）**：启动前必须申请 `GpuArbiter` 租约（或作为长租约持有者），租约期间阻塞 Blender / ComfyUI / Ollama；停止或超时后释放租约。需评估：长稳独占容器必须设置 `max_runtime_seconds` 或允许高优先级短任务抢占策略，防止单容器长期饿死其他用户。
3. **受控共享 GPU 容器（`gpu_mode=shared`，二期可选）**：仅在明确配置共享显存上限（如 `VRAM_TOTAL_MIB - RESERVE_FOR_SHORT_JOBS`）时允许与轻负载共存，或通过显存配额账本做软预留；在未引入 MPS / MIG 的消费级显卡（RTX 4090）上，**一期强烈建议仅开放 `none` 与 `exclusive` 两种模式**，避免 OOM 互相拖垮。

### 3.2 CPU 与内存配额及超卖策略
- 基于 `app/host.py` 采集的宿主机总核数与总物理内存，维护网关侧容量账本：
  - `reserved_cpu_cores`：运行中容器 `cpu_cores` 之和，设置系统预留（如至少保留 2 核给网关/Docker/systemd）。
  - `reserved_memory_mib`：运行中容器 `memory_mib` 之和，设置系统预留（如至少保留 4096 MiB 给宿主机与后端服务）。
- **超卖策略**：默认关闭内存超卖（`sum(memory_mib) <= host_total_mib - host_reserve_mib`），防止 Linux OOM Killer 误杀网关或 `comfyui`/`ollama`；CPU 可配置超卖系数（默认 `1.0x`，可选 `1.5x`）。

## 4. 生命周期状态机、批量操作与状态对账

### 4.1 状态机与幂等键
- 容器定义两类状态：`desired_state`（`running` / `stopped` / `destroyed`）与 `actual_state`（`creating` / `starting` / `running` / `stopping` / `stopped` / `exited` / `failed` / `destroying` / `destroyed` / `missing`）。
- 写操作（注册、批量启停、销毁、重建）支持 `Idempotency-Key` 请求头与持久化去重表（`idempotency_keys`，含请求指纹与响应快照），避免网络重试导致重复建容器或重复扣费。

### 4.2 批量操作与重建
- 提供批量接口：`POST /v1/containers/batch`（动作 `start` / `stop` / `restart` / `destroy` / `rebuild`，传入 `container_ids` 与并发策略 `all_or_nothing` / `best_effort`）。
- **重建（rebuild）**：按最新 spec 或指定镜像重新创建容器，保留持久化受管卷，原子切换新旧容器（先拉起校验通过或先停旧再启新，若占用 GPU 需先停旧释放租约再启新）。

### 4.3 状态对账（Reconciler）、孤儿清理与故障恢复
- 所有由网关创建的容器统一打固定 Docker Label：`managed_by=gpu-gateway`、`gw_container_id=<id>`、`gw_key_id=<key_id>`、`gw_owner_id=<uid>`。
- 后台对账协程周期执行（例如每 15-30 秒）：
  1. 扫描 `docker ps -a --filter label=managed_by=gpu-gateway` 与 SQLite `containers` 表比对。
  2. **desired=running 但实际 exited/missing**：按 `restart_policy` 尝试重启或标记 `failed` 并释放占用的 GPU/CPU/RAM 账本。
  3. **孤儿容器（Docker 存在但 DB 无记录或已 `destroyed`）**：记录审计日志后安全 `docker rm -f` 清理。
  4. **网关重启恢复**：启动时先跑一次全量对账，重建内存资源账本与仍存活的独占 GPU 租约；若发现 `exclusive` 容器在停机期间异常退出，立即回收残余状态。

## 5. 网络隔离与访问入口

- **禁止裸暴露公网端口**：容器不绑定 `0.0.0.0:<port>`，默认加入无外网访问或受控出站的子网；若需提供 HTTP/WebSocket 访问，容器端口仅绑定 `127.0.0.1:<port>`。
- **统一入口**：继续由 Caddy + Authentik（或 Bearer Gateway Proxy `/v1/containers/{id}/proxy/*`）承接公网 TLS 与鉴权；对外通过 frp / Caddy 反代到网关本地端口，不绕过网关鉴权层。
- **出站控制**：默认禁用容器间横向互访（`--icc=false` 或独立网络），防止租户容器互相探测或访问宿主机内网管理面（如 ComfyUI `127.0.0.1:8188`、Ollama `127.0.0.1:11434`）。

## 6. 镜像策略、离线限制与数据清理

- **镜像白名单与离线兼容**：配置 `CONTAINER_IMAGE_ALLOWLIST`（允许的镜像仓库/前缀）与 `CONTAINER_PULL_POLICY`（`if-not-present` / `never` / `always`）。在内网或离线部署环境下，默认优先 `if-not-present` 或 `never`，由管理员预先拉取或同步离线镜像包；禁用匿名拉取不可信公共镜像。
- **卷与磁盘限额**：每个受管卷记录路径与配额提示，支持在容器销毁时按参数决定是否保留数据卷；超过 `CONTAINER_VOLUME_RETENTION_DAYS` 的已销毁无主卷由后台清理任务按 `safe_rmtree_no_follow` 回收。

## 7. 计费、审计日志与 UI 集成

- **计费集成**：
  - GPU 独占容器运行期间按墙钟秒数周期性记账（或停止/销毁时分段结算写入 `usage_events` 与 `api_keys.gpu_seconds_used`），配额耗尽（`remaining <= 0`）时触发自动停止容器并记录 `error_code=quota_exceeded`。
  - 后续可扩展独立的 CPU/RAM 积分或保留仅对 GPU 计费、对 CPU/RAM 做并发配额硬上限。
- **审计日志（`audit_events` 表）**：记录每次容器创建、启动、停止、重建、销毁、越权拒绝与对账清理动作，包含 `actor_type`（`sso` / `api_key` / `system`）、`actor_id`、`target_id`、动作与结果，不记录环境变量明文值。
- **UI 集成**：在现有 SPA 中新增「容器」标签页（需完成 API Key 绑定后可见），展示个人容器列表、状态、端口访问入口、资源占用与启停/销毁按钮；管理后台新增全局容器监控、配额占用总览与审计日志检索。

## 8. 单机 SQLite + 单 Worker 架构限制与演进条件

### 当前单机架构下的可行方案
- SQLite WAL + 单 Uvicorn worker（`--workers 1`）在百级容器、并发十位数控制面请求下完全胜任，且进程内状态锁与 `GpuArbiter` 无需分布式协调。
- Docker 交互可通过标准库 `asyncio.create_subprocess_exec("docker", ...)`（延续 `app/backends/blender.py` 模式，零新增依赖）或后续引入 `docker` SDK 实现；容器标准输出日志按需调用 `docker logs --tail` 异步流式返回。
- 耗时操作（镜像拉取、批量启动/销毁、重建）统一入队到异步 Worker 池，控制每类操作并发度（如最多同时拉取 1 个镜像、并发启停 2 个容器），避免阻塞 FastAPI 事件循环。

### 触发演进到多 Worker / 外部队列的阈值条件
当出现以下任一条件时，再考虑拆分进程或迁移存储：
1. **托管范围扩展到多台宿主机**：单进程内存仲裁无法跨机协调，需引入外部状态库（PostgreSQL）与节点 Agent。
2. **高频长连接/Proxy 流量阻塞事件循环**：大量 WebSocket / HTTP 隧道流量穿过网关导致 API 响应延迟升高，需把反向代理转发拆出（如动态下发 Caddy upstream）或拆分为控制面 + 独立数据面。
3. **SQLite 写入竞争**：审计日志与高频容器遥测写入导致 `busy_timeout` 频繁触发（>100 write/s），需将高频时序指标转出或升级数据库。

## 9. 分阶段里程碑与待拍板决策

### 里程碑与当前落地状态
- **M1（基础注册、单容器启停、对账与审计）— 已落地**（详见 [docs/CONTAINER_HOST_API.md](../docs/CONTAINER_HOST_API.md)）：
  - 已实现：`containers` 与 `audit_events` 幂等迁移、`containers` scope（仅管理员可授予）、Docker CLI 安全封装（`--cap-drop=ALL`、`--security-opt=no-new-privileges`、`--env-file` 0o600、受管卷目录防穿越）、CPU/RAM 预留容量账本、`GpuArbiter.try_acquire` 非阻塞独占租约与 `usage_events` 计费、单容器注册/修改/启停/销毁/批量操作（`start`/`stop`/`destroy`/`restart`）、启动与周期对账、孤儿容器清理、超时与吊销自动停止、`/v1/admin/containers` 与 `/v1/admin/audit`。
- **M2（幂等键与高级卷治理）— 已落地**（详见 [docs/CONTAINER_HOST_API.md](../docs/CONTAINER_HOST_API.md)）：
  - 已实现：`Idempotency-Key`（`idempotency_keys` 表、请求指纹校验、重放头 `Idempotent-Replayed: true`、错误不缓存、TTL 清理）、独占 GPU 容器运行期分段记账（`GpuLease.bill_progress()`）与配额耗尽自动停止（`quota_exceeded`）、受管卷容量上限（`CONTAINER_VOLUME_QUOTA_MIB`）与销毁后过期保留回收（`CONTAINER_VOLUME_RETENTION_DAYS`）。
- **M3（端口代理、日志、镜像、共享 GPU 与控制台 UI）— 已落地**（详见 [docs/CONTAINER_HOST_API.md](../docs/CONTAINER_HOST_API.md)）：
  - 已实现：`127.0.0.1` 环回端口发布与专用 `enable_icc=false` bridge 网络、Bearer/SSO 受鉴权 HTTP 反向代理（敏感头剥离与流式转发）、容器日志查询（`docker logs` 256 KiB 尾部截断）、Bearer/SSO 镜像列表与受控拉取、受控共享 GPU（`gpu_mode=shared` 显存账本与防饥饿 FIFO 仲裁）、SSO 普通用户与管理员容器 API（绑定门禁与跨 Key 批量操作），以及前端 SPA「容器」标签页、日志弹窗、代理访问链接与管理后台全局容器/镜像/审计面板。
  - 后续扩展项：WebSocket 代理隧道支持、多机与外部队列演进（见第 8 节触发条件）。

### 风险与待拍板决策清单
1. **独占 GPU 抢占策略**：当前 M3 已实现 `shared` 之间按显存预算并发、`exclusive` 与 `shared` 严格互斥排队（共享运行中阻塞独占但不被抢占，存在独占等待者时拒绝新共享防止饥饿）；长稳独占容器仍不被 Blender/ComfyUI/Ollama 自动抢占。
2. **默认开放程度**：已明确普通 SSO 用户自建 Key 仅含 `blender`/`comfyui`/`ollama`，`containers` scope 必须由管理员显式授予。
3. **镜像策略**：默认强制白名单与 `never`，M3 新增受控的管理员 `CONTAINER_IMAGE_PULL_ENABLED`（默认关闭，开启后也仅允许拉取命中 `CONTAINER_IMAGE_ALLOWLIST` 的镜像）。
4. **出站网络**：默认 `--network none`；启用端口发布时容器加入 `enable_icc=false` 的独立 bridge 网络 `CONTAINER_PORT_NETWORK`（默认 `gpugw-ports`）以便通过 `127.0.0.1:<host_port>` 代理。
5. **计费粒度**：无 GPU 容器（`gpu_mode=none`）不扣减 `gpu_seconds_used`；`exclusive` 与 `shared` 容器均按运行时长计费、分段结算并在配额耗尽时自动停止。
