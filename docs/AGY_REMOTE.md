# AGY 远端节点

[MCP 客户端配置与离线自检](../mcp/k11s-mcp/README.md) · [主控、调度员和执行者提示词](../mcp/k11s-mcp/PROMPTS.md)

`agy-mcp` 负责运行模型。网关提供 HTTP MCP 转发、任务文件交付和可选的单项目记忆回源。工作区和记忆回源分别启用，不要求先登录 AGY。单机、单 worker，按同一位受信任操作者设计，不适合多租户。

## 接入边界

| 调用方 | 工具面 | 网关权限 | 用途 |
|---|---|---|---|
| OpenCode 独立主控 | `local` + `K11S_SPLIT_DISPATCH=1` | 工作区专用 `agy`，已有 GPU 业务沿用原设置 | 31 项：文件、验收、GPU 和本机记忆；调度交给 `antigravity` |
| `antigravity` 子代理 | `dispatcher` | 独立 `agy` | 9 项 `agy_remote_*`，不开放通用 API 或文件操作 |
| Codex 主代理 | `dispatcher` + `K11S_DISPATCH_WORKSPACES=1` | 分别使用调度和工作区凭据 | 14 项：直接管理 AGY 和工作区，不经 `ocgo` |
| 远端 AGY | `remote` | 独立 `memory` | 3 项：指定项目搜索、列表和本机精简用户画像 |
| 本机回源服务 | 不运行 MCP 客户端工具面 | 独立 `memory_relay` | 主动领取请求，返回过滤后的结果 |

由管理员签发单一 scope 的专用 Key。管理表单原有的 GPU 默认选项也要取消。不要复用 admin Key，也不要向其他用户或自助申请开放这些权限。`K11S_SURFACE` 约束客户端工具列表，服务端使用 Key 校验；`agy` 权限包含工作区和上游 AGY，工具列表不是多租户权限边界。`ocremote` 的多个任务共用一个系统身份，不能互相隔离账户、进程或任务数据。

[网关 drop-in](../deploy/gpu-gateway.service.d/20-agy-workspaces.conf) 显式设 `AGY_DISPATCH_PAUSED=true`，只暂停 `/v1/agy/mcp`，不影响工作区和记忆回源。未加载模板时该开关默认 `false`。示例部署中的 `agy-mcp-remote.service` 启动后会自动查额度并拉起 `xdg-open`，因此已停止并禁用。未经登录和浏览器审核不要启动。网关改动需重启；`JobManager.stop` 会中断活动任务，有运行或排队作业时不要重启。分工模式下的 `K11S_WORKSPACE_KEY_FILE` 必须指向工作区专用文件，不回退到管理员权限。

## 工作区

1. 先备份原配置。检查 `/ssd/7a40/opencode-workspace` 为空且不含其他业务数据，预置属主 `gpugw:ocshare`、模式 `2750`。原先的 `2775` 不适用。`ocremote` 属于共享组。网关服务的 `deploy/gpu-gateway.service.d/20-agy-workspaces.conf` 提供补充组、可写路径和 `AGY_WORKSPACE_ROOT`；不设根目录时 API 返回 503。远端 AGY 的 systemd 可写范围应限于它自己的 HOME 和工作区，不要放开网关数据目录。
2. 主控用 `workspace_create` 创建任务，记录 `workspace_id`。同一把工作区 Key 调 `workspace_sync(workspace_id,root,files)`，只传已核对的相对文件清单，`root` 是本机绝对路径。每个工作树最多 2,048 个普通文件、合计 10 GiB，网关最多 32 个工作区。同步成功后不可覆盖，保留返回的 `cwd` 和基线摘要。响应丢失先查 `workspace_diff` 的 `synced`。不要同步凭据、依赖目录或整个用户目录；文件名过滤不能判断文件内容是否敏感。
3. 只有收到明确授权且账号就绪后，才查远端额度、用返回的 `cwd` 运行 `agy_remote_run`。`dispatcher` 的异步和同步入口都要求显式传入形如 `<K11S_AGY_REMOTE_CWD>/<workspace_id>/work` 的规范绝对路径，不传 `dirs`。优先异步，记录 `job_id` 和 `idempotency_key`。用 `agy_remote_status` 或 `agy_remote_wait` 跟踪同一任务；网络超时不代表任务取消。工作区没有与 AGY 作业自动绑定，一次只派一个任务。不要在任务仍运行时清理目录。
4. 确认任务已终止，调用 `workspace_diff(workspace_id)` 复核增删改和当前 `digest`。文本 diff 有长度限制，新增、删除和二进制文件需另行核对。`workspace_download(workspace_id,destination,digest)` 取回完整的当前文件快照，目标必须是全新目录。只还原文件内容，不还原可执行位、空目录或 Git 历史。重新对照本地基线，发现本地也有变化时手工合并；不能把快照当成完整仓库覆盖原目录。
5. 本机验收后才调用 `workspace_cleanup(workspace_id,confirm=true,digest=...)`。摘要不符要重新复核。没有同步过的目录也先取 diff 中的摘要。超额、权限异常或含不支持的文件时需要人工处理，不能自动放宽保护或强删。

工作区归创建它的 Key 所有。换一把同样带 `agy` 权限的 Key 也会收到 `404 workspace_not_found`。轮换凭据前先完成下载和回收。

不超过 2 MiB 且最多 256 个文件的小包走 `/sync`，其他清单走 `/sync/init`、`chunk`、`commit`。分块失败时客户端会尝试调用 `/sync/abort`，没有单独的 MCP 中止工具。重新同步会清除该工作区的旧暂存，不支持断点续传。异常退出时先核对 `synced` 和暂存目录，不要直接重试。

客户端按 1 MiB 分块，网关单块上限 2 MiB，原 4 MiB JSON 请求限制不变。下载按分页清单逐块取回，校验每个文件和整个快照。下载会话闲置 300 秒或网关重启后失效。超过 64 KiB 的文件不展开文本差异。多页差异要逐页检查同一摘要。

网关锁只协调网关请求，不能暂停 `ocremote` 的写入。任务及其子进程停止写入后再做 diff、下载和回收。摘要能发现部分并发修改，但不能保证整棵目录来自同一时刻。若状态无法确认，保留目录，不执行清理。

首次同步用 `rename` 发布暂存目录，文件、清单和元数据没有执行 `fsync`，不保证断电后完整保留。异常退出后先停止派发，核对任务登记、清单和实际文件，保留异常目录供人工恢复。不要把远端工作区作为唯一副本。

[AGY 服务资源模板](../deploy/agy-mcp-remote.service.d/20-budget.conf) 限制 AGY 服务及所有子进程合计使用 16 个物理核、32 个硬件线程，内存高水位 24 GiB、硬上限 32 GiB，单文件上限 10 GiB。`TasksMax=512` 按进程和线程计数，不是作业并发数。`AllowedCPUs=80-95 176-191` 对应示例主机上 16 对 SMT 线程，`CPUQuota=3200%` 限制总 CPU 时间，不独占这些核。换机器或调整 SMT 后须按 `lscpu -p=CPU,CORE,SOCKET` 重新核对配对。

10 GiB 是网关对单个工作树的逻辑容量限制，私有基线另占最多 10 GiB，暂存和文件系统开销另计。ext4 尚未启用项目硬配额，远端进程仍可能直接写出超额文件。超限时保留现场，先处理超额产物再重新复核，不能自动删除。

## 本机主动回源

网关和回源服务的项目必须相同。仅支持按规范化绝对路径生成的容器别名：`opencode_project_` 加 `sha256("path:" + 路径)` 的前 16 位十六进制字符。先核对历史记录，不能用远端工作区路径代替本机项目。项目标签不等于秘密分级，含私人资料的项目需要单独审阅后才能开放。

1. 网关设 `MEMORY_RELAY_TAG` 并保持单 worker。非空时 `/v1/memory/mcp` 不再走原来的直连代理。空值保留旧代理语义，并不意味着上游只读。先验证回源模式，再分发 `memory` Key。
2. 本机 [k11s-memory-relay.service](../deploy/k11s-memory-relay.service) 是用户级 unit 模板，先按仓库位置调整 `ExecStart`。配置文件 `~/.config/opencode/k11s-relay.conf` 指定 `K11S_BASE_URL`（HTTPS，仅回环允许 HTTP）、`K11S_RELAY_TAG`、`K11S_RELAY_PROJECT_PATH` 和 `K11S_RELAY_POLL_WAIT=5`。脚本默认等待 25 秒，建议改成 5 秒，短于网关的 10 秒在线宽限，避免连续读取时误报离线。重启回源后，旧长轮询可能仍占一个等待位置，超时后只重试读请求。`K11S_RELAY_KEY_FILE` 由 unit 指向独立凭据文件，权限 0600。不要把凭据放进配置或命令行。
3. 本机进程主动长轮询 `/v1/memory/relay/next`，只把允许的参数交给本机 `127.0.0.1:4748/mcp`，再把筛选结果交给 `/v1/memory/relay/reply`。不开放新的本机入站端口。网关内存队列不落盘，重启后由读请求发起方按需重试，绝不重放写操作。
4. 远端运行 K11S 时设置 `K11S_SURFACE=remote`、`K11S_BASE_URL=http://127.0.0.1:8787`、专用 `K11S_API_KEY_FILE`。默认别名 `xiaobo2010`。其他项目用 `K11S_MEMORY_PROJECT_ALIASES` 配置别名到 `MEMORY_RELAY_TAG` 的 JSON 映射，查询时明确传入 `project`。`memory_profile` 是本机用户全局画像，不是项目画像。仅返回偏好、模式和工作流，合计最多 16 KiB。搜索和列表单条正文 4 KiB、结果 64 KiB。两端按规则脱敏，不能保证识别正文里所有隐私。
5. 需要自动捕获时，先核对 [agy_capture.py](../mcp/k11s-mcp/agy_capture.py) 的 `LOCAL_PROJECT` 和 `BRIDGE_URL`，再在本机调度入口设置 `K11S_AGY_CAPTURE=1`。客户端观察到带有任务标识的明确终态时，在本机经 `memory_store` 写入状态、耗时等摘要，不保存原始指令、输出或会话。账本 `~/.local/state/k11s-mcp/agy_capture_ledger.json` 按任务摘要去重。提交失败或回执不明只记失败，不自动重放。异步任务必须等到终态；客户端不再查询就没有终态事件。没有给远端通用写入权，也不据此修改用户画像。

## 验收与回滚

- 离线：`python -m pytest -q tests/test_agy_node_e2e.py` 使用临时库、本机随机回环端口和模拟上游，覆盖文件往返、跨进程记忆列表和有状态 SSE。无需登录或真实凭据。
- 部署前先做独立实例验证。`/healthz` 只说明网关在线。用 `memory` 权限查 `/v1/memory/status` 的 `relay.online`、`pending`、`inflight`、`counts`，并验证一个已知项目的只读结果。仅有 `memory_relay` 权限时查状态会返回 403。中继不在线应明确报错；禁用回源时不能把旧代理状态当成中继状态。监控服务重启次数、内存与剩余空间，不记录正文或请求头。
- 回滚先停止派发，保存未验收工作区，停本机回源并撤销专用 Key，特别是 `memory`。再恢复旧配置、服务文件和代码。不可在 Key 仍有效时切回未经只读限制的代理。保留本机记忆服务、数据和未收回的工作区。
