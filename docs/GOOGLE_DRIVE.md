# Google Drive 接入准备

[返回项目首页](../README.md) · [AGY 工作区与记忆回源](AGY_REMOTE.md)

这份文档记录 K11S Files 通过 OCI-ARM 访问 Google Drive 的网关实现、当前部署状态和待完成事项。当前只完成代码、rclone 设施、本机回环服务和出口路由，尚未申请 Google OAuth 凭据，也没有开放公网入口。

## 路线

```text
本机 / xiaoboserver / 其他节点
        │  HTTPS + Bearer（待接入反代）
        ▼
OCI-ARM  k11s-drive-gateway :8788（仅回环）
        │  rclone + drive.file scope
        ▼
Google Drive（Google One 账号的轻量共享空间）
```

xiaoboserver 的 mihomo 把 Google 相关域名交给 `GOOGLE` 组，顺序为 `SELF-HK-Reality`、`SELF-LA-Reality`、`SELF-LA-HY2`，`ZGO` 组保留给 opencode.ai 等其他规则。OCI-ARM 保持春川出口，mihomo 中新增的 Google 规则指向 `DIRECT`。两台机器的变更都已做配置测试和热加载，备份位于各自 `/etc/mihomo/config.yaml.bak-20261224-*-pre-google-*`。

## 服务

代码在 `services/drive_gateway.py`，只使用 Python 标准库和系统 `rclone`。服务默认只监听 `127.0.0.1:8788`，不直接暴露公网。写入的路径限制在 `K11S_DRIVE_REMOTE_ROOT` 下，拒绝绝对路径、空目录段和 `..`。上传先落本地暂存，再执行 `rclone copyto`；删除使用 `--drive-use-trash=true`，文件进入 Google Drive 回收站。默认单文件上限 256 MiB，可通过 `K11S_DRIVE_MAX_FILE_BYTES` 调整。

| 接口 | 鉴权 | 说明 |
|---|---|---|
| `GET /healthz` | 否 | 存活检查，返回 `configured` 状态 |
| `GET /readyz` | 否 | 已配置 rclone 和访问令牌时返回 200，否则返回 503 |
| `GET /v1/status` | Bearer | 返回配置状态、单文件上限和 rclone 超时 |
| `GET /v1/list?path=<dir>` | Bearer | 列出目录，默认不递归；根目录不存在时返回空列表 |
| `GET /v1/file?path=<file>` | Bearer | 下载文件，返回文件内容和 Content-Length |
| `PUT /v1/file?path=<file>` | Bearer | 上传文件，必须带 Content-Length |
| `DELETE /v1/file?path=<file>&confirm=true` | Bearer | 移入 Google Drive 回收站 |

令牌文件路径由 `K11S_DRIVE_TOKEN_FILE` 指定，内容为一行随机密钥。客户端请求使用 `Authorization: Bearer <token>`。`/v1/status` 不返回令牌或 rclone 配置内容。

## OCI-ARM 设施

2026-12-24 已在 OCI-ARM 完成：

- 安装 Ubuntu 仓库的 `rclone v1.60.1`，路径 `/usr/bin/rclone`。
- 创建系统用户 `k11s-drive`，家目录 `/var/lib/k11s-drive`，登录 shell 为 `nologin`。
- 创建 `/etc/k11s-drive`（`root:k11s-drive 0750`）、`/var/lib/k11s-drive/staging`（`k11s-drive:k11s-drive 0700`）和 `/opt/k11s-drive-gateway`。
- 安装 systemd 单元 `k11s-drive-gateway.service`，已启用并监听回环 `127.0.0.1:8788`。
- 写入非敏感配置 `/etc/k11s-drive/gateway.env`。`/etc/k11s-drive/rclone.conf` 和 `/etc/k11s-drive/token` 尚未创建，所以当前 `/healthz` 为 `configured:false`，`/readyz` 返回 503。

仓库提供可复制模板：[gateway.env.example](../deploy/k11s-drive-gateway/gateway.env.example)、[rclone.conf.example](../deploy/k11s-drive-gateway/rclone.conf.example)、[k11s-drive-gateway.service](../deploy/k11s-drive-gateway/k11s-drive-gateway.service) 和 [nginx.drive.conf.example](../deploy/k11s-drive-gateway/nginx.drive.conf.example)。nginx 模板只是反代示例，未安装，也没有修改 DNS 或证书。

## 申请 Google Drive 授权（需要本人操作）

1. 在 Google Cloud Console 创建或选择项目，启用 Google Drive API，配置 OAuth 同意屏幕。需要能使用 Google Drive 的个人账号，并确认学生权益与账号实际状态。
2. 创建 OAuth 客户端。建议使用 `drive.file` 权限，它只允许 rclone 访问由该应用创建或打开的文件。文件归属于创建它的 client_id，换 client_id 后旧文件可能不可见。
3. 在可打开浏览器的受信任机器上执行 `rclone config`，创建名为 `gdrive` 的 remote，选择 Google Drive，并按提示完成授权。不要把 client_secret 或 token 写进仓库、聊天或命令历史。
4. 只把生成的 `[gdrive]` 配置放到 OCI-ARM 的 `/etc/k11s-drive/rclone.conf`，属主 `k11s-drive:k11s-drive`，权限 `0600`。然后执行：

```bash
sudo -u k11s-drive rclone --config /etc/k11s-drive/rclone.conf lsd gdrive:
```

5. 生成访问令牌并安装到 `/etc/k11s-drive/token`，属主 `k11s-drive:k11s-drive`，权限 `0600`。令牌只放在该文件，不要复用 OAuth 凭据。
6. 重启 `k11s-drive-gateway.service`，核对：

```bash
curl -sS http://127.0.0.1:8788/healthz
curl -sS http://127.0.0.1:8788/readyz
```

OAuth 同意屏幕处于 Testing 状态时，刷新令牌可能按 Google 规则短期过期；长期定时任务运行前需要确认发布状态、验证要求和学生权益有效期。Google Drive 回收站默认保留 30 天，期间仍占空间；rclone 清理旧快照后实际占用不会立刻下降。

## 公网入口与 K11S Files 对接

服务只绑定回环。要让其他节点访问，需要先确定独立域名、TLS 证书和访问范围，再把 `nginx.drive.conf.example` 转成 OCI-ARM 实际站点配置，并在 K11S Files 中配置网关地址和令牌文件。当前既没有创建 DNS 记录，也没有把 nginx 模板放进宝塔站点目录，不能从其他机器调用。

后续 K11S Files 的同步层可以把 Google Drive 作为轻量共享后端，把 Restic 作为定时增量同步层。Restic 使用远程 rclone 后端时需要在源节点可 SSH 到 OCI-ARM，并解决 OCI-ARM 上 `k11s-drive` 配置的读取权限；目前只完成了 Drive 网关，Restic 定时任务和 K11S Files 主模块尚未接入。

## 验证与回滚

单元测试：

```bash
.venv/bin/python -B -m pytest -q tests/test_drive_gateway.py
```

2026-12-24 结果：`15 passed`。OCI-ARM 用真实 rclone 本地后端启动临时网关，完成上传、列表、下载校验和删除；临时目录及进程已清理。生产服务当前只监听回环，未配置 OAuth，未访问 Google Drive。

回滚网关：`sudo systemctl disable --now k11s-drive-gateway`，删除 `/etc/systemd/system/k11s-drive-gateway.service` 和 `/opt/k11s-drive-gateway`，按需保留 `/etc/k11s-drive` 中的凭据。回滚 mihomo：恢复对应 `/etc/mihomo/config.yaml.bak-20261224-*-pre-google-*` 备份，执行配置测试后热加载或重启服务。
