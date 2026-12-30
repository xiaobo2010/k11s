# Google Drive 接入准备

[返回项目首页](../README.md) · [AGY 工作区与记忆回源](AGY_REMOTE.md)

这份文档记录 K11S Files 通过 OCI-ARM 访问 Google Drive 的网关实现、当前部署状态和待完成事项。当前只完成代码、rclone 设施、本机回环服务和出口路由，尚未申请 Google OAuth 凭据，也没有开放公网入口。

## 路线

```text
本机 / xiaoboserver / 其他节点
        │  HTTPS + Bearer（待接入反代）
        ▼
OCI-ARM  k11s-drive-gateway :8788（仅回环）
        │  rclone + drive 全量 scope（默认根 gdrive:）
        ▼
Google Drive（Google One 账号的云端硬盘，全部文件）
```

xiaoboserver 的 mihomo 把 Google 相关域名交给 `GOOGLE` 组，顺序为 `SELF-HK-Reality`、`SELF-LA-Reality`、`SELF-LA-HY2`，`ZGO` 组保留给 opencode.ai 等其他规则。OCI-ARM 保持春川出口，mihomo 中新增的 Google 规则指向 `DIRECT`。两台机器的变更都已做配置测试和热加载，备份位于各自 `/etc/mihomo/config.yaml.bak-20261224-*-pre-google-*`。

## 服务

代码在 `services/drive_gateway.py`，只使用 Python 标准库和系统 `rclone`。服务默认只监听 `127.0.0.1:8788`，不直接暴露公网。按 2026-12-28 调整，OAuth scope 使用完整 `drive`，`K11S_DRIVE_REMOTE_ROOT` 默认 `gdrive:`，可访问账号下整个 Google 云端硬盘；写入路径仍拒绝绝对路径、空目录段和 `..`。上传先落本地暂存，再执行 `rclone copyto`；删除使用 `--drive-use-trash=true`，文件进入 Google Drive 回收站。默认单文件上限 256 MiB，可通过 `K11S_DRIVE_MAX_FILE_BYTES` 调整。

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
- 写入非敏感配置 `/etc/k11s-drive/gateway.env`。
- 2026-12-28 调整：按用户要求改为完整 `drive` scope + `K11S_DRIVE_REMOTE_ROOT=gdrive:`（整个 My Drive 对网关开放；服务仍仅回环 + Bearer）。已更新 OCI-ARM 的 `/opt/k11s-drive-gateway/drive_gateway.py`（sha256 `151cd7b0…`）与 `/etc/k11s-drive/gateway.env` 并重启，备份 `/var/backups/k11s-drive-gateway-20261228/`。本地单测 `tests/test_drive_gateway.py` 16 passed。
- 2026-12-28 晚完成 OAuth：用户自建 Desktop app OAuth 客户端（Testing，scope `drive`），PKCE 授权换取 refresh token；已安装 `/etc/k11s-drive/rclone.conf`（`k11s-drive:k11s-drive 0600`）与 `/etc/k11s-drive/token`（`root:k11s-drive 0640`，本机副本 `~/.config/opencode/credentials/k11s-drive-token`）。重启后 `healthz` 返回 `configured:true`、`/readyz` 200，`rclone lsd gdrive:` 与 `GET /v1/list` 均列出根目录（Colab Notebooks、3 个同名 MCServer 目录）。
- 2026-12-28 同日起 oci-arm 的 restic 备份也走这份 Drive 授权（root 侧副本 `/root/.config/rclone/rclone.conf` 0600），仓库 `rclone:gdrive:restic-repo-oci`，替代原 `sftp:xiaoboserver-v6` 异地备份。
- 2026-12-29 本机 piscese2 与 xiaoboserver 的关键数据也走 oci-arm 中转到 Drive（oci-arm 不留数据）：源机 tar 流经直连 SSH（`ip rule pref 800 ... lookup main`，绕过代理）推到 `/srv/restic-relay/<host>`，oci-arm 用本地 restic + `/usr/local/bin/rclone` 上传 `rclone:gdrive:restic-repos/<host>`，成功后立即删除暂存。本机快照 `3fcbad77`（12.78 GiB 原始 / 7.15 GiB 存储），xiaoboserver 快照 `293110da`（2.84 GiB 原始 / 1.65 GiB 存储）；原始总量 15.6 GiB，压缩后共 8.8 GiB。强制命令 key 只允许 `tar-receive`，无法当普通 shell 用。

仓库提供可复制模板：[gateway.env.example](../deploy/k11s-drive-gateway/gateway.env.example)、[rclone.conf.example](../deploy/k11s-drive-gateway/rclone.conf.example)、[k11s-drive-gateway.service](../deploy/k11s-drive-gateway/k11s-drive-gateway.service) 和 [nginx.drive.conf.example](../deploy/k11s-drive-gateway/nginx.drive.conf.example)。nginx 模板只是反代示例，未安装，也没有修改 DNS 或证书。

## 申请 Google Drive 授权（需要本人操作）

1. 在 Google Cloud Console 创建或选择项目，启用 Google Drive API，配置 OAuth 同意屏幕。需要能使用 Google Drive 的个人账号，并确认学生权益与账号实际状态。创建项目、启用 Drive API 和 OAuth 客户端都不需要 Cloud Billing 账号（个人使用在 Drive API 免费配额内）；只有 Gemini API 开发者额度才需要绑 Cloud Billing。
2. 创建 OAuth 客户端（Desktop app）。按用户要求使用完整 `drive` scope（`https://www.googleapis.com/auth/drive`），rclone 可读写账号下全部云端硬盘文件，不再局限于本应用创建的文件；权限只在 OCI-ARM 的 `rclone.conf` 与 token 中保存，必须严格 0600。
3. 在可打开浏览器的受信任机器上执行 `rclone config`，创建名为 `gdrive` 的 remote，选择 Google Drive，按提示填自己的 client_id/client_secret、scope 选 `drive` 并完成授权（rclone 共享 client_id 将在 2026 年退役，不要依赖）。不要把 client_secret 或 token 写进仓库、聊天或命令历史。
4. 只把生成的 `[gdrive]` 配置放到 OCI-ARM 的 `/etc/k11s-drive/rclone.conf`，属主 `k11s-drive:k11s-drive`，权限 `0600`。然后执行：

```bash
sudo -u k11s-drive rclone --config /etc/k11s-drive/rclone.conf lsd gdrive:
```

5. 生成访问令牌并安装到 `/etc/k11s-drive/token`，属主 `k11s-drive:k11s-drive`，权限 `0600`。令牌只放在该文件，不要复用 OAuth 凭据。（2026-12-28 实际为 `root:k11s-drive 0640`，服务用户可读。）
6. 重启 `k11s-drive-gateway.service`，核对：

```bash
curl -sS http://127.0.0.1:8788/healthz
curl -sS http://127.0.0.1:8788/readyz
```

OAuth 同意屏幕处于 Testing 状态时，刷新令牌按 Google 规则 7 天后过期；`drive` 属于受限 scope，发布到 Production 可能需要 Google 应用验证（本人测试阶段可在未验证警告下继续授权，但需要按需重新授权）。长期定时任务运行前需要确认发布/验证状态和账号权益有效期。Google Drive 回收站默认保留 30 天，期间仍占空间；rclone 清理旧快照后实际占用不会立刻下降。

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
