(() => {
  "use strict";

  const PAGE_SIZE = 20;

  const state = {
    me: null,
    overview: null,
    selfKeys: [],
    jobs: { items: [], total: 0, limit: PAGE_SIZE, offset: 0 },
    adminUsers: [],
    adminKeys: [],
    adminJobs: { items: [], total: 0, limit: PAGE_SIZE, offset: 0 },
    adminStatus: null,
    containersDisabled: false,
    containers: { items: [], total: 0, limit: PAGE_SIZE, offset: 0 },
    adminContainers: { items: [], total: 0, limit: PAGE_SIZE, offset: 0 },
    adminAudit: { items: [], total: 0, limit: PAGE_SIZE, offset: 0 },
    adminImages: [],
    logsModal: { containerId: "", containerName: "", tail: 200 },
    activeTab: "overview",
  };

  function $(id) {
    return document.getElementById(id);
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtBytes(bytes) {
    const n = Number(bytes || 0);
    if (!Number.isFinite(n) || n <= 0) return "0 B";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let idx = 0;
    let v = n;
    while (v >= 1024 && idx < units.length - 1) {
      v /= 1024;
      idx += 1;
    }
    return `${v >= 10 || idx === 0 ? v.toFixed(0) : v.toFixed(1)} ${units[idx]}`;
  }

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "不限";
    const s = Number(sec);
    if (!Number.isFinite(s)) return "-";
    if (s < 60) return `${s} 秒`;
    if (s < 3600) return `${s} 秒 (${(s / 60).toFixed(1)} 分钟)`;
    return `${s} 秒 (${(s / 3600).toFixed(2)} 小时)`;
  }

  function fmtTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString("zh-CN", { hour12: false });
  }

  function toast(message, kind = "info") {
    const area = $("toast-area");
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = message;
    area.appendChild(el);
    let timer;
    const dismiss = () => { timer = window.setTimeout(() => el.remove(), kind === "error" ? 9000 : 4000); };
    el.addEventListener("mouseenter", () => clearTimeout(timer));
    el.addEventListener("mouseleave", dismiss);
    dismiss();
  }

  let pending = 0;
  let slowTimer;
  async function apiFetch(url, options = {}) {
    const status = $("sync-status");
    if (++pending === 1) {
      status.textContent = "正在加载…";
      status.classList.add("busy");
      slowTimer = setTimeout(() => { status.textContent = "响应较慢，请稍候…"; }, 15000);
    }
    const controller = new AbortController();
    const timeout = options.method ? null : setTimeout(() => controller.abort(), 60000);
    try {
      return await request(url, { ...options, signal: controller.signal });
    } catch (err) {
      if (err.name === "AbortError") throw new Error("请求超时，请刷新重试。");
      if (err instanceof TypeError) throw new Error("连接失败，请检查网络后重试。");
      throw err;
    } finally {
      clearTimeout(timeout);
      if (--pending === 0) {
        clearTimeout(slowTimer);
        status.classList.remove("busy");
        status.textContent = "";
      }
    }
  }

  async function request(url, options) {
    const resp = await fetch(url, {
      credentials: "same-origin",
      ...options,
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });
    const contentType = resp.headers.get("content-type") || "";
    const payload = contentType.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const msg =
        payload && typeof payload === "object" && payload.error && payload.error.message
          ? payload.error.message
          : `请求失败 (HTTP ${resp.status})`;
      const code =
        payload && typeof payload === "object" && payload.error && payload.error.code
          ? payload.error.code
          : `http_${resp.status}`;
      const err = new Error(msg);
      err.status = resp.status;
      err.code = code;
      throw err;
    }
    return payload;
  }

  async function copyText(text, btn) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      if (btn) {
        const prev = btn.textContent;
        btn.textContent = "已复制";
        window.setTimeout(() => {
          btn.textContent = prev;
        }, 1600);
      }
      toast("已复制到剪贴板", "ok");
    } catch {
      toast("复制失败，请手动选中复制", "error");
    }
  }

  let modalTrigger;
  function openModal(id) {
    const modal = $(id);
    if (!modal.classList.contains("hidden")) return;
    modalTrigger = document.activeElement;
    for (const area of document.querySelectorAll("aside, header, main, .skip")) area.inert = true;
    modal.classList.remove("hidden");
    modal.querySelector(".modal-card").scrollTop = 0;
    modal.querySelector("button[data-close-modal]").focus();
  }

  function closeModal(id) {
    $(id).classList.add("hidden");
    for (const area of document.querySelectorAll("aside, header, main, .skip")) area.inert = false;
    if (modalTrigger?.isConnected) modalTrigger.focus();
    else $("page-title").focus();
  }

  function setNavigation(visible) {
    $("navigation").classList.toggle("hidden", !visible);
    if (!visible) {
      $("page-title").textContent = "控制台";
      $("dismiss-admin-secret").click();
      $("dismiss-self-secret").click();
      const modal = document.querySelector(".modal:not(.hidden)");
      if (modal) closeModal(modal.id);
    } else if (state.activeTab === "admin" && !state.me.user.is_admin) {
      switchTab("overview");
    } else {
      $("page-title").textContent = document.querySelector(".tab-btn.active").textContent;
    }
  }

  function setAuthGate(visible, title, desc) {
    const gate = $("auth-gate");
    const bindGate = $("binding-gate");
    const shell = $("app-shell");
    if (visible) {
      setNavigation(false);
      gate.classList.remove("hidden");
      bindGate.classList.add("hidden");
      shell.classList.add("hidden");
      $("user-badge").classList.add("hidden");
      $("logout-link").classList.add("hidden");
      $("refresh-all-btn").classList.add("hidden");
      if (title) $("auth-gate-title").textContent = title;
      if (desc) $("auth-gate-desc").textContent = desc;
    } else {
      gate.classList.add("hidden");
      $("user-badge").classList.remove("hidden");
      $("logout-link").classList.remove("hidden");
      $("refresh-all-btn").classList.remove("hidden");
    }
  }

  function setBindingGate(visible) {
    const bindGate = $("binding-gate");
    const shell = $("app-shell");
    setNavigation(!visible);
    if (visible) {
      bindGate.classList.remove("hidden");
      shell.classList.add("hidden");
      $("bind-error-box").classList.add("hidden");
      $("bind-error-box").textContent = "";
    } else {
      bindGate.classList.add("hidden");
      shell.classList.remove("hidden");
    }
  }

  function statusBadge(status) {
    const map = {
      succeeded: "badge-ok",
      running: "badge-accent",
      queued: "badge-warn",
      failed: "badge-danger",
      canceled: "badge",
      timed_out: "badge-danger",
    };
    return `<span class="badge ${map[status] || "badge"}">${esc(status)}</span>`;
  }

  function keyStatusBadge(k) {
    if (k.revoked_at) return '<span class="badge badge-danger">已吊销</span>';
    if (!k.enabled) return '<span class="badge badge-warn">已禁用</span>';
    return '<span class="badge badge-ok">启用中</span>';
  }

  function ownerLabel(k) {
    if (!k.owner_id) return '<span class="muted">未绑定</span>';
    const label = k.owner ? (k.owner.username || k.owner.name || k.owner.id) : k.owner_id;
    return `<span title="${esc(k.owner_id)}">${esc(label)}</span>`;
  }

  function scopeBadges(scopes) {
    return `<div class="scope-list">${(scopes || [])
      .map((s) => `<span class="badge ${s === "admin" ? "badge-accent" : ""}">${esc(s)}</span>`)
      .join("")}</div>`;
  }

  function renderHeader() {
    const me = state.me;
    if (!me) return;
    const u = me.user;
    $("user-display-name").textContent = u.name || u.username || u.id;
    $("user-email").textContent = u.email || u.username || u.id;
    const rolePill = $("user-role-pill");
    rolePill.textContent = u.is_admin ? "管理员" : "普通用户";
    rolePill.className = `badge ${u.is_admin ? "badge-accent" : "badge-ok"}`;

    $("logout-link").setAttribute("href", me.logout_url || "/outpost.goauthentik.io/sign_out");
    $("admin-tab-btn").classList.toggle("hidden", !u.is_admin);
  }

  function renderHostMetricsHtml(host) {
    const h = host || {};
    const cpu = h.cpu || {};
    const mem = h.memory || null;
    const load = h.load || null;
    const cpuPct =
      cpu.usage_percent !== null && cpu.usage_percent !== undefined ? Number(cpu.usage_percent) : null;
    const cpuPctText = cpuPct !== null ? `${cpuPct.toFixed(1)}%` : "首次采样中";
    const cpuBarPct = cpuPct !== null ? Math.min(100, Math.max(0, Math.round(cpuPct))) : 0;
    const loadText = load ? `${load.load_1} / ${load.load_5} / ${load.load_15}` : "-";
    const memPct = mem && mem.used_percent != null ? Number(mem.used_percent) : null;
    const memBarPct = memPct !== null ? Math.min(100, Math.max(0, Math.round(memPct))) : 0;

    return `
      <div class="stat-grid">
        <div class="stat-box">
          <div class="stat-label">CPU 使用率 (${esc(cpu.cores ?? "-")} 核)</div>
          <div class="stat-value">${esc(cpuPctText)}</div>
          <div class="progress-track"><div class="progress-fill ${cpuBarPct >= 85 ? "warn" : ""}" style="width:${cpuBarPct}%"></div></div>
        </div>
        <div class="stat-box">
          <div class="stat-label">内存使用率</div>
          <div class="stat-value">${memPct !== null ? `${esc(memPct.toFixed(1))}%` : "-"}</div>
          <div class="progress-track"><div class="progress-fill ${memBarPct >= 85 ? "warn" : ""}" style="width:${memBarPct}%"></div></div>
        </div>
      </div>
      <dl class="kv-list" style="margin-top:10px">
        <div class="kv-row"><dt>系统负载 (1m / 5m / 15m)</dt><dd class="mono">${esc(loadText)}</dd></div>
        <div class="kv-row"><dt>内存用量 (已用 / 可用 / 总量)</dt><dd>${
          mem ? `${esc(mem.used_mib)} / ${esc(mem.available_mib)} / ${esc(mem.total_mib)} MiB` : "暂不可用"
        }</dd></div>
      </dl>
    `;
  }

  function renderBackendsAndGpusHtml(backends, gpus) {
    const b = backends || {};
    const service = (name, info) => `<span>${name}<span class="badge ${info?.reachable ? "badge-ok" : ""}">${
      info?.reachable == null ? "状态未知" : info.reachable ? "在线" : "休眠或离线"
    }</span></span>`;
    const meter = (label, percent) => {
      if (percent == null || !Number.isFinite(percent)) return `<div>${label} · 暂无数据</div>`;
      const width = Math.max(0, Math.min(100, percent));
      return `<div><div class="gpu-head"><span class="muted small">${label}</span>${esc(percent)}%</div>
        <div class="progress-track"><div class="progress-fill ${width >= 85 ? "warn" : ""}" style="width:${width}%"></div></div></div>`;
    };
    const devices = (Array.isArray(gpus) ? gpus : []).map((g) => {
      const vram = g.memory_total_mib > 0 && g.memory_used_mib != null
        ? Math.round(100 * g.memory_used_mib / g.memory_total_mib) : null;
      return `<div class="device">
        <div><strong>${esc(g.name || "GPU")}</strong><div class="muted small">温度 ${g.temperature_c == null ? "—" : `${esc(g.temperature_c)} °C`}</div></div>
        ${meter("GPU 利用率", g.utilization_percent)}
        ${meter(`显存 ${esc(g.memory_used_mib ?? "—")} / ${esc(g.memory_total_mib ?? "—")} MiB`, vram)}
      </div>`;
    }).join("");
    return `<div class="services">${service("ComfyUI", b.comfyui)}${service("Ollama", b.ollama)}</div>
      ${devices || '<p class="muted small">未检测到 nvidia-smi 输出，请检查 GPU 和驱动状态。</p>'}`;
  }

  function renderOverview() {
    const me = state.me;
    const ov = state.overview;
    if (!me) return;

    $("admin-optional-bind-notice").classList.toggle(
      "hidden",
      !(me.user && me.user.is_admin && me.binding_required)
    );

    const u = me.user;
    const ovRole = $("ov-role-pill");
    ovRole.textContent = u.is_admin ? "管理员" : "普通用户";
    ovRole.className = `badge ${u.is_admin ? "badge-accent" : "badge-ok"}`;

    $("ov-user-dl").innerHTML = `
      <div class="kv-row"><dt>UID</dt><dd class="mono">${esc(u.id)}</dd></div>
      <div class="kv-row"><dt>用户名</dt><dd>${esc(u.username || "-")}</dd></div>
      <div class="kv-row"><dt>显示名</dt><dd>${esc(u.name || "-")}</dd></div>
      <div class="kv-row"><dt>邮箱</dt><dd>${esc(u.email || "-")}</dd></div>
      <div class="kv-row"><dt>所属组</dt><dd>${u.groups && u.groups.length ? esc(u.groups.join(", ")) : "-"}</dd></div>
      <div class="kv-row"><dt>首次登录</dt><dd>${esc(fmtTime(u.first_seen_at))}</dd></div>
      <div class="kv-row"><dt>最近活跃</dt><dd>${esc(fmtTime(u.last_seen_at))}</dd></div>
    `;

    const qs = me.quota_summary || {};
    $("ov-key-count").textContent = `启用中 ${qs.active_key_count ?? "—"} / 总计 ${qs.key_count ?? "—"}`;
    if (qs.gpu_seconds_used_total == null) {
      $("ov-quota-summary").textContent = "暂时无法获取配额。";
    } else {
      let pct = 0;
      if (qs.gpu_seconds_limit_total && qs.gpu_seconds_limit_total > 0) {
        pct = Math.min(100, Math.round(((qs.gpu_seconds_used_total || 0) / qs.gpu_seconds_limit_total) * 100));
      }
      const quotaLimitLabel = qs.has_unlimited_key
        ? "包含不限配额 Key"
        : fmtDuration(qs.gpu_seconds_limit_total ?? 0);
      const quotaRemLabel = qs.has_unlimited_key ? "不限" : fmtDuration(qs.gpu_seconds_remaining_total ?? 0);
      $("ov-quota-summary").innerHTML = `
        <div class="stat-grid">
          <div class="stat-box">
            <div class="stat-label">本周期已用</div>
            <div class="stat-value">${esc(qs.gpu_seconds_used_total ?? 0)} s</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">有效配额上限</div>
            <div class="stat-value">${esc(qs.has_unlimited_key ? "不限" : `${qs.gpu_seconds_limit_total ?? 0} s`)}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">剩余可用</div>
            <div class="stat-value">${esc(qs.has_unlimited_key ? "不限" : `${qs.gpu_seconds_remaining_total ?? 0} s`)}</div>
          </div>
        </div>
        ${
          qs.has_unlimited_key
            ? '<p class="muted small">名下包含无上限配额的 API Key。</p>'
            : `<div class="progress-track"><div class="progress-fill ${pct >= 85 ? "warn" : ""}" style="width: ${pct}%"></div></div>
               <div class="muted small">已用 ${esc(pct)}%（上限 ${esc(quotaLimitLabel)}，剩余 ${esc(quotaRemLabel)}）</div>`
        }
      `;

    }

    const qr = (ov && ov.quota_reset) || me.quota_reset || {};
    const pendingBadge = $("ov-reset-pending");
    if (qr.interval_days == null) {
      pendingBadge.textContent = "暂无数据";
      pendingBadge.className = "badge";
    } else if (qr.interval_days <= 0) {
      pendingBadge.textContent = "已禁用";
      pendingBadge.className = "badge";
    } else if (qr.pending) {
      pendingBadge.textContent = "等待空闲重置";
      pendingBadge.className = "badge badge-warn";
    } else {
      pendingBadge.textContent = `每 ${qr.interval_days} 天自动重置`;
      pendingBadge.className = "badge badge-ok";
    }
    $("ov-reset-dl").innerHTML = `
      <div class="kv-row"><dt>上次重置</dt><dd>${esc(fmtTime(qr.last_quota_reset_at))}</dd></div>
      <div class="kv-row"><dt>下次重置</dt><dd>${esc(fmtTime(qr.next_quota_reset_at))}</dd></div>
      <div class="kv-row"><dt>重置周期</dt><dd>${qr.interval_days > 0 ? `${esc(qr.interval_days)} 天` : "已禁用"}</dd></div>
      <div class="kv-row"><dt>挂起等待空闲</dt><dd>${qr.pending ? "是" : "否"}</dd></div>
    `;

    if (!ov) return;

    const arb = ov.arbiter || {};
    const arbPill = $("ov-arbiter-pill");
    arbPill.textContent = arb.busy == null ? "状态未知" : arb.busy ? "GPU 占用中" : "GPU 空闲";
    arbPill.className = arb.busy == null ? "badge" : `badge ${arb.busy ? "badge-warn" : "badge-ok"}`;

    const lease = arb.current_lease;
    $("ov-arbiter-body").innerHTML = `
      <div class="stat-grid">
        <div class="stat-box">
          <div class="stat-label">仲裁等待数</div>
          <div class="stat-value">${esc(arb.waiting_count ?? "—")}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">后台任务队列</div>
          <div class="stat-value">${esc(ov.job_queue_size ?? "—")}</div>
        </div>
      </div>
      <div class="gpu-item">
        <div class="gpu-head">
          <span>当前租约</span>
          <span>${lease ? esc(lease.kind || "active") : "无"}</span>
        </div>
        <div class="muted small">
          ${
            lease
              ? `开始于 ${esc(fmtTime(lease.started_at))} · 已运行 ${esc(lease.elapsed_seconds)} s${
                  lease.job_id ? ` · 任务 ${esc(lease.job_id)}` : ""
                }`
              : "当前没有任务或推理请求持有 GPU。"
          }
        </div>
      </div>
    `;

    const host = ov.host || {};
    const uptimeSec = host.uptime_seconds;
    $("ov-host-uptime").textContent =
      uptimeSec !== null && uptimeSec !== undefined
        ? `运行时长 ${(Number(uptimeSec) / 3600).toFixed(1)} h`
        : "运行时长 -";

    $("ov-host-body").innerHTML = renderHostMetricsHtml(host);
    $("ov-backends-body").innerHTML = renderBackendsAndGpusHtml(ov.backends, ov.gpus);
  }

  function renderSelfKeys() {
    const me = state.me;
    if (me && me.self_service_defaults) {
      const d = me.self_service_defaults;
      $("self-defaults-hint").textContent =
        `默认配额 ${d.gpu_seconds_limit}s · 单次 ${d.max_call_seconds}s · 排队 ${d.max_queue_wait_seconds}s · 上传 ${fmtBytes(d.max_upload_bytes)}`;
    }

    const keys = state.selfKeys || [];
    const container = $("self-keys-container");
    if (!keys.length) {
      container.innerHTML = '<p class="muted">暂无绑定到当前账号的 API Key，可在上方创建一个。</p>';
      renderJobsKeyFilter();
      populateContainerKeySelect();
      return;
    }

    const rows = keys
      .map((k) => {
        const rem = k.gpu_seconds_remaining === null ? "不限" : `${k.gpu_seconds_remaining} s`;
        const lim = k.gpu_seconds_limit === null ? "不限" : `${k.gpu_seconds_limit} s`;
        const trUsed = k.traffic_bytes_used == null ? "0 B" : fmtBytes(k.traffic_bytes_used);
        const trLim = k.traffic_bytes_limit == null ? "不限" : fmtBytes((k.traffic_bytes_limit || 0) + (k.traffic_bytes_bonus || 0));
        const trRem = k.traffic_bytes_remaining == null ? "不限" : fmtBytes(k.traffic_bytes_remaining);
        const disabledAttr = k.revoked_at ? "disabled" : "";
        return `
          <tr>
            <td>
              <strong>${esc(k.name)}</strong>
              <div class="mono muted">${esc(k.id)}</div>
            </td>
            <td class="mono">gpuk_${esc(k.key_prefix)}_***</td>
            <td>${scopeBadges(k.scopes)}</td>
            <td>
              <div>已用 ${esc(k.gpu_seconds_used)} s / 上限 ${esc(lim)}</div>
              <div class="muted small">剩余 ${esc(rem)}</div>
              <div class="muted small">流量 ${esc(trUsed)} / ${esc(trLim)}（剩余 ${esc(trRem)}）</div>
            </td>
            <td class="small">
              <div>单次 ${esc(k.max_call_seconds)} s</div>
              <div class="muted">上传 ${esc(fmtBytes(k.max_upload_bytes))}</div>
            </td>
            <td>
              ${keyStatusBadge(k)}
              <div class="muted small">最近使用: ${esc(fmtTime(k.last_used_at))}</div>
            </td>
            <td>${ownerLabel(k)}</td>
            <td>
              <div class="row-actions">
                <button class="btn btn-secondary btn-sm" type="button" data-action="rename-self-key" data-key-id="${esc(k.id)}" ${disabledAttr}>重命名</button>
                <button class="btn btn-secondary btn-sm" type="button" data-action="toggle-self-key" data-key-id="${esc(k.id)}" data-enabled="${k.enabled ? "1" : "0"}" ${disabledAttr}>${k.enabled ? "禁用" : "启用"}</button>
                ${me.user.is_admin ? `<button class="btn btn-secondary btn-sm" type="button" data-action="admin-reset-usage" data-key-id="${esc(k.id)}">清零用量</button>` : ""}
                <button class="btn btn-danger btn-sm" type="button" data-action="revoke-self-key" data-key-id="${esc(k.id)}" ${disabledAttr}>吊销</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>名称 / ID</th>
            <th>前缀</th>
            <th>权限</th>
            <th>GPU 配额</th>
            <th>单次 / 上传上限</th>
            <th>状态 / 使用时间</th>
            <th>归属</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
    renderJobsKeyFilter();
    populateContainerKeySelect();
  }

  function containerStatusBadge(actual, desired) {
    const map = {
      running: "badge-ok",
      starting: "badge-warn",
      creating: "badge-warn",
      stopping: "badge-warn",
      destroying: "badge-warn",
      stopped: "badge",
      exited: "badge",
      failed: "badge-danger",
      missing: "badge-danger",
      destroyed: "badge-danger",
    };
    const desiredHtml =
      desired && desired !== actual
        ? `<div class="muted small">目标: ${esc(desired)}</div>`
        : "";
    return `<span class="badge ${map[actual] || "badge"}">${esc(actual)}</span>${desiredHtml}`;
  }

  function setContainersDisabledUi(disabled) {
    state.containersDisabled = Boolean(disabled);
    const userBanner = $("containers-disabled-banner");
    const userSec = $("user-containers-section");
    const admBanner = $("admin-containers-disabled-banner");
    const admSec = $("admin-containers-section");
    if (userBanner) userBanner.classList.toggle("hidden", !state.containersDisabled);
    if (userSec) userSec.classList.toggle("hidden", state.containersDisabled);
    if (admBanner) admBanner.classList.toggle("hidden", !state.containersDisabled);
    if (admSec) admSec.classList.toggle("hidden", state.containersDisabled);
  }

  function populateContainerKeySelect() {
    const sel = $("ct-key-id");
    const hint = $("ct-key-hint");
    const submitBtn = $("ct-create-submit-btn");
    if (!sel) return;
    const prev = sel.value;
    const eligible = (state.selfKeys || []).filter(
      (k) =>
        !k.revoked_at &&
        k.enabled &&
        ((k.scopes || []).includes("containers") || (k.scopes || []).includes("admin"))
    );
    if (!eligible.length) {
      sel.innerHTML = '<option value="">暂无具备 containers 权限的可用 Key</option>';
      if (hint) {
        hint.textContent = "当前名下没有已启用且包含 containers 或 admin 权限的 API Key，请联系管理员授权或新建。";
      }
      if (submitBtn) submitBtn.disabled = true;
      return;
    }
    sel.innerHTML = eligible
      .map(
        (k) =>
          `<option value="${esc(k.id)}">${esc(k.name)} (gpuk_${esc(k.key_prefix)}_***)</option>`
      )
      .join("");
    if (prev && eligible.some((k) => k.id === prev)) {
      sel.value = prev;
    }
    if (hint) {
      hint.textContent = "创建后处于已停止状态，需手动启动；如声明端口，请确认服务端已开启端口发布。";
    }
    if (submitBtn) submitBtn.disabled = false;
  }

  function parseCmdOrArgs(raw, label) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return [];
    if (trimmed.startsWith("[")) {
      let parsed;
      try {
        parsed = JSON.parse(trimmed);
      } catch {
        throw new Error(`${label} JSON 格式无效`);
      }
      if (!Array.isArray(parsed) || parsed.some((item) => typeof item !== "string")) {
        throw new Error(`${label} JSON 必须是字符串数组`);
      }
      return parsed;
    }
    return trimmed.split(/\s+/).filter(Boolean);
  }

  function parseEnvLines(raw) {
    const env = {};
    const lines = String(raw || "").split(/\r?\n/);
    for (const rawLine of lines) {
      if (!rawLine.trim()) continue;
      const eqIdx = rawLine.indexOf("=");
      if (eqIdx <= 0) {
        throw new Error("请按 KEY=VALUE 格式填写环境变量。");
      }
      const key = rawLine.slice(0, eqIdx).trim();
      const val = rawLine.slice(eqIdx + 1);
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) {
        throw new Error(`环境变量键名不合法：${key}`);
      }
      if (val.includes("\0")) {
        throw new Error(`环境变量 ${key} 的值包含非法字符`);
      }
      env[key] = val;
    }
    return env;
  }

  function parseVolumeLines(raw) {
    const volumes = [];
    const lines = String(raw || "").split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      const parts = line.split(":");
      if (parts.length !== 2 && parts.length !== 3) {
        throw new Error(`卷格式错误，需为 name:/mount/path[:ro]：${line}`);
      }
      const name = parts[0].trim();
      const mountPath = parts[1].trim();
      const mode = parts.length === 3 ? parts[2].trim().toLowerCase() : "rw";
      if (!name || !mountPath.startsWith("/")) {
        throw new Error(`卷名称不能为空且挂载路径必须为绝对路径：${line}`);
      }
      if (mode !== "ro" && mode !== "rw") {
        throw new Error(`卷权限仅支持 ro 或 rw：${line}`);
      }
      volumes.push({ name, mount_path: mountPath, read_only: mode === "ro" });
    }
    return volumes;
  }

  function parsePortsList(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return [];
    const tokens = trimmed.split(/[\s,]+/).filter(Boolean);
    const seen = new Set();
    const ports = [];
    for (const tok of tokens) {
      if (!/^\d+$/.test(tok)) {
        throw new Error(`端口号必须是整数：${tok}`);
      }
      const p = Number(tok);
      if (!Number.isInteger(p) || p < 1 || p > 65535) {
        throw new Error(`端口号范围需在 1..65535：${tok}`);
      }
      if (seen.has(p)) {
        throw new Error(`端口重复：${p}`);
      }
      seen.add(p);
      ports.push({ container_port: p, protocol: "tcp" });
    }
    if (ports.length > 5) {
      throw new Error("单容器最多声明 5 个端口");
    }
    return ports;
  }

  function formatOwnerDisplay(ownerId) {
    if (!ownerId) return "";
    const u = (state.adminUsers || []).find((item) => item.id === ownerId);
    return u ? u.username || u.name || u.id : ownerId;
  }

  function renderContainersTable(containerId, paginationId, data, isAdminScope) {
    const container = $(containerId);
    const pager = $(paginationId);
    if (!container || !pager) return;
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = '<p class="muted">没有匹配的容器。请检查状态筛选或创建容器。</p>';
      pager.innerHTML = "";
      return;
    }

    const rows = items
      .map((c) => {
        const isRunning = c.actual_state === "running";
        const isDestroyed = c.actual_state === "destroyed" || c.desired_state === "destroyed";
        const isTransitional = ["creating", "starting", "stopping", "destroying"].includes(c.actual_state);
        const gpuText =
          c.gpu_mode === "none"
            ? "none"
            : c.vram_budget_mib !== null && c.vram_budget_mib !== undefined
              ? `${c.gpu_mode} (${c.vram_budget_mib} MiB)`
              : c.gpu_mode;
        const portsSummary = (c.ports || []).length
          ? c.ports.map((p) => `${p.container_port}/${p.protocol || "tcp"}`).join(", ")
          : "无";
        const volsSummary = (c.volumes || []).length
          ? c.volumes.map((v) => `${v.name}:${v.mount_path}${v.read_only ? ":ro" : ""}`).join(", ")
          : "无";
        const ownerText = c.owner_id ? formatOwnerDisplay(c.owner_id) : "";

        const proxyLinks =
          isRunning && (c.assigned_ports || []).length
            ? c.assigned_ports
                .map((p) => {
                  const href = `/v1/sso/containers/${encodeURIComponent(c.id)}/proxy/${encodeURIComponent(p.container_port)}/`;
                  return `<a class="btn btn-secondary btn-sm" href="${href}" target="_blank" rel="noopener">打开 :${esc(p.container_port)}</a>`;
                })
                .join("")
            : "";

        const errHtml = c.last_error_code
          ? `<div class="ct-err-text">${esc(c.last_error_code)}${c.last_error_message ? `: ${esc(c.last_error_message)}` : ""}</div>`
          : "";
        const stopReasonHtml = c.last_stop_reason
          ? `<div class="muted small">上次停止原因: ${esc(c.last_stop_reason)}</div>`
          : "";

        return `
          <tr>
            <td>
              <strong>${esc(c.name)}</strong>
              <div class="mono muted">${esc(c.id)}</div>
              <div class="mono muted small">${esc(c.container_name)}</div>
            </td>
            <td class="small">
              <div class="mono">${esc(c.image)}</div>
              <div>${esc(c.cpu_cores)} 核 · ${esc(c.memory_mib)} MiB · GPU: ${esc(gpuText)}</div>
              <div class="muted">端口: ${esc(portsSummary)} · 卷: ${esc(volsSummary)}</div>
              <div class="muted">profile: ${esc(c.profile || "test")}${c.persistent ? " · persistent" : ""} · 空闲休眠: ${esc(c.auto_sleep_seconds)}s · 停止后销毁: ${esc(c.destroy_after_seconds)}s</div>
            </td>
            <td class="small">
              <div class="mono">${esc(c.key_id)}</div>
              ${ownerText ? `<div class="muted">用户: ${esc(ownerText)}</div>` : ""}
            </td>
            <td>
              ${containerStatusBadge(c.actual_state, c.desired_state)}
              ${errHtml}
              ${stopReasonHtml}
            </td>
            <td class="small">
              <div>创建: ${esc(fmtTime(c.created_at))}</div>
              <div class="muted">启动: ${esc(fmtTime(c.started_at))}</div>
              <div class="muted">停止: ${esc(fmtTime(c.stopped_at))}</div>
            </td>
            <td>
              <div class="row-actions">
                ${proxyLinks}
                ${
                  isRunning
                    ? `<button class="btn btn-secondary btn-sm" type="button" data-action="view-ct-logs" data-ct-id="${esc(c.id)}" data-ct-name="${esc(c.name)}">日志</button>
                       <button class="btn btn-secondary btn-sm" type="button" data-action="stop-ct" data-ct-id="${esc(c.id)}">停止</button>`
                    : !isDestroyed && !isTransitional
                      ? `<button class="btn btn-primary btn-sm" type="button" data-action="start-ct" data-ct-id="${esc(c.id)}">启动</button>`
                      : ""
                }
                ${
                  !isDestroyed
                    ? `<button class="btn btn-danger btn-sm" type="button" data-action="prompt-destroy-ct" data-ct-id="${esc(c.id)}" data-ct-name="${esc(c.name)}">销毁</button>`
                    : ""
                }
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>名称 / ID</th>
            <th>镜像与配置</th>
            <th>归属 Key / 用户</th>
            <th>状态 / 错误</th>
            <th>时间</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    const total = data.total || 0;
    const offset = data.offset || 0;
    const hasPrev = offset > 0;
    const hasNext = offset + items.length < total;
    const pagePrefix = isAdminScope ? "admin-containers" : "user-containers";

    pager.innerHTML = `
      <span>共 ${esc(total)} 条 · 当前显示 ${esc(offset + 1)}-${esc(offset + items.length)}</span>
      <div class="row-actions">
        <button class="btn btn-secondary btn-sm" type="button" data-action="${pagePrefix}-prev" ${hasPrev ? "" : "disabled"}>上一页</button>
        <button class="btn btn-secondary btn-sm" type="button" data-action="${pagePrefix}-next" ${hasNext ? "" : "disabled"}>下一页</button>
      </div>
    `;
  }

  function renderAdminImages() {
    const container = $("admin-images-container");
    if (!container) return;
    const items = state.adminImages || [];
    if (!items.length) {
      container.innerHTML = '<p class="muted">本地暂无可用镜像。</p>';
      return;
    }
    const rows = items
      .map(
        (img) => `
          <tr>
            <td class="mono">${esc(img.image)}</td>
            <td class="mono muted small">${esc(img.id || "-")}</td>
            <td class="small">${esc(img.size || "-")}</td>
            <td>${img.allowed ? '<span class="badge badge-ok">允许</span>' : '<span class="badge badge-warn">未入白名单</span>'}</td>
          </tr>
        `
      )
      .join("");
    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>镜像</th>
            <th>镜像 ID</th>
            <th>大小</th>
            <th>白名单状态</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function renderAdminAudit() {
    const container = $("admin-audit-container");
    const pager = $("admin-audit-pagination");
    if (!container || !pager) return;
    const data = state.adminAudit;
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = '<p class="muted">没有匹配的审计记录。可清空筛选条件后再查询。</p>';
      pager.innerHTML = "";
      return;
    }
    const rows = items
      .map(
        (e) => `
          <tr>
            <td class="small">${esc(fmtTime(e.created_at))}</td>
            <td class="small">
              <span class="badge">${esc(e.actor_type)}</span>
              <span class="mono">${esc(e.actor_id)}</span>
            </td>
            <td class="mono small">${esc(e.action)}</td>
            <td class="small">${esc(e.target_type)} <span class="mono">${esc(e.target_id)}</span></td>
            <td>${e.result === "ok" ? '<span class="badge badge-ok">ok</span>' : '<span class="badge badge-danger">error</span>'}</td>
            <td><code class="audit-detail">${esc(JSON.stringify(e.detail || {}))}</code></td>
          </tr>
        `
      )
      .join("");
    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>时间</th>
            <th>操作者</th>
            <th>动作</th>
            <th>目标</th>
            <th>结果</th>
            <th>详情摘要</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    const total = data.total || 0;
    const offset = data.offset || 0;
    const hasPrev = offset > 0;
    const hasNext = offset + items.length < total;
    pager.innerHTML = `
      <span>共 ${esc(total)} 条 · 当前显示 ${esc(offset + 1)}-${esc(offset + items.length)}</span>
      <div class="row-actions">
        <button class="btn btn-secondary btn-sm" type="button" data-action="admin-audit-prev" ${hasPrev ? "" : "disabled"}>上一页</button>
        <button class="btn btn-secondary btn-sm" type="button" data-action="admin-audit-next" ${hasNext ? "" : "disabled"}>下一页</button>
      </div>
    `;
  }

  function renderJobsKeyFilter() {
    const select = $("jobs-key-filter");
    if (!select) return;
    const prev = select.value;
    const opts = ['<option value="">全部自有 Key</option>'];
    for (const k of state.selfKeys || []) {
      opts.push(`<option value="${esc(k.id)}">${esc(k.name)} (${esc(k.key_prefix)})</option>`);
    }
    select.innerHTML = opts.join("");
    if (prev && (state.selfKeys || []).some((k) => k.id === prev)) {
      select.value = prev;
    }
  }

  function renderJobsTable(containerId, paginationId, data, isAdminScope) {
    const container = $(containerId);
    const pager = $(paginationId);
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = '<p class="muted">没有匹配的任务。可调整筛选条件后再查询。</p>';
      pager.innerHTML = "";
      return;
    }

    const rows = items
      .map((j) => {
        const canCancel = j.status === "queued" || j.status === "running";
        return `
          <tr>
            <td class="mono">${esc(j.id)}</td>
            <td><span class="badge">${esc(j.kind)}</span></td>
            <td class="mono small">${esc(j.key_id)}</td>
            <td>${statusBadge(j.status)}</td>
            <td class="small">
              <div>创建: ${esc(fmtTime(j.created_at))}</div>
              <div class="muted">结束: ${esc(fmtTime(j.finished_at))}</div>
            </td>
            <td class="small">
              <div>GPU ${esc(j.gpu_seconds)} s</div>
              <div class="muted">排队 ${j.queued_seconds !== null && j.queued_seconds !== undefined ? `${esc(j.queued_seconds)} s` : "-"}</div>
            </td>
            <td>${esc((j.artifacts || []).length)} 个</td>
            <td>
              <div class="row-actions">
                <button class="btn btn-secondary btn-sm" type="button" data-action="view-job" data-job-id="${esc(j.id)}">详情 / 产物</button>
                ${
                  canCancel
                    ? `<button class="btn btn-danger btn-sm" type="button" data-action="${
                        isAdminScope ? "admin-cancel-job" : "cancel-job"
                      }" data-job-id="${esc(j.id)}">取消</button>`
                    : ""
                }
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Job ID</th>
            <th>类型</th>
            <th>Key ID</th>
            <th>状态</th>
            <th>时间</th>
            <th>耗时</th>
            <th>产物</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    const total = data.total || 0;
    const offset = data.offset || 0;
    const limit = data.limit || PAGE_SIZE;
    const hasPrev = offset > 0;
    const hasNext = offset + items.length < total;
    const pagePrefix = isAdminScope ? "admin-jobs" : "user-jobs";

    pager.innerHTML = `
      <span>共 ${esc(total)} 条 · 当前显示 ${esc(offset + 1)}-${esc(offset + items.length)}</span>
      <div class="row-actions">
        <button class="btn btn-secondary btn-sm" type="button" data-action="${pagePrefix}-prev" ${hasPrev ? "" : "disabled"}>上一页</button>
        <button class="btn btn-secondary btn-sm" type="button" data-action="${pagePrefix}-next" ${hasNext ? "" : "disabled"}>下一页</button>
      </div>
    `;
  }

  function renderJobDetailModal(job) {
    $("job-modal-title").textContent = `任务详情 · ${job.id}`;
    const artifacts = job.artifacts || [];
    const bundleHref = `/v1/sso/jobs/${encodeURIComponent(job.id)}/artifacts.zip`;
    const artifactHtml = artifacts.length
      ? `<div class="row-actions" style="margin-bottom:0.5rem"><a class="btn btn-primary btn-sm" href="${bundleHref}" download="${esc(job.id)}_artifacts.zip">打包下载 (zip)</a></div>
        <ul class="kv-list">${artifacts
          .map((a) => {
            const href = `/v1/sso/jobs/${encodeURIComponent(job.id)}/artifacts/${encodeURIComponent(a.name)}`;
            return `
              <li class="kv-row">
                <span><span class="mono">${esc(a.name)}</span> <span class="muted small">(${esc(fmtBytes(a.size))}, ${esc(a.content_type)})</span></span>
                <a class="btn btn-secondary btn-sm" href="${href}" download="${esc(a.name)}">下载</a>
              </li>
            `;
          })
          .join("")}</ul>`
      : `<p class="muted small">${job.artifacts_cleaned_at ? "产物已超过本地保留期并自动清理。" : "无产物文件。"}</p>`;

    $("job-modal-body").innerHTML = `
      <dl class="kv-list">
        <div class="kv-row"><dt>Job ID</dt><dd class="mono">${esc(job.id)}</dd></div>
        <div class="kv-row"><dt>Key ID</dt><dd class="mono">${esc(job.key_id)}</dd></div>
        <div class="kv-row"><dt>类型</dt><dd>${esc(job.kind)}</dd></div>
        <div class="kv-row"><dt>状态</dt><dd>${statusBadge(job.status)}</dd></div>
        <div class="kv-row"><dt>创建时间</dt><dd>${esc(fmtTime(job.created_at))}</dd></div>
        <div class="kv-row"><dt>开始时间</dt><dd>${esc(fmtTime(job.started_at))}</dd></div>
        <div class="kv-row"><dt>结束时间</dt><dd>${esc(fmtTime(job.finished_at))}</dd></div>
        ${job.artifacts_cleaned_at ? `<div class="kv-row"><dt>产物清理时间</dt><dd>${esc(fmtTime(job.artifacts_cleaned_at))}</dd></div>` : ""}
        <div class="kv-row"><dt>GPU 计费 / 超时</dt><dd>${esc(job.gpu_seconds)} s / ${esc(job.timeout_seconds)} s</dd></div>
        ${job.prompt_id ? `<div class="kv-row"><dt>Prompt ID</dt><dd class="mono">${esc(job.prompt_id)}</dd></div>` : ""}
      </dl>
      ${
        job.error
          ? `<div class="error-banner">
               <strong>错误 (${esc(job.error.code)})</strong>: ${esc(job.error.message)}
             </div>`
          : ""
      }
      <div>
        <div class="doc-title">参数摘要</div>
        <pre class="code-block">${esc(JSON.stringify(job.params_summary || {}, null, 2))}</pre>
      </div>
      <div>
        <div class="doc-title">产物列表</div>
        ${artifactHtml}
      </div>
    `;
    openModal("job-modal");
  }

  function renderAdminStatus() {
    const st = state.adminStatus;
    const el = $("admin-status-body");
    if (!st) return;
    const usage = st.usage || {};
    const qr = st.quota_reset || {};
    const arb = st.arbiter || {};
    const byKind = usage.by_kind || {};
    const kindSummary = Object.entries(byKind)
      .map(([k, v]) => `${k}: ${v.count} 次 / ${v.gpu_seconds} s`)
      .join(" | ");

    el.innerHTML = `
      <div class="stat-grid">
        <div class="stat-box">
          <div class="stat-label">累计计费 GPU 秒数</div>
          <div class="stat-value">${esc(usage.total_gpu_seconds ?? 0)} s</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">累计 Usage Events</div>
          <div class="stat-value">${esc(usage.total_usage_events ?? 0)}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">GPU 仲裁 / 等待</div>
          <div class="stat-value">${arb.busy ? '<span class="badge badge-warn">占用中</span>' : '<span class="badge badge-ok">空闲</span>'} <span class="small muted">等待 ${esc(arb.waiting_count ?? "—")}</span></div>
        </div>
        <div class="stat-box">
          <div class="stat-label">后台任务队列</div>
          <div class="stat-value">${esc(st.job_queue_size ?? 0)}</div>
        </div>
      </div>
      <p class="muted small" style="margin:10px 0 14px">
        分类型统计: ${esc(kindSummary || "暂无记录")} · 上次重置: ${esc(fmtTime(qr.last_quota_reset_at))} · 下次重置: ${esc(fmtTime(qr.next_quota_reset_at))} · 周期: ${qr.interval_days > 0 ? `${esc(qr.interval_days)} 天` : "已禁用"} ${qr.pending ? "(等待空闲重置)" : ""}
      </p>
      <div class="grid-cards grid-2">
        <div class="stat-box">
          <div class="doc-title">宿主机 CPU / RAM</div>
          ${renderHostMetricsHtml(st.host)}
        </div>
        <div class="stat-box">
          <div class="doc-title">后端服务与 GPU 状态</div>
          ${renderBackendsAndGpusHtml(st.backends, st.gpus)}
        </div>
      </div>
    `;
  }

  function populateAdminUserSelects() {
    const users = state.adminUsers || [];
    const ownerOpts = ['<option value="">未绑定 (公共/遗留)</option>'];
    const filterOpts = ['<option value="">全部用户</option>'];
    for (const u of users) {
      const label = `${u.username || u.name || u.id} (${u.id})`;
      ownerOpts.push(`<option value="${esc(u.id)}">${esc(label)}</option>`);
      filterOpts.push(`<option value="${esc(u.id)}">${esc(label)}</option>`);
    }

    const createSel = $("adm-key-owner");
    const editSel = $("edit-key-owner");
    const keysFilter = $("admin-keys-owner-filter");
    const jobsFilter = $("admin-jobs-owner-filter");

    const prevCreate = createSel.value;
    const prevKeysFilter = keysFilter.value;
    const prevJobsFilter = jobsFilter.value;

    createSel.innerHTML = ownerOpts.join("");
    if ($("edit-key-modal").classList.contains("hidden")) editSel.innerHTML = ownerOpts.join("");
    keysFilter.innerHTML = filterOpts.join("");
    jobsFilter.innerHTML = filterOpts.join("");

    if (prevCreate) createSel.value = prevCreate;
    if (prevKeysFilter) keysFilter.value = prevKeysFilter;
    if (prevJobsFilter) jobsFilter.value = prevJobsFilter;
  }

  function renderAdminUsers() {
    const users = state.adminUsers || [];
    const container = $("admin-users-container");
    if (!users.length) {
      container.innerHTML = '<p class="muted">暂无已登录过的 SSO 用户。</p>';
      populateAdminUserSelects();
      return;
    }

    const rows = users
      .map(
        (u) => `
          <tr>
            <td class="mono">${esc(u.id)}</td>
            <td><strong>${esc(u.username || "-")}</strong><div class="muted small">${esc(u.name || "")}</div></td>
            <td>${esc(u.email || "-")}</td>
            <td>${(u.groups || []).map((g) => `<span class="badge">${esc(g)}</span>`).join(" ") || "-"}</td>
            <td>${u.is_admin ? '<span class="badge badge-accent">管理员</span>' : '<span class="badge">普通用户</span>'}</td>
            <td>${esc(u.key_count ?? 0)}</td>
            <td class="small">
              <div>首次: ${esc(fmtTime(u.first_seen_at))}</div>
              <div class="muted">最近: ${esc(fmtTime(u.last_seen_at))}</div>
            </td>
          </tr>
        `
      )
      .join("");

    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>UID</th>
            <th>用户名 / 显示名</th>
            <th>邮箱</th>
            <th>组</th>
            <th>角色</th>
            <th>Key 数</th>
            <th>活跃时间</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
    populateAdminUserSelects();
  }

  function renderAdminKeys() {
    const keys = state.adminKeys || [];
    const container = $("admin-keys-container");
    if (!keys.length) {
      container.innerHTML = '<p class="muted">暂无 API Key。</p>';
      return;
    }

    const rows = keys
      .map((k) => {
        const rem = k.gpu_seconds_remaining === null ? "不限" : `${k.gpu_seconds_remaining} s`;
        const lim = k.gpu_seconds_limit === null ? "不限" : `${k.gpu_seconds_limit} s`;
        const trUsed = k.traffic_bytes_used == null ? "0 B" : fmtBytes(k.traffic_bytes_used);
        const trLim = k.traffic_bytes_limit == null ? "不限" : fmtBytes((k.traffic_bytes_limit || 0) + (k.traffic_bytes_bonus || 0));
        const trRem = k.traffic_bytes_remaining == null ? "不限" : fmtBytes(k.traffic_bytes_remaining);
        const revoked = Boolean(k.revoked_at);
        return `
          <tr>
            <td>
              <strong>${esc(k.name)}</strong>
              <div class="mono muted">${esc(k.id)}</div>
              ${k.notes ? `<div class="muted small">${esc(k.notes)}</div>` : ""}
            </td>
            <td class="mono">gpuk_${esc(k.key_prefix)}_***</td>
            <td>${ownerLabel(k)}</td>
            <td>${scopeBadges(k.scopes)}</td>
            <td class="small">
              <div>已用 ${esc(k.gpu_seconds_used)} s / 上限 ${esc(lim)}</div>
              <div class="muted">剩余 ${esc(rem)}</div>
              <div class="muted">流量 ${esc(trUsed)} / ${esc(trLim)}（剩余 ${esc(trRem)}）</div>
              <div class="muted">单次 ${esc(k.max_call_seconds)}s · 排队 ${esc(k.max_queue_wait_seconds)}s · 上传 ${esc(fmtBytes(k.max_upload_bytes))}</div>
            </td>
            <td class="small">
              ${keyStatusBadge(k)}
              <div class="muted">${k.revoked_at ? `吊销于 ${esc(fmtTime(k.revoked_at))}` : `最近使用 ${esc(fmtTime(k.last_used_at))}`}</div>
            </td>
            <td>
              <div class="row-actions">
                <button class="btn btn-secondary btn-sm" type="button" data-action="admin-edit-key" data-key-id="${esc(k.id)}">编辑 / 绑定</button>
                <button class="btn btn-secondary btn-sm" type="button" data-action="admin-reset-usage" data-key-id="${esc(k.id)}">清零用量</button>
                <button class="btn btn-danger btn-sm" type="button" data-action="admin-revoke-key" data-key-id="${esc(k.id)}" ${revoked ? "disabled" : ""}>吊销</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    container.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>名称 / ID / 备注</th>
            <th>前缀</th>
            <th>归属 SSO 用户</th>
            <th>权限</th>
            <th>GPU 配额</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  async function loadMeAndOverview() {
    const me = await apiFetch("/v1/sso/me");
    if (state.me && (state.me.user.id !== me.user.id || state.me.user.is_admin !== me.user.is_admin)) {
      window.location.reload();
      return false;
    }
    state.me = me;
    setAuthGate(false);
    renderHeader();

    if (me.binding_required && !(me.user && me.user.is_admin)) {
      setBindingGate(true);
      return false;
    }
    setBindingGate(false);

    state.overview = null;
    renderOverview();
    try {
      state.overview = await apiFetch("/v1/sso/overview");
    } catch (err) {
      if (err.status === 401 || err.status === 403) throw err;
      for (const id of ["ov-host-body", "ov-arbiter-body", "ov-backends-body"]) {
        $(id).textContent = "状态加载失败，请刷新重试。";
      }
      $("ov-arbiter-pill").textContent = "未知";
      $("ov-arbiter-pill").className = "badge";
      $("ov-host-uptime").textContent = "";
      toast(err.message, "error");
    }
    renderOverview();
    return true;
  }

  async function loadSelfKeys() {
    state.selfKeys = await apiFetch("/v1/sso/keys?mine=true");
    renderSelfKeys();
  }

  async function loadUserJobs(offset = state.jobs.offset) {
    const status = $("jobs-status-filter").value;
    const keyId = $("jobs-key-filter").value;
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(Math.max(0, offset)) });
    if (status) params.set("status", status);
    if (keyId) params.set("key_id", keyId);
    state.jobs = await apiFetch(`/v1/sso/jobs?${params.toString()}`);
    renderJobsTable("jobs-table-container", "jobs-pagination", state.jobs, false);
  }

  async function loadContainerQuota() {
    const hint = $("ct-quota-hint");
    if (!hint) return;
    try {
      const q = await apiFetch("/v1/sso/containers/quota");
      const l = q.limits || {};
      const u = q.usage || {};
      hint.textContent = `容器配额：运行 ${u.running_containers}/${l.container_max_running} · 总数 ${u.total_containers}/${l.container_max_total} · CPU ${Number(u.active_cpu_cores || 0).toFixed(2)}/${l.container_max_cpu_cores} 核 · 内存 ${u.active_memory_mib}/${l.container_max_memory_mib} MiB · GPU 秒剩余 ${u.gpu_seconds_remaining === null || u.gpu_seconds_remaining === undefined ? "不限" : u.gpu_seconds_remaining}`;
    } catch (err) {
      if (err.status === 503 && err.code === "containers_disabled") return;
      hint.textContent = "容器配额加载失败，请刷新重试。";
    }
  }

  async function loadUserContainers(offset = state.containers.offset) {
    const stateFilter = $("ct-state-filter") ? $("ct-state-filter").value : "";
    const includeDestroyed = $("ct-include-destroyed") ? $("ct-include-destroyed").checked : false;
    const params = new URLSearchParams({
      limit: String(PAGE_SIZE),
      offset: String(Math.max(0, offset)),
      include_destroyed: includeDestroyed ? "true" : "false",
    });
    if (stateFilter) params.set("actual_state", stateFilter);
    try {
      state.containers = await apiFetch(`/v1/sso/containers?${params.toString()}`);
      setContainersDisabledUi(false);
      renderContainersTable("containers-table-container", "containers-pagination", state.containers, false);
      await loadContainerQuota();
    } catch (err) {
      if (err.status === 503 && err.code === "containers_disabled") {
        setContainersDisabledUi(true);
        return;
      }
      throw err;
    }
  }

  async function loadAdminContainers(offset = state.adminContainers.offset) {
    if (!state.me || !state.me.user.is_admin) return;
    const keyFilter = $("adm-ct-key-filter") ? $("adm-ct-key-filter").value.trim() : "";
    const stateFilter = $("adm-ct-state-filter") ? $("adm-ct-state-filter").value : "";
    const includeDestroyed = $("adm-ct-include-destroyed") ? $("adm-ct-include-destroyed").checked : true;
    const params = new URLSearchParams({
      limit: String(PAGE_SIZE),
      offset: String(Math.max(0, offset)),
      include_destroyed: includeDestroyed ? "true" : "false",
    });
    if (keyFilter) params.set("key_id", keyFilter);
    if (stateFilter) params.set("actual_state", stateFilter);
    try {
      state.adminContainers = await apiFetch(`/v1/sso/admin/containers?${params.toString()}`);
      setContainersDisabledUi(false);
      renderContainersTable(
        "admin-containers-container",
        "admin-containers-pagination",
        state.adminContainers,
        true
      );
    } catch (err) {
      if (err.status === 503 && err.code === "containers_disabled") {
        setContainersDisabledUi(true);
        return;
      }
      throw err;
    }
  }

  async function loadAdminImages() {
    if (!state.me || !state.me.user.is_admin) return;
    try {
      const data = await apiFetch("/v1/sso/admin/containers/images");
      setContainersDisabledUi(false);
      state.adminImages = data.items || [];
      renderAdminImages();
    } catch (err) {
      if (err.status === 503 && err.code === "containers_disabled") {
        setContainersDisabledUi(true);
        return;
      }
      throw err;
    }
  }

  async function loadAdminAudit(offset = state.adminAudit.offset) {
    if (!state.me || !state.me.user.is_admin) return;
    const action = $("adm-audit-action-filter") ? $("adm-audit-action-filter").value.trim() : "";
    const targetId = $("adm-audit-target-filter") ? $("adm-audit-target-filter").value.trim() : "";
    const params = new URLSearchParams({
      limit: String(PAGE_SIZE),
      offset: String(Math.max(0, offset)),
    });
    if (action) params.set("action", action);
    if (targetId) params.set("target_id", targetId);
    try {
      state.adminAudit = await apiFetch(`/v1/sso/admin/audit?${params.toString()}`);
      setContainersDisabledUi(false);
      renderAdminAudit();
    } catch (err) {
      if (err.status === 503 && err.code === "containers_disabled") {
        setContainersDisabledUi(true);
        return;
      }
      throw err;
    }
  }

  async function refreshLogsModal() {
    const cid = state.logsModal.containerId;
    if (!cid) return;
    const pre = $("ct-logs-pre");
    const banner = $("ct-logs-truncated-banner");
    const timestamps = $("ct-logs-timestamps") ? $("ct-logs-timestamps").checked : false;
    pre.textContent = "加载日志中...";
    if (banner) banner.classList.add("hidden");
    try {
      const data = await apiFetch(
        `/v1/sso/containers/${encodeURIComponent(cid)}/logs?tail=${state.logsModal.tail}&timestamps=${timestamps ? "true" : "false"}`
      );
      if (banner) banner.classList.toggle("hidden", !data.truncated);
      pre.textContent = data.text && data.text.length ? data.text : "(暂无日志输出)";
    } catch (err) {
      pre.textContent = `日志加载失败：${err.message || "未知错误"}`;
      toast(err.message || "获取日志失败", "error");
    }
  }

  async function openContainerLogsModal(containerId, containerName) {
    state.logsModal.containerId = containerId;
    state.logsModal.containerName = containerName || containerId;
    $("ct-logs-modal-title").textContent = `容器日志 · ${state.logsModal.containerName} (${containerId})`;
    openModal("container-logs-modal");
    await refreshLogsModal();
  }

  function openDestroyContainerModal(containerId, containerName) {
    $("destroy-ct-id").value = containerId;
    $("destroy-ct-summary").textContent = `即将销毁容器「${containerName || containerId}」(${containerId})，运行中容器会被先停止并释放资源。`;
    $("destroy-ct-remove-volumes").checked = false;
    openModal("container-destroy-modal");
  }

  async function loadAdminAll() {
    if (!state.me || !state.me.user.is_admin) return;
    const results = await Promise.allSettled([
      apiFetch("/v1/sso/admin/status").then((status) => {
        state.adminStatus = status;
        renderAdminStatus();
      }),
      apiFetch("/v1/sso/admin/users").then((users) => {
        state.adminUsers = users;
        renderAdminUsers();
      }),
      loadAdminKeys(),
      loadAdminJobs(0),
      loadAdminContainers(0),
      loadAdminImages(),
      loadAdminAudit(0),
    ]);
    const failure = results.find((result) => result.status === "rejected");
    if (failure) throw failure.reason;
  }

  async function loadAdminKeys() {
    if (!state.me || !state.me.user.is_admin) return;
    const ownerFilter = $("admin-keys-owner-filter").value;
    const qs = ownerFilter ? `?owner_id=${encodeURIComponent(ownerFilter)}` : "";
    state.adminKeys = await apiFetch(`/v1/sso/admin/keys${qs}`);
    renderAdminKeys();
  }

  async function loadAdminJobs(offset = state.adminJobs.offset) {
    if (!state.me || !state.me.user.is_admin) return;
    const status = $("admin-jobs-status-filter").value;
    const ownerId = $("admin-jobs-owner-filter").value;
    const params = new URLSearchParams({ limit: String(PAGE_SIZE), offset: String(Math.max(0, offset)) });
    if (status) params.set("status", status);
    if (ownerId) params.set("owner_id", ownerId);
    state.adminJobs = await apiFetch(`/v1/sso/admin/jobs?${params.toString()}`);
    renderJobsTable("admin-jobs-container", "admin-jobs-pagination", state.adminJobs, true);
  }

  async function refreshAll() {
    const buttons = [$("refresh-all-btn"), $("retry-auth-btn")];
    buttons.forEach((btn) => { btn.disabled = true; });
    try {
      const unlocked = await loadMeAndOverview();
      if (!unlocked) {
        return;
      }
      await Promise.all([loadSelfKeys(), loadUserJobs(0), loadUserContainers(0), loadAdminAll()]);
    } catch (err) {
      if (err.status === 401) {
        setAuthGate(
          true,
          "需要 SSO 登录",
          "当前未检测到有效的 Authentik SSO 身份信息。请通过 Authentik 登录后重试。"
        );
      } else if (err.status === 403 && err.code !== "key_binding_required") {
        setAuthGate(true, "SSO 访问受限", err.message || "网关拒绝了当前 SSO 请求。");
      } else {
        if (!state.me) setAuthGate(true, "无法加载控制台", err.message || "请检查连接后重试。");
        else toast(err.message || "加载失败，请刷新重试。", "error");
      }
    } finally {
      buttons.forEach((btn) => { btn.disabled = false; });
    }
  }

  function switchTab(tab) {
    if (tab === "admin" && (!state.me || !state.me.user.is_admin)) {
      return;
    }
    state.activeTab = tab;
    const active = document.querySelector(`.tab-btn[data-tab="${tab}"]`);
    $("page-title").textContent = active.textContent;
    document.title = `${active.textContent} · GPU Gateway`;
    window.scrollTo(0, 0);
    $("page-title").focus({ preventScroll: true });
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
      if (btn.dataset.tab === tab) btn.setAttribute("aria-current", "page");
      else btn.removeAttribute("aria-current");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${tab}`);
    });
    if (tab === "containers") {
      populateContainerKeySelect();
      loadUserContainers().catch((e) => toast(e.message, "error"));
    }
  }

  function openAdminEditKeyModal(keyId) {
    const key = (state.adminKeys || []).find((k) => k.id === keyId);
    if (!key) return;
    $("edit-key-id").value = key.id;
    $("edit-key-name").value = key.name;
    const owner = $("edit-key-owner");
    owner.innerHTML = $("adm-key-owner").innerHTML;
    if (key.owner_id && !Array.from(owner.options).some((opt) => opt.value === key.owner_id)) {
      owner.add(new Option(key.owner_id, key.owner_id));
    }
    owner.value = key.owner_id || "";
    $("edit-key-limit").value = key.gpu_seconds_limit === null ? "" : String(key.gpu_seconds_limit);
    $("edit-key-unlimited").checked = key.gpu_seconds_limit === null;
    $("edit-key-limit").disabled = key.gpu_seconds_limit === null;
    $("edit-key-traffic-limit").value = key.traffic_bytes_limit == null ? "" : String(key.traffic_bytes_limit);
    $("edit-key-traffic-unlimited").checked = key.traffic_bytes_limit == null;
    $("edit-key-traffic-limit").disabled = key.traffic_bytes_limit == null;
    $("edit-key-traffic-bonus").value = String(key.traffic_bytes_bonus || 0);
    $("edit-key-max-call").value = String(key.max_call_seconds);
    $("edit-key-max-wait").value = String(key.max_queue_wait_seconds);
    $("edit-key-max-upload").value = String(key.max_upload_bytes);
    $("edit-key-notes").value = key.notes || "";
    $("edit-key-enabled").checked = Boolean(key.enabled);

    $("edit-key-scopes")
      .querySelectorAll('input[type="checkbox"]')
      .forEach((cb) => {
        cb.checked = (key.scopes || []).includes(cb.value);
      });

    openModal("edit-key-modal");
  }

  function onSubmit(id, handler) {
    const form = $(id);
    const button = form.querySelector('button[type="submit"]');
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (button.disabled || button.hasAttribute("aria-busy")) return;
      button.disabled = true;
      button.setAttribute("aria-busy", "true");
      try {
        await handler(event);
      } finally {
        button.removeAttribute("aria-busy");
        if (id === "create-container-form") populateContainerKeySelect();
        else button.disabled = false;
      }
    });
  }

  function bindEvents() {
    document.querySelectorAll(".table-wrap").forEach((wrap) => {
      wrap.tabIndex = 0;
      wrap.setAttribute("role", "region");
      wrap.setAttribute("aria-label", wrap.closest("article").querySelector("h2").textContent);
    });
    document.addEventListener("keydown", (ev) => {
      const modal = document.querySelector(".modal:not(.hidden)");
      if (!modal) return;
      if (ev.key === "Escape") closeModal(modal.id);
      if (ev.key !== "Tab") return;
      const controls = modal.querySelectorAll("button:enabled, a[href], input:enabled:not([type=hidden]), select:enabled, [tabindex='0']");
      const first = controls[0];
      const last = controls[controls.length - 1];
      if (document.activeElement === (ev.shiftKey ? first : last)) {
        ev.preventDefault();
        (ev.shiftKey ? last : first).focus();
      }
    });
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("retry-auth-btn").addEventListener("click", () => refreshAll());
    $("refresh-all-btn").addEventListener("click", () => refreshAll());

    onSubmit("bind-key-form", async (ev) => {
      ev.preventDefault();
      const input = $("bind-api-key-input");
      const errBox = $("bind-error-box");
      const apiKey = input.value.trim();
      errBox.classList.add("hidden");
      errBox.textContent = "";
      if (!apiKey) {
        errBox.textContent = "请输入 API Key";
        errBox.classList.remove("hidden");
        return;
      }
      try {
        await apiFetch("/v1/sso/keys/bind", {
          method: "POST",
          body: JSON.stringify({ api_key: apiKey }),
        });
        input.value = "";
        toast("API Key 绑定成功", "ok");
        await refreshAll();
      } catch (err) {
        errBox.textContent = err.message || "绑定失败";
        errBox.classList.remove("hidden");
      }
    });

    $("reload-self-keys-btn").addEventListener("click", () =>
      loadSelfKeys().catch((e) => toast(e.message, "error"))
    );
    $("reload-jobs-btn").addEventListener("click", () =>
      loadUserJobs(0).catch((e) => toast(e.message, "error"))
    );
    $("jobs-status-filter").addEventListener("change", () =>
      loadUserJobs(0).catch((e) => toast(e.message, "error"))
    );
    $("jobs-key-filter").addEventListener("change", () =>
      loadUserJobs(0).catch((e) => toast(e.message, "error"))
    );

    $("reload-admin-status-btn").addEventListener("click", () =>
      loadAdminAll().catch((e) => toast(e.message, "error"))
    );
    $("reload-admin-users-btn").addEventListener("click", () =>
      apiFetch("/v1/sso/admin/users")
        .then((users) => {
          state.adminUsers = users;
          renderAdminUsers();
        })
        .catch((e) => toast(e.message, "error"))
    );
    $("reload-admin-keys-btn").addEventListener("click", () =>
      loadAdminKeys().catch((e) => toast(e.message, "error"))
    );
    $("admin-keys-owner-filter").addEventListener("change", () =>
      loadAdminKeys().catch((e) => toast(e.message, "error"))
    );
    $("reload-admin-jobs-btn").addEventListener("click", () =>
      loadAdminJobs(0).catch((e) => toast(e.message, "error"))
    );
    $("admin-jobs-status-filter").addEventListener("change", () =>
      loadAdminJobs(0).catch((e) => toast(e.message, "error"))
    );
    $("admin-jobs-owner-filter").addEventListener("change", () =>
      loadAdminJobs(0).catch((e) => toast(e.message, "error"))
    );

    $("ct-toggle-create-btn").addEventListener("click", () => {
      const panel = $("ct-create-panel");
      const btn = $("ct-toggle-create-btn");
      const nextHidden = !panel.classList.contains("hidden");
      panel.classList.toggle("hidden", nextHidden);
      btn.setAttribute("aria-expanded", nextHidden ? "false" : "true");
      btn.textContent = nextHidden ? "展开创建表单" : "收起创建表单";
    });

    $("ct-gpu-mode").addEventListener("change", (ev) => {
      const mode = ev.currentTarget.value;
      const vramInput = $("ct-vram-budget");
      const hint = $("ct-vram-hint");
      if (mode === "shared") {
        vramInput.required = true;
        hint.textContent = "shared 模式必须填写显存预算（>=256 MiB 且不超过系统共享总预算），作为显存账本与调度提示。";
      } else {
        vramInput.required = false;
        hint.textContent = "提示：vram_budget_mib 仅作网关预算账本与调度提示；shared 模式必填 (>=256 MiB)。";
      }
    });

    onSubmit("create-container-form", async (ev) => {
      ev.preventDefault();
      const form = ev.currentTarget;
      const errBox = $("ct-create-error-box");
      errBox.classList.add("hidden");
      errBox.textContent = "";

      const keyId = $("ct-key-id").value;
      const name = $("ct-name").value.trim();
      const image = $("ct-image").value.trim();
      if (!keyId) {
        errBox.textContent = "请选择具备 containers 权限的 API Key";
        errBox.classList.remove("hidden");
        return;
      }
      if (!name || !image) {
        errBox.textContent = "请填写容器名称和镜像";
        errBox.classList.remove("hidden");
        return;
      }

      let payload;
      try {
        const command = parseCmdOrArgs($("ct-command").value, "启动命令");
        const args = parseCmdOrArgs($("ct-args").value, "命令参数");
        const env = parseEnvLines($("ct-env").value);
        const volumes = parseVolumeLines($("ct-volumes").value);
        const ports = parsePortsList($("ct-ports").value);
        const gpuMode = $("ct-gpu-mode").value;
        const vramRaw = $("ct-vram-budget").value.trim();
        const vramVal = vramRaw === "" ? null : Number(vramRaw);
        if (gpuMode === "shared" && (vramVal === null || !Number.isFinite(vramVal) || vramVal < 256)) {
          throw new Error("shared 模式必须提供不小于 256 的显存预算 (MiB)");
        }
        const workingDir = $("ct-working-dir").value.trim();
        const maxRuntimeRaw = $("ct-max-runtime").value.trim();
        payload = {
          name,
          image,
          command,
          args,
          working_dir: workingDir || null,
          env,
          volumes,
          ports,
          cpu_cores: Number($("ct-cpu-cores").value),
          memory_mib: Number($("ct-memory-mib").value),
          gpu_mode: gpuMode,
          vram_budget_mib: vramVal,
          pids_limit: Number($("ct-pids-limit").value),
          shm_size_mib: Number($("ct-shm-size").value),
        };
        if (maxRuntimeRaw !== "") {
          payload.max_runtime_seconds = Number(maxRuntimeRaw);
        }
        payload.profile = $("ct-profile") ? $("ct-profile").value : "test";
        payload.persistent = $("ct-persistent") ? $("ct-persistent").checked : false;
        const autoSleepRaw = $("ct-auto-sleep") ? $("ct-auto-sleep").value.trim() : "";
        const destroyRaw = $("ct-destroy-after") ? $("ct-destroy-after").value.trim() : "";
        if (autoSleepRaw !== "") payload.auto_sleep_seconds = Number(autoSleepRaw);
        if (destroyRaw !== "") payload.destroy_after_seconds = Number(destroyRaw);
      } catch (parseErr) {
        errBox.textContent = parseErr.message || "表单参数格式错误";
        errBox.classList.remove("hidden");
        return;
      }

      const submitBtn = $("ct-create-submit-btn");
      submitBtn.disabled = true;
      try {
        const created = await apiFetch(`/v1/sso/containers?key_id=${encodeURIComponent(keyId)}`, {
          method: "POST",
          body: JSON.stringify(payload),
        });
        form.reset();
        $("ct-cpu-cores").value = "1.0";
        $("ct-memory-mib").value = "512";
        $("ct-pids-limit").value = "128";
        $("ct-shm-size").value = "64";
        $("ct-vram-budget").required = false;
        if ($("ct-profile")) $("ct-profile").value = "test";
        if ($("ct-persistent")) $("ct-persistent").checked = false;
        populateContainerKeySelect();
        toast(`容器 ${created.name} 已注册`, "ok");
        await loadUserContainers(0);
        if (state.me && state.me.user.is_admin) {
          await Promise.all([loadAdminContainers(0), loadAdminAudit(0)]);
        }
      } catch (err) {
        errBox.textContent = err.message || "创建容器失败";
        errBox.classList.remove("hidden");
        toast(err.message || "创建容器失败", "error");
      } finally {
        populateContainerKeySelect();
      }
    });

    $("reload-containers-btn").addEventListener("click", () =>
      loadUserContainers(0).catch((e) => toast(e.message, "error"))
    );
    $("ct-state-filter").addEventListener("change", () =>
      loadUserContainers(0).catch((e) => toast(e.message, "error"))
    );
    $("ct-include-destroyed").addEventListener("change", () =>
      loadUserContainers(0).catch((e) => toast(e.message, "error"))
    );

    $("reload-admin-containers-btn").addEventListener("click", () =>
      loadAdminContainers(0).catch((e) => toast(e.message, "error"))
    );
    $("adm-ct-state-filter").addEventListener("change", () =>
      loadAdminContainers(0).catch((e) => toast(e.message, "error"))
    );
    $("adm-ct-include-destroyed").addEventListener("change", () =>
      loadAdminContainers(0).catch((e) => toast(e.message, "error"))
    );

    $("reload-admin-images-btn").addEventListener("click", () =>
      loadAdminImages().catch((e) => toast(e.message, "error"))
    );
    onSubmit("admin-pull-image-form", async (ev) => {
      ev.preventDefault();
      const input = $("adm-pull-image-input");
      const btn = $("adm-pull-image-btn");
      const image = input.value.trim();
      if (!image) {
        toast("请输入要拉取的镜像名", "error");
        return;
      }
      btn.disabled = true;
      try {
        await apiFetch("/v1/sso/admin/containers/images/pull", {
          method: "POST",
          body: JSON.stringify({ image }),
        });
        input.value = "";
        toast(`镜像 ${image} 拉取成功`, "ok");
        await Promise.all([loadAdminImages(), loadAdminAudit(0)]);
      } catch (err) {
        toast(err.message || "拉取镜像失败", "error");
      } finally {
        btn.disabled = false;
      }
    });

    $("reload-admin-audit-btn").addEventListener("click", () =>
      loadAdminAudit(0).catch((e) => toast(e.message, "error"))
    );

    $("ct-logs-refresh-btn").addEventListener("click", () => refreshLogsModal());
    $("ct-logs-timestamps").addEventListener("change", () => refreshLogsModal());

    onSubmit("destroy-container-form", async (ev) => {
      ev.preventDefault();
      const cid = $("destroy-ct-id").value;
      const removeVolumes = $("destroy-ct-remove-volumes").checked;
      const btn = $("destroy-ct-confirm-btn");
      if (!cid) return;
      btn.disabled = true;
      try {
        await apiFetch(`/v1/sso/containers/${encodeURIComponent(cid)}/destroy`, {
          method: "POST",
          body: JSON.stringify({ remove_volumes: removeVolumes }),
        });
        closeModal("container-destroy-modal");
        toast("容器已销毁", "ok");
        await Promise.all([
          loadMeAndOverview(),
          loadUserContainers(),
          ...(state.me && state.me.user.is_admin ? [loadAdminContainers(), loadAdminAudit(0)] : []),
        ]);
      } catch (err) {
        toast(err.message || "销毁失败", "error");
      } finally {
        btn.disabled = false;
      }
    });

    $("dismiss-self-secret").addEventListener("click", () => {
      $("self-secret-value").textContent = "";
      $("self-secret-banner").classList.add("hidden");
    });
    $("copy-self-secret").addEventListener("click", () =>
      copyText($("self-secret-value").textContent, $("copy-self-secret"))
    );

    $("dismiss-admin-secret").addEventListener("click", () => {
      $("admin-secret-value").textContent = "";
      $("admin-secret-banner").classList.add("hidden");
    });
    $("copy-admin-secret").addEventListener("click", () =>
      copyText($("admin-secret-value").textContent, $("copy-admin-secret"))
    );

    onSubmit("create-self-key-form", async (ev) => {
      ev.preventDefault();
      const form = ev.currentTarget;
      const name = $("self-key-name").value.trim();
      const scopes = Array.from(form.querySelectorAll('input[name="scopes"]:checked')).map((el) => el.value);
      if (!name) {
        toast("请填写 Key 名称", "error");
        return;
      }
      if (!scopes.length) {
        toast("请至少选择一个 scope", "error");
        return;
      }
      try {
        const created = await apiFetch("/v1/sso/keys", {
          method: "POST",
          body: JSON.stringify({ name, scopes }),
        });
        form.reset();
        form.querySelectorAll('input[name="scopes"]').forEach((cb) => {
          cb.checked = true;
        });
        $("self-secret-value").textContent = created.api_key;
        $("self-secret-banner").classList.remove("hidden");
        toast("API Key 创建成功", "ok");
        await Promise.all([loadMeAndOverview(), loadSelfKeys()]);
        if (state.me && state.me.user.is_admin) {
          await loadAdminKeys();
        }
      } catch (err) {
        toast(err.message || "创建失败", "error");
      }
    });

    onSubmit("create-admin-key-form", async (ev) => {
      ev.preventDefault();
      const form = ev.currentTarget;
      const name = $("adm-key-name").value.trim();
      const scopes = Array.from(form.querySelectorAll('input[name="scopes"]:checked')).map((el) => el.value);
      if (!name) {
        toast("请填写 Key 名称", "error");
        return;
      }
      if (!scopes.length) {
        toast("请至少选择一个 scope", "error");
        return;
      }
      const payload = {
        name,
        scopes,
        owner_id: $("adm-key-owner").value || null,
        notes: $("adm-key-notes").value.trim(),
      };
      const limRaw = $("adm-key-limit").value.trim();
      if (limRaw !== "") payload.gpu_seconds_limit = Number(limRaw);
      const trafficLimRaw = $("adm-key-traffic-limit").value.trim();
      if (trafficLimRaw !== "") payload.traffic_bytes_limit = Number(trafficLimRaw);
      const trafficBonusRaw = $("adm-key-traffic-bonus").value.trim();
      if (trafficBonusRaw !== "") payload.traffic_bytes_bonus = Number(trafficBonusRaw);
      const maxCallRaw = $("adm-key-max-call").value.trim();
      if (maxCallRaw !== "") payload.max_call_seconds = Number(maxCallRaw);
      const maxWaitRaw = $("adm-key-max-wait").value.trim();
      if (maxWaitRaw !== "") payload.max_queue_wait_seconds = Number(maxWaitRaw);
      const maxUploadRaw = $("adm-key-max-upload").value.trim();
      if (maxUploadRaw !== "") payload.max_upload_bytes = Number(maxUploadRaw);

      try {
        const created = await apiFetch("/v1/sso/admin/keys", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        form.reset();
        $("admin-secret-value").textContent = created.api_key;
        $("admin-secret-banner").classList.remove("hidden");
        toast("管理员创建 Key 成功", "ok");
        await Promise.all([loadMeAndOverview(), loadSelfKeys(), loadAdminAll()]);
      } catch (err) {
        toast(err.message || "创建失败", "error");
      }
    });

    onSubmit("edit-key-form", async (ev) => {
      ev.preventDefault();
      const keyId = $("edit-key-id").value;
      const scopes = Array.from(
        $("edit-key-scopes").querySelectorAll('input[type="checkbox"]:checked')
      ).map((cb) => cb.value);
      if (!scopes.length) {
        toast("至少保留一个 scope", "error");
        return;
      }
      const ownerVal = $("edit-key-owner").value;
      const unlimited = $("edit-key-unlimited").checked;
      const limRaw = $("edit-key-limit").value.trim();
      const trafficUnlimited = $("edit-key-traffic-unlimited").checked;
      const trafficLimRaw = $("edit-key-traffic-limit").value.trim();
      const trafficBonusRaw = $("edit-key-traffic-bonus").value.trim();

      const payload = {
        name: $("edit-key-name").value.trim(),
        scopes,
        max_call_seconds: Number($("edit-key-max-call").value),
        max_queue_wait_seconds: Number($("edit-key-max-wait").value),
        max_upload_bytes: Number($("edit-key-max-upload").value),
        notes: $("edit-key-notes").value,
        enabled: $("edit-key-enabled").checked,
        owner_id: ownerVal || null,
        clear_owner: !ownerVal,
        clear_gpu_seconds_limit: unlimited,
        clear_traffic_bytes_limit: trafficUnlimited,
      };
      if (!unlimited && limRaw !== "") {
        payload.gpu_seconds_limit = Number(limRaw);
      }
      if (!trafficUnlimited && trafficLimRaw !== "") {
        payload.traffic_bytes_limit = Number(trafficLimRaw);
      }
      if (trafficBonusRaw !== "") {
        payload.traffic_bytes_bonus = Number(trafficBonusRaw);
      }

      try {
        await apiFetch(`/v1/sso/admin/keys/${encodeURIComponent(keyId)}`, {
          method: "PATCH",
          body: JSON.stringify(payload),
        });
        closeModal("edit-key-modal");
        toast("Key 已更新", "ok");
        await refreshAll();
      } catch (err) {
        toast(err.message || "更新失败", "error");
      }
    });

    $("edit-key-unlimited").addEventListener("change", (ev) => {
      $("edit-key-limit").disabled = ev.currentTarget.checked;
    });
    $("edit-key-traffic-unlimited").addEventListener("change", (ev) => {
      $("edit-key-traffic-limit").disabled = ev.currentTarget.checked;
    });

    onSubmit("optional-bind-key-form", async (ev) => {
      ev.preventDefault();
      const input = $("optional-bind-api-key-input");
      const errBox = $("optional-bind-error-box");
      const apiKey = input.value.trim();
      errBox.classList.add("hidden");
      errBox.textContent = "";
      if (!apiKey) {
        errBox.textContent = "请输入 API Key";
        errBox.classList.remove("hidden");
        return;
      }
      try {
        await apiFetch("/v1/sso/keys/bind", {
          method: "POST",
          body: JSON.stringify({ api_key: apiKey }),
        });
        input.value = "";
        toast("API Key 绑定成功", "ok");
        await refreshAll();
      } catch (err) {
        errBox.textContent = err.message || "绑定失败";
        errBox.classList.remove("hidden");
      }
    });

    document.addEventListener("click", async (ev) => {
      const jumpTarget = ev.target.closest("[data-jump-tab]");
      if (jumpTarget) {
        switchTab(jumpTarget.dataset.jumpTab);
        return;
      }
      const closeTarget = ev.target.closest("[data-close-modal]");
      if (closeTarget) {
        closeModal(closeTarget.dataset.closeModal);
        return;
      }

      const btn = ev.target.closest("[data-action]");
      if (!btn) return;
      const action = btn.dataset.action;

      try {
        if (action === "rename-self-key") {
          const keyId = btn.dataset.keyId;
          const current = (state.selfKeys || []).find((k) => k.id === keyId);
          const nextName = window.prompt("请输入新的 Key 名称：", current ? current.name : "");
          if (!nextName || !nextName.trim()) return;
          await apiFetch(`/v1/sso/keys/${encodeURIComponent(keyId)}`, {
            method: "PATCH",
            body: JSON.stringify({ name: nextName.trim() }),
          });
          toast("已重命名", "ok");
          await Promise.all([loadSelfKeys(), loadAdminKeys()]);
        } else if (action === "toggle-self-key") {
          const keyId = btn.dataset.keyId;
          const isEnabled = btn.dataset.enabled === "1";
          await apiFetch(`/v1/sso/keys/${encodeURIComponent(keyId)}`, {
            method: "PATCH",
            body: JSON.stringify({ enabled: !isEnabled }),
          });
          toast(isEnabled ? "已禁用 Key" : "已启用 Key", "ok");
          await Promise.all([loadMeAndOverview(), loadSelfKeys(), loadAdminKeys()]);
        } else if (action === "revoke-self-key") {
          const keyId = btn.dataset.keyId;
          if (!window.confirm("吊销后无法恢复，且排队中任务会被自动取消。确认吊销？")) return;
          const res = await apiFetch(`/v1/sso/keys/${encodeURIComponent(keyId)}/revoke`, { method: "POST" });
          toast(`Key 已吊销（同时取消排队任务 ${res.canceled_queued_jobs || 0} 个）`, "ok");
          await refreshAll();
        } else if (action === "view-job") {
          const job = await apiFetch(`/v1/sso/jobs/${encodeURIComponent(btn.dataset.jobId)}`);
          renderJobDetailModal(job);
        } else if (action === "cancel-job") {
          if (!window.confirm("确认取消该任务？")) return;
          await apiFetch(`/v1/sso/jobs/${encodeURIComponent(btn.dataset.jobId)}/cancel`, { method: "POST" });
          toast("已发送取消请求", "ok");
          await Promise.all([loadUserJobs(), loadAdminJobs()]);
        } else if (action === "admin-cancel-job") {
          if (!window.confirm("确认取消该任务？")) return;
          await apiFetch(`/v1/sso/admin/jobs/${encodeURIComponent(btn.dataset.jobId)}/cancel`, { method: "POST" });
          toast("已发送取消请求", "ok");
          await Promise.all([loadUserJobs(), loadAdminJobs()]);
        } else if (action === "user-jobs-prev") {
          await loadUserJobs(Math.max(0, state.jobs.offset - PAGE_SIZE));
        } else if (action === "user-jobs-next") {
          await loadUserJobs(state.jobs.offset + PAGE_SIZE);
        } else if (action === "admin-jobs-prev") {
          await loadAdminJobs(Math.max(0, state.adminJobs.offset - PAGE_SIZE));
        } else if (action === "admin-jobs-next") {
          await loadAdminJobs(state.adminJobs.offset + PAGE_SIZE);
        } else if (action === "admin-edit-key") {
          openAdminEditKeyModal(btn.dataset.keyId);
        } else if (action === "admin-reset-usage") {
          if (!state.me.user.is_admin || !window.confirm("确认清零该 Key 的用量？")) return;
          await apiFetch(`/v1/sso/admin/keys/${encodeURIComponent(btn.dataset.keyId)}/reset-usage`, {
            method: "POST",
          });
          toast("已清零该 Key 用量", "ok");
          await Promise.all([loadMeAndOverview(), loadSelfKeys(), loadAdminKeys()]);
        } else if (action === "admin-revoke-key") {
          if (!window.confirm("确认吊销该 Key？")) return;
          const res = await apiFetch(`/v1/sso/admin/keys/${encodeURIComponent(btn.dataset.keyId)}/revoke`, {
            method: "POST",
          });
          toast(`已吊销（取消排队任务 ${res.canceled_queued_jobs || 0} 个）`, "ok");
          await refreshAll();
        } else if (action === "start-ct") {
          const cid = btn.dataset.ctId;
          btn.disabled = true;
          try {
            await apiFetch(`/v1/sso/containers/${encodeURIComponent(cid)}/start`, { method: "POST" });
            toast("容器已启动", "ok");
            await Promise.all([
              loadMeAndOverview(),
              loadUserContainers(),
              ...(state.me && state.me.user.is_admin ? [loadAdminContainers(), loadAdminAudit(0)] : []),
            ]);
          } finally {
            btn.disabled = false;
          }
        } else if (action === "stop-ct") {
          const cid = btn.dataset.ctId;
          if (!window.confirm("确认停止该容器？")) return;
          btn.disabled = true;
          try {
            await apiFetch(`/v1/sso/containers/${encodeURIComponent(cid)}/stop`, { method: "POST" });
            toast("容器已停止", "ok");
            await Promise.all([
              loadMeAndOverview(),
              loadUserContainers(),
              ...(state.me && state.me.user.is_admin ? [loadAdminContainers(), loadAdminAudit(0)] : []),
            ]);
          } finally {
            btn.disabled = false;
          }
        } else if (action === "prompt-destroy-ct") {
          openDestroyContainerModal(btn.dataset.ctId, btn.dataset.ctName);
        } else if (action === "view-ct-logs") {
          await openContainerLogsModal(btn.dataset.ctId, btn.dataset.ctName);
        } else if (action === "user-containers-prev") {
          await loadUserContainers(Math.max(0, state.containers.offset - PAGE_SIZE));
        } else if (action === "user-containers-next") {
          await loadUserContainers(state.containers.offset + PAGE_SIZE);
        } else if (action === "admin-containers-prev") {
          await loadAdminContainers(Math.max(0, state.adminContainers.offset - PAGE_SIZE));
        } else if (action === "admin-containers-next") {
          await loadAdminContainers(state.adminContainers.offset + PAGE_SIZE);
        } else if (action === "admin-audit-prev") {
          await loadAdminAudit(Math.max(0, state.adminAudit.offset - PAGE_SIZE));
        } else if (action === "admin-audit-next") {
          await loadAdminAudit(state.adminAudit.offset + PAGE_SIZE);
        }
      } catch (err) {
        toast(err.message || "操作失败", "error");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    refreshAll();
  });
})();
