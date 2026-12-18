# 训练任务 API（assoc-skip-routing / daydreamer-ai）

本 API 将 `daydreamer-ai/assoc-skip-routing` 的 `scripts/train.py`、`scripts/train_retriever.py`、`scripts/probe.py` 包装为受管训练作业：

- 客户端只提交 recipe 与资产名称/ID，不提交本地路径、CLI 参数或可执行脚本。
- 作业复用现有单 GPU FIFO 租约与 GPU 秒配额，与 Blender、ComfyUI、Ollama 推理互斥，按实际持有租约时间计费。
- 运行在固定白名单训练镜像内，`--network none`、非 root 用户、模型/数据/探针/待恢复 checkpoint 只读挂载、输出目录配额限制、无 docker socket。
- 支持 `assoc_train` 与 `assoc_retriever` 的 checkpoint 恢复；恢复时服务端强制校验 runtime、模型/数据/探针哈希与全部脚本 settings 字段一致，目标步数/轮数必须严格大于 checkpoint 记录，并生成新作业与新空输出目录。

## 启用与前置准备

```dotenv
TRAINING_ENABLED=true
TRAINING_RUNTIME_PROFILE=cuda-assoc-v1
TRAINING_DEVICE=cuda
TRAINING_IMAGE=your-registry/assoc-skip-routing:locked
TRAINING_GPUS=all
TRAINING_PROJECT_DIR=/opt/gpu-gateway/training/project
TRAINING_MODELS_DIR=/opt/gpu-gateway/training/models
TRAINING_DATASETS_DIR=/opt/gpu-gateway/training/datasets
TRAINING_MAX_RUNTIME_SECONDS=3600
TRAINING_MAX_CHECKPOINT_BYTES=4294967296
TRAINING_MAX_OUTPUT_BYTES=17179869184
```

1. `TRAINING_PROJECT_DIR` 指向只读挂载进容器的 `assoc-skip-routing` 项目目录，至少包含 `scripts/train.py`、`scripts/train_retriever.py`、`scripts/probe.py` 与 `src/assoc_skip_routing/`。
2. `TRAINING_IMAGE` 需预装目标 CUDA 版 PyTorch、`transformers==5.27.1`、`tokenizers==0.23.3`、`safetensors`、`numpy` 等 `requirements-gpu.txt` 依赖，并保证 `python` 在 PATH 中；镜像由管理员维护，不通过 API 拉取或修改。
   训练容器由网关强制设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`USE_HUB_KERNELS=NO` 并禁用网络，不依赖 Hugging Face Hub 在线内核或缓存。
3. 将模型目录放到 `TRAINING_MODELS_DIR/<name>/`，需含 `config.json`、`generation_config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`，`config.json` 的 `model_type` 必须为 `qwen3`。
4. 将数据集目录放到 `TRAINING_DATASETS_DIR/<name>/`，含 `manifest.json` 及 `train.jsonl`、`validation.jsonl`（可在 manifest 中声明 `test`），manifest 每个 split 需提供 `rows` 与 `sha256`；登记时会校验哈希、行数与每行 JSON 字段（`prompt`、`answer`、`task`、非负整数 `route_hint`）。
5. 训练镜像/项目与资产就绪后，用管理员 Key 调用 `POST /v1/admin/training/assets` 登记资产。
6. 旧作业与产物暂不参与现有 7 天任务记录清理 / 24 小时渲染产物清理，需管理员按磁盘情况处理。

## 权限

- Bearer API Key 需要 `training` scope（`admin` 自动具备）。普通 SSO 用户自建 Key 不允许申请 `training`；管理员可通过 admin 接口为 Key 添加该 scope。
- 作业、指标、日志、artifacts、checkpoint 与取消接口仅允许任务所属 Key 或 `admin` Key 访问。
- 资产登记与管理接口仅允许 `admin` Key。

## 能力与管理员资产接口

```text
GET  /v1/training/capabilities                     # 当前 runtime、限额、recipe JSON schema、已登记资产
POST /v1/admin/training/assets                     # 登记模型或数据集：{"kind":"model|dataset","name":"..."}
GET  /v1/admin/training/assets?kind=model|dataset  # 列出已登记资产
GET  /v1/admin/training/jobs?key_id=&status=&limit=&offset=
```

示例：

```bash
curl -sS https://gpu.example.com/v1/admin/training/assets \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"kind":"model","name":"qwen3-0.6b"}'
curl -sS https://gpu.example.com/v1/admin/training/assets \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"kind":"dataset","name":"assoc-skip-routing-v1"}'
```

## 作业接口

```text
POST /v1/training/jobs                               # 202，提交作业
GET  /v1/training/jobs?status=&limit=&offset=        # 当前 Key 的训练作业列表
GET  /v1/training/jobs/{job_id}                      # 状态、training 详情、progress、checkpoints
GET  /v1/training/jobs/{job_id}/metrics?offset=&limit= # metrics.jsonl 分页事件
GET  /v1/training/jobs/{job_id}/logs?tail=200        # train.log 末尾日志
GET  /v1/training/jobs/{job_id}/checkpoints          # 已登记的可恢复 checkpoint
GET  /v1/training/jobs/{job_id}/artifacts            # 输出文件列表与 checkpoints
GET  /v1/training/jobs/{job_id}/artifacts.zip        # 打包下载输出
GET  /v1/training/jobs/{job_id}/artifacts/{name}     # 单文件下载
POST /v1/training/jobs/{job_id}/cancel               # 取消排队/运行中作业（保留已写出的 checkpoint）
```

提交请求公共字段：

```json
{
  "kind": "assoc_train",
  "base_model": "qwen3-0.6b",
  "dataset": "assoc-skip-routing-v1",
  "recipe": {},
  "resume_checkpoint_id": null,
  "timeout_seconds": 1800,
  "runtime": "cuda-assoc-v1"
}
```

- `runtime` 可省略，仅允许等于当前 `TRAINING_RUNTIME_PROFILE`。
- `timeout_seconds` 可省略（默认 `TRAINING_MAX_RUNTIME_SECONDS`），不能超过该上限；执行时仍会被 Key 的 `max_call_seconds` 与剩余 GPU 秒配额进一步限制。
- `recipe` 字段/默认值/范围以 `GET /v1/training/capabilities` 中对应 schema 为准，组合约束与脚本 argparse 校验保持一致。

### `assoc_train`

```bash
curl -sS https://gpu.example.com/v1/training/jobs \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{
    "kind": "assoc_train",
    "base_model": "qwen3-0.6b",
    "dataset": "assoc-skip-routing-v1",
    "recipe": {
      "steps": 1000, "warmup_steps": 50, "batch_size": 2,
      "eval_every": 100, "eval_size": 100, "calibration_size": 100,
      "max_length": 128, "seed": 1234,
      "router_supervision": "oracle", "oracle_mode": "replacement",
      "oracle_weight": 1.0, "policy_weight": 0.01, "oracle_min_gain": 0.0,
      "oracle_refresh_every": 0,
      "max_skip_mlp": 2, "assoc_stride": 3, "max_trigger_tokens": 4,
      "router_lr": 0.0005, "film_lr": 0.0001, "clip": 1.0
    }
  }'
```

- 默认走冻结主干 + router/FiLM 训练，对应 `scripts/train.py`。
- `tiny=true` 时不传 `base_model`（随机小模型 + 字节编码，仅用于机制/流程测试）。
- `train_backbone=true` 仅支持 `tiny=true`（脚本当前不支持 Qwen3 主干续训），`no_routing=true` 还需要 `tiny=true`、`train_backbone=true`、`warmup_steps=0`。
- `max_trigger_tokens` 支持 `null`、非负整数、`{"block": cap|null}` 对象；对象键必须命中当前模型深度/stride 下的活跃 block。
- 恢复：传 `resume_checkpoint_id`（来自 `training.checkpoints[].id`），新作业 `steps` 必须大于 checkpoint 记录步数；除 `steps`/`eval_every`/`eval_size` 外其他 settings 必须与父作业完全一致。

### `assoc_retriever`

```bash
curl -sS https://gpu.example.com/v1/training/jobs \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{
    "kind": "assoc_retriever",
    "probe_job_id": "prb_xxxxxxxxxxxxxxxx",
    "recipe": {
      "mode": "replacement", "hidden": 0, "temperature": 0.0,
      "epochs": 20, "batch_size": 64, "lr": 0.001, "seed": 1234
    }
  }'
```

- `probe_job_id` 必须是同 Key 或 admin Key 提交且已成功完成的 `assoc_probe` 作业；服务端校验 `manifest.json`、`features.pt`、`oracle-targets.jsonl` 与 `summary.json` 的声明哈希一致。
- 恢复：新作业传入 `resume_checkpoint_id`，其余 recipe/probe 必须一致，`epochs` 必须大于 checkpoint 记录轮数。
- 不接受 `base_model` / `dataset`。

### `assoc_probe`

```bash
curl -sS https://gpu.example.com/v1/training/jobs \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{
    "kind": "assoc_probe",
    "base_model": "qwen3-0.6b",
    "dataset": "assoc-skip-routing-v1",
    "recipe": {
      "sequences": 100, "tokens_per_sequence": 2, "natural": false,
      "batch_size": 4, "max_length": 128, "window": 8, "radius": 3,
      "strides": [3], "bootstrap": 500, "min_gain": 0.0, "seed": 1234
    }
  }'
```

- 对应 `scripts/probe.py`，不更新权重，不需要 checkpoint 恢复（传入 `resume_checkpoint_id` 返回 `400`）。
- `blocks` 与 `strides` 二选一；不指定时默认 `strides=[3]`。
- 产出的输出目录直接作为 `assoc_retriever` 的 `probe_job_id` 输入。

## 恢复与错误码

恢复时服务端核对：

- checkpoint 必须由本服务训练作业登记（无任意 `.pt` 上传入口），`schema_version` 与任务类型匹配，文件哈希/大小未变化。
- 训练 settings 精确比较（模型/数据/探针哈希、device/dtype、runtime profile、超参、种子等；`steps`/`epochs` 目标总量除外）。
- 新作业使用新的空输出目录，记录 `lineage` 与 `training.resume` 指向父作业/父 checkpoint。

常见错误：

| HTTP | code | 说明 |
|---|---|---|
| 503 | `training_disabled` | `TRAINING_ENABLED=false` |
| 403 | `insufficient_scope` | Key 缺少 `training` scope |
| 400 | `invalid_recipe` | recipe 字段/组合校验失败 |
| 400 | `invalid_timeout` / `unsupported_runtime` | 超时上限或 runtime 不匹配 |
| 404 | `base_model_not_found` / `dataset_not_found` / `probe_not_found` / `checkpoint_not_found` | 资产或 checkpoint 不存在/无权限 |
| 409 | `probe_not_ready` / `probe_integrity_error` | 探针任务未成功或产物哈希不一致 |
| 409 | `resume_incompatible` / `resume_not_advancing` / `checkpoint_integrity_error` | 恢复配置不一致、目标步数未增加或 checkpoint 文件异常 |
| 409 | `asset_integrity_error` | 已登记资产文件缺失或大小/manifest 变化 |
| 409 | `conflict` | 对终态作业取消 |

## 自定义训练脚本（kind=custom）

除内置 `assoc_train` / `assoc_retriever` / `assoc_probe` 外，现在支持上传自定义 Python 训练脚本并以 `kind="custom"` 提交任务：

```text
POST   /v1/training/scripts          # multipart/form-data：file（.py 或 .zip/.tar.gz/.tgz）、可选 name/entrypoint/description
GET    /v1/training/scripts          # 列出当前 Key 上传的脚本（admin 可见全部）
GET    /v1/training/scripts/{id}     # 查看脚本信息与文件清单
DELETE /v1/training/scripts/{id}     # 删除脚本及其托管文件
GET    /v1/training/jobs/{job_id}/result  # 聚合返回状态、exit_code、summary、metrics、artifacts、log_tail
```

- 都需要 `training` scope；上传受 Key 的 `max_upload_bytes` 限制，归档沿用安全解包（拒绝路径穿越/符号链接/加密包，文件数受 `TRANSFER_ARCHIVE_MAX_FILES` 约束）。
- 单个 `.py` 默认以文件本身为入口；归档包含多个 `.py` 时必须通过表单字段 `entrypoint`（相对路径，如 `pkg/main.py`）指定入口。上传后服务端保存文件清单与 SHA-256，提交任务时会重新校验并快照到该作业目录。
- 提交自定义任务的请求示例：

```json
{
  "kind": "custom",
  "script_id": "scr_xxxxxxxxxxxxxxxx",
  "script_args": ["--steps", "50", "--lr", "0.001"],
  "recipe": {"seed": 1234},
  "base_model": "qwen3-0.6b",
  "dataset": "assoc-skip-routing-v1",
  "timeout_seconds": 1800
}
```

- 运行方式：脚本快照只读挂载到容器 `/training/custom`（工作目录），同时保留 `/training/project:ro`；`python -u <entrypoint> <script_args...>` 执行。`base_model`/`dataset` 可选，若提供则分别只读挂载到 `/training/model`、`/training/data`。环境变量提供 `TRAINING_KIND=custom`、`TRAINING_OUTPUT_DIR=/training/output`、`TRAINING_RECIPE_JSON=<recipe 的紧凑 JSON>`，以及可选 `TRAINING_MODEL_DIR`、`TRAINING_DATA_DIR`。`recipe` 必须是有限 JSON 对象且序列化不超过 16 KiB。`custom` 不支持 `probe_job_id` 与 `resume_checkpoint_id`。
- 结果返回：脚本把产物写到 `/training/output`；正常退出（exit code 0）即任务 `succeeded`，`summary.json` 可选。`GET /v1/training/jobs/{job_id}` 的 `training.result` 以及独立的 `/result` 接口会返回 `exit_code`、`returncode`、`guard_reason`、解析后的 `summary.json`、进度摘要、产物/checkpoint 列表与日志尾部；产物下载、日志、取消等接口与内置作业一致。任务失败时仍保留日志与已写出的 `output` 产物。

## 当前能力边界

- 训练产出是项目内部 PyTorch checkpoint（`checkpoint-*.pt`），包含 router/FiLM（或 tiny 主干）与优化器/随机状态；不是可直接部署到 Ollama/llama.cpp 的 GGUF 或标准 HF 权重。
- `scripts/train.py` 当前只支持冻结 Qwen3 主干训练 router/FiLM；`--train-backbone` 仅支持 `tiny`，Qwen3-0.6B 主干续训尚未接入。
- 训练作业默认不自动清理输出目录/checkpoint，避免误删可恢复产物；需按磁盘容量管理。
