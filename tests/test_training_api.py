from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.backends.training import (
    DockerTrainingRunner,
    TrainingRunnerResult,
    TrainingRunRequest,
    build_training_cli_args,
)
from app.config import Settings, load_settings, reset_settings_cache
from app.db import Database
from app.main import create_app
from tests.conftest import make_key


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeTrainingRunner:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.hang = False
        self.cleaned = 0

    async def cleanup_orphans(self) -> None:
        self.cleaned += 1

    async def run(
        self,
        request: TrainingRunRequest,
        *,
        timeout_seconds: int,
        cancel_event: asyncio.Event,
    ) -> TrainingRunnerResult:
        self.calls.append(
            {
                "job_id": request.job_id,
                "kind": request.kind,
                "recipe": dict(request.recipe),
                "device": request.device,
                "model_dir": str(request.model_dir) if request.model_dir else None,
                "data_dir": str(request.data_dir) if request.data_dir else None,
                "probe_dir": str(request.probe_dir) if request.probe_dir else None,
                "resume_exists": (
                    request.resume_checkpoint.is_file() if request.resume_checkpoint else None
                ),
                "resume_name": (request.resume_checkpoint.name if request.resume_checkpoint else None),
                "output_dir": str(request.output_dir),
                "script_dir": str(request.script_dir) if request.script_dir else None,
                "entrypoint": request.entrypoint,
                "script_args": list(request.script_args),
                "script_sha256": request.script_sha256,
            }
        )
        if self.hang:
            await cancel_event.wait()
            (request.work_dir / "train.log").write_text("canceled from fake runner\n", encoding="utf-8")
            return TrainingRunnerResult(returncode=None, guard_reason="canceled")

        output = request.output_dir
        output.mkdir(parents=True, exist_ok=True)
        (request.work_dir / "train.log").write_text(
            f"fake training kind={request.kind} recipe={json.dumps(request.recipe, sort_keys=True)}\n",
            encoding="utf-8",
        )
        if request.kind == "assoc_train":
            steps = int(request.recipe["steps"])
            events = [
                {"event": "start", "steps": steps},
                {"event": "train", "step": steps, "task_ce": 0.5},
                {"event": "validation", "step": steps, "scores": {"all": {"ce": 0.4}}, "greedy_trigger_rate": 0.1},
                {"event": "checkpoint", "step": steps, "filename": f"checkpoint-{steps}.pt"},
            ]
            (output / "metrics.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
            )
            (output / f"checkpoint-{steps}.pt").write_bytes(
                json.dumps({"kind": "assoc_train", "step": steps}).encode("utf-8")
            )
            (output / "manifest.json").write_text(json.dumps({"steps": steps}) + "\n", encoding="utf-8")
            (output / "summary.json").write_text(
                json.dumps({"status": "ok", "steps": steps, "last_checkpoint": f"checkpoint-{steps}.pt"}) + "\n",
                encoding="utf-8",
            )
        elif request.kind == "assoc_retriever":
            epoch = int(request.recipe["epochs"])
            filename = f"checkpoint-{epoch % 2}.pt"
            events = [
                {"event": "start", "epochs": epoch},
                {"event": "train", "epoch": epoch, "loss": 0.25},
                {"event": "checkpoint", "epoch": epoch, "filename": filename},
            ]
            (output / "metrics.jsonl").write_text(
                "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
            )
            (output / filename).write_bytes(
                json.dumps({"kind": "assoc_retriever", "epoch": epoch}).encode("utf-8")
            )
            (output / "manifest.json").write_text(json.dumps({"epochs": epoch}) + "\n", encoding="utf-8")
            (output / "summary.json").write_text(
                json.dumps({"status": "ok", "epochs": epoch, "last_checkpoint": filename}) + "\n",
                encoding="utf-8",
            )
        elif request.kind == "custom":
            (output / "output.txt").write_text(
                f"custom:{json.dumps(request.recipe, sort_keys=True)}\n", encoding="utf-8"
            )
            (output / "summary.json").write_text(
                json.dumps({"status": "ok", "custom": True, "recipe": request.recipe}) + "\n",
                encoding="utf-8",
            )
        elif request.kind == "assoc_probe":
            (output / "manifest.json").write_text(
                json.dumps(
                    {
                        "depth": 4,
                        "samples": [{"seq_id": 0, "position": 0, "split": "cal", "task": "recall"}],
                        "settings": {"radius": request.recipe.get("radius", 3)},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (output / "features.pt").write_bytes(b"FAKE-FEATURES")
            (output / "oracle-targets.jsonl").write_text('{"seq_id":0}\n', encoding="utf-8")
            hashes = {
                name: _sha(output / name)
                for name in ("manifest.json", "features.pt", "oracle-targets.jsonl")
            }
            (output / "summary.json").write_text(
                json.dumps({"status": "ok", "hashes": hashes}) + "\n", encoding="utf-8"
            )
            (output / "metrics.jsonl").write_text(
                json.dumps({"event": "start", "kind": "probe"}) + "\n", encoding="utf-8"
            )
        return TrainingRunnerResult(returncode=0)


@pytest.fixture()
def training_ctx(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRAINING_ENABLED", "true")
    monkeypatch.setenv("TRAINING_RUNTIME_PROFILE", "test-cuda-v1")
    monkeypatch.setenv("TRAINING_DEVICE", "cuda")
    monkeypatch.setenv("TRAINING_MAX_RUNTIME_SECONDS", "120")
    reset_settings_cache()
    cfg = load_settings()
    runner = FakeTrainingRunner()
    app = create_app(cfg, training_runner=runner)
    with TestClient(app) as tc:
        db: Database = tc.app.state.db
        admin_rec, admin_token = make_key(
            db, name="admin", scopes=["admin"], gpu_seconds_limit=None, max_call_seconds=120
        )
        key_rec, key_token = make_key(
            db, name="trainer", scopes=["training"], gpu_seconds_limit=1000, max_call_seconds=120
        )
        other_rec, other_token = make_key(
            db, name="other", scopes=["training"], gpu_seconds_limit=1000, max_call_seconds=120
        )
        no_scope_rec, no_scope_token = make_key(
            db, name="no-scope", scopes=["blender"], gpu_seconds_limit=1000
        )
        _create_assets(cfg)
        yield {
            "cfg": cfg,
            "tc": tc,
            "db": db,
            "runner": runner,
            "admin": {"Authorization": f"Bearer {admin_token}"},
            "trainer": {"Authorization": f"Bearer {key_token}"},
            "other": {"Authorization": f"Bearer {other_token}"},
            "no_scope": {"Authorization": f"Bearer {no_scope_token}"},
            "key": key_rec,
            "other_key": other_rec,
        }
    reset_settings_cache()


def _create_assets(cfg: Settings) -> None:
    model_dir = cfg.resolved_training_models_dir / "qwen3-test"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "num_hidden_layers": 4, "hidden_size": 32}),
        encoding="utf-8",
    )
    (model_dir / "generation_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"FAKE-MODEL-WEIGHTS")
    (model_dir / "tokenizer.json").write_bytes(b"FAKE-TOKENIZER")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    dataset_dir = cfg.resolved_training_datasets_dir / "assoc-test"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [
        {"task": "recall", "prompt": f"p{i}", "answer": "a", "route_hint": 1}
        for i in range(20)
    ]
    val_rows = [
        {"task": "recall", "prompt": f"v{i}", "answer": "a", "route_hint": 1}
        for i in range(5)
    ]
    (dataset_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    (dataset_dir / "validation.jsonl").write_text(
        "\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8"
    )
    manifest = {
        "format": 1,
        "seed": 1234,
        "splits": {
            "train": {"rows": len(train_rows), "sha256": _sha(dataset_dir / "train.jsonl")},
            "validation": {"rows": len(val_rows), "sha256": _sha(dataset_dir / "validation.jsonl")},
        },
    }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _register_assets(ctx: dict[str, Any]) -> None:
    tc: TestClient = ctx["tc"]
    admin = ctx["admin"]
    r = tc.post(
        "/v1/admin/training/assets",
        headers=admin,
        json={"kind": "model", "name": "qwen3-test"},
    )
    assert r.status_code == 201, r.text
    data = r.json()
    assert data["metadata"]["depth"] == 4
    assert data["metadata"]["hidden_size"] == 32
    r = tc.post(
        "/v1/admin/training/assets",
        headers=admin,
        json={"kind": "dataset", "name": "assoc-test"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["metadata"]["splits"]["train"]["rows"] == 20


def _wait_terminal(tc: TestClient, headers: dict[str, str], job_id: str) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for _ in range(150):
        resp = tc.get(f"/v1/training/jobs/{job_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        if payload["status"] in ("succeeded", "failed", "canceled", "timed_out"):
            return payload
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish: {payload}")


def _train_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "kind": "assoc_train",
        "base_model": "qwen3-test",
        "dataset": "assoc-test",
        "recipe": {
            "steps": 10,
            "warmup_steps": 2,
            "batch_size": 1,
            "eval_every": 5,
            "eval_size": 5,
            "calibration_size": 2,
            "max_length": 64,
            "max_trigger_tokens": 4,
        },
    }
    for k, v in overrides.items():
        if k == "recipe":
            body["recipe"].update(v)
        elif k in ("steps", "batch_size"):
            body["recipe"][k] = v
        else:
            body[k] = v
    return body


def test_training_disabled_scope_and_asset_registration(training_ctx: dict[str, Any], settings: Settings) -> None:
    tc: TestClient = training_ctx["tc"]
    assert tc.get("/v1/training/capabilities", headers=training_ctx["trainer"]).status_code == 200
    r = tc.post("/v1/training/jobs", headers=training_ctx["no_scope"], json=_train_body())
    assert r.status_code == 403 and r.json()["error"]["code"] == "insufficient_scope"

    disabled_cfg = replace(training_ctx["cfg"], training_enabled=False)
    disabled_app = create_app(disabled_cfg, training_runner=training_ctx["runner"])
    with TestClient(disabled_app) as dtc:
        r = dtc.get("/v1/training/capabilities", headers=training_ctx["trainer"])
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "training_disabled"

    _register_assets(training_ctx)
    caps = tc.get("/v1/training/capabilities", headers=training_ctx["trainer"]).json()
    assert [m["name"] for m in caps["base_models"]] == ["qwen3-test"]
    assert [d["name"] for d in caps["datasets"]] == ["assoc-test"]
    assert caps["runtime"]["profile"] == "test-cuda-v1"
    assert caps["resume_supported"] == ["assoc_train", "assoc_retriever"]

    # Missing required model file should reject registration.
    bad_dir = training_ctx["cfg"].resolved_training_models_dir / "broken"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    r = tc.post(
        "/v1/admin/training/assets",
        headers=training_ctx["admin"],
        json={"kind": "model", "name": "broken"},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_asset"

    listed = tc.get("/v1/admin/training/assets", headers=training_ctx["admin"]).json()
    assert {item["name"] for item in listed["items"]} == {"qwen3-test", "assoc-test"}

    r = tc.post(
        "/v1/training/jobs",
        headers=training_ctx["trainer"],
        json=_train_body(base_model="missing-model"),
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "base_model_not_found"
    r = tc.post(
        "/v1/training/jobs",
        headers=training_ctx["trainer"],
        json=_train_body(base_model="qwen3-test", dataset="missing"),
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "dataset_not_found"


def test_training_job_lifecycle_artifacts_resume_and_validation(training_ctx: dict[str, Any]) -> None:
    tc: TestClient = training_ctx["tc"]
    runner: FakeTrainingRunner = training_ctx["runner"]
    trainer = training_ctx["trainer"]
    admin = training_ctx["admin"]
    _register_assets(training_ctx)

    # Recipe / request validation.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(recipe={"no_routing": True, "train_backbone": True, "tiny": True}),
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_recipe"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(recipe={"warmup_steps": 11, "steps": 10}),
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_recipe"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(recipe={"max_trigger_tokens": {"2": 1}}),
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_recipe"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(recipe={"tiny": True, "train_backbone": True, "no_routing": True, "warmup_steps": 0}),
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    r = tc.post("/v1/training/jobs", headers=trainer, json=_train_body(timeout_seconds=121))
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_timeout"
    r = tc.post("/v1/training/jobs", headers=trainer, json=_train_body(runtime="other-runtime"))
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_runtime"

    # Submit full train job.
    r = tc.post("/v1/training/jobs", headers=trainer, json=_train_body())
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    assert job_id.startswith("trn_")
    assert r.json()["kind"] == "assoc_train"
    job = _wait_terminal(tc, trainer, job_id)
    assert job["status"] == "succeeded", job
    assert job["gpu_seconds"] >= 1
    training = job["training"]
    assert training["kind"] == "assoc_train"
    assert training["base_model"] == "qwen3-test"
    assert training["dataset"] == "assoc-test"
    assert training["runtime"] == "test-cuda-v1"
    assert training["progress"]["last_train"]["step"] == 10
    assert len(training["checkpoints"]) == 1
    ckpt = training["checkpoints"][0]
    assert ckpt["filename"] == "checkpoint-10.pt"
    assert ckpt["step_or_epoch"] == 10
    assert training["last_checkpoint"]["id"] == ckpt["id"]
    assert runner.calls[-1]["kind"] == "assoc_train"
    assert Path(runner.calls[-1]["model_dir"]).name == "qwen3-test"
    assert Path(runner.calls[-1]["data_dir"]).name == "assoc-test"
    assert Path(runner.calls[-1]["output_dir"]).name == "output"

    names = {a["name"] for a in job["artifacts"]}
    assert {"metrics.jsonl", "summary.json", "manifest.json", "checkpoint-10.pt"}.issubset(names)

    metrics = tc.get(f"/v1/training/jobs/{job_id}/metrics?offset=0&limit=2", headers=trainer).json()
    assert metrics["total"] == 4
    assert len(metrics["events"]) == 2
    assert metrics["truncated"] is True
    logs = tc.get(f"/v1/training/jobs/{job_id}/logs?tail=5", headers=trainer).json()
    assert "fake training kind=assoc_train" in logs["text"]
    ckpts = tc.get(f"/v1/training/jobs/{job_id}/checkpoints", headers=trainer).json()
    assert ckpts["checkpoints"][0]["id"] == ckpt["id"]

    dl = tc.get(f"/v1/training/jobs/{job_id}/artifacts/checkpoint-10.pt", headers=trainer)
    assert dl.status_code == 200 and b"assoc_train" in dl.content
    bundle = tc.get(f"/v1/training/jobs/{job_id}/artifacts.zip", headers=trainer)
    assert bundle.status_code == 200 and bundle.content[:2] == b"PK"

    # Other keys cannot read or cancel.
    assert tc.get(f"/v1/training/jobs/{job_id}", headers=training_ctx["other"]).status_code == 403
    assert tc.post(f"/v1/training/jobs/{job_id}/cancel", headers=training_ctx["other"]).status_code == 403

    # Resume with a higher total step succeeds but creates a new job and output directory.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(steps=15, resume_checkpoint_id=ckpt["id"]),
    )
    assert r.status_code == 202, r.text
    resume_id = r.json()["id"]
    assert resume_id != job_id
    resumed = _wait_terminal(tc, trainer, resume_id)
    assert resumed["status"] == "succeeded", resumed
    assert resumed["training"]["resume"]["checkpoint_id"] == ckpt["id"]
    assert resumed["training"]["resume"]["parent_job_id"] == job_id
    assert resumed["training"]["resume"]["parent_step_or_epoch"] == 10
    assert runner.calls[-1]["resume_exists"] is True
    assert runner.calls[-1]["resume_name"] == "checkpoint-10.pt"
    assert resumed["training"]["checkpoints"][0]["step_or_epoch"] == 15
    assert resumed["id"] != job_id

    # Resume validations.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(steps=15, batch_size=2, resume_checkpoint_id=ckpt["id"]),
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "resume_incompatible"
    assert "batch_size" in r.json()["error"]["message"]
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(steps=10, resume_checkpoint_id=ckpt["id"]),
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "resume_not_advancing"
    r = tc.post(
        "/v1/training/jobs",
        headers=training_ctx["other"],
        json=_train_body(steps=15, resume_checkpoint_id=ckpt["id"]),
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "checkpoint_not_found"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json=_train_body(steps=15, resume_checkpoint_id="tckpt_missing"),
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "checkpoint_not_found"

    # Admin sees training jobs; training jobs are exempt from normal 7d/24h cleanup.
    admin_jobs = tc.get("/v1/admin/training/jobs", headers=admin).json()
    assert admin_jobs["total"] >= 2
    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat(timespec="seconds")
    db: Database = training_ctx["db"]
    db.update_job(job_id, finished_at=old_ts)
    assert tc.app.state.job_manager.cleanup_expired_jobs() == 0
    assert tc.app.state.job_manager.cleanup_expired_artifacts(
        now=datetime.now(timezone.utc) + timedelta(days=31)
    ) == 0
    stored_job = db.get_job(job_id)
    assert stored_job is not None
    assert (Path(stored_job.work_dir) / "output" / "checkpoint-10.pt").is_file()

    # CLI argument mapping mirrors script flags.
    last_request = TrainingRunRequest(
        job_id="trn_x",
        kind="assoc_train",
        work_dir=Path("/tmp/w"),
        output_dir=Path("/tmp/w/output"),
        state_dir=Path("/tmp/w/state"),
        project_dir=Path("/tmp/p"),
        model_dir=Path("/tmp/model"),
        data_dir=Path("/tmp/data"),
        probe_dir=None,
        resume_checkpoint=Path("/tmp/resume.pt"),
        recipe={**runner.calls[-1]["recipe"]},
        device="cuda",
        runtime_profile="test-cuda-v1",
    )
    argv = build_training_cli_args(last_request)
    assert argv[0] == "scripts/train.py"
    assert "--model-dir" in argv and "--data" in argv and "--resume" in argv
    assert argv[argv.index("--warmup-steps") + 1] == "2"
    assert argv[argv.index("--policy-weight") + 1] == "0.01"


def test_probe_and_retriever_resume_and_cancel(training_ctx: dict[str, Any]) -> None:
    tc: TestClient = training_ctx["tc"]
    runner: FakeTrainingRunner = training_ctx["runner"]
    trainer = training_ctx["trainer"]
    _register_assets(training_ctx)

    # Probe job required by retriever.
    probe_body = {
        "kind": "assoc_probe",
        "base_model": "qwen3-test",
        "dataset": "assoc-test",
        "recipe": {"sequences": 4, "tokens_per_sequence": 2, "batch_size": 1, "max_length": 64, "radius": 3, "strides": [3]},
    }
    r = tc.post("/v1/training/jobs", headers=trainer, json=probe_body)
    assert r.status_code == 202, r.text
    probe_id = r.json()["id"]
    assert probe_id.startswith("prb_")
    probe_job = _wait_terminal(tc, trainer, probe_id)
    assert probe_job["status"] == "succeeded", probe_job
    assert probe_job["training"]["checkpoints"] == []

    # Probe resume is rejected.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={**probe_body, "resume_checkpoint_id": "tckpt_x"},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"

    retriever_body = {
        "kind": "assoc_retriever",
        "probe_job_id": probe_id,
        "recipe": {"mode": "replacement", "hidden": 0, "temperature": 0.0, "epochs": 2, "batch_size": 8, "lr": 0.001, "seed": 1234},
    }
    r = tc.post("/v1/training/jobs", headers=trainer, json=retriever_body)
    assert r.status_code == 202, r.text
    retriever_id = r.json()["id"]
    assert retriever_id.startswith("rtr_")
    retriever = _wait_terminal(tc, trainer, retriever_id)
    assert retriever["status"] == "succeeded", retriever
    assert retriever["training"]["probe_job_id"] == probe_id
    assert runner.calls[-1]["kind"] == "assoc_retriever"
    assert Path(runner.calls[-1]["probe_dir"]).name == "output"
    ckpt = retriever["training"]["checkpoints"][0]
    assert ckpt["filename"] == "checkpoint-0.pt"
    assert ckpt["step_or_epoch"] == 2

    # Retriever resume requires identical probe/hyperparams and larger epochs.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={**retriever_body, "recipe": {**retriever_body["recipe"], "epochs": 4}, "resume_checkpoint_id": ckpt["id"]},
    )
    assert r.status_code == 202, r.text
    resumed = _wait_terminal(tc, trainer, r.json()["id"])
    assert resumed["status"] == "succeeded", resumed
    assert runner.calls[-1]["resume_exists"] is True
    assert resumed["training"]["checkpoints"][0]["step_or_epoch"] == 4
    assert resumed["training"]["resume"]["checkpoint_id"] == ckpt["id"]

    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={**retriever_body, "recipe": {**retriever_body["recipe"], "epochs": 4, "lr": 0.002}, "resume_checkpoint_id": ckpt["id"]},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "resume_incompatible"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={**retriever_body, "recipe": {**retriever_body["recipe"], "epochs": 2}, "resume_checkpoint_id": ckpt["id"]},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "resume_not_advancing"
    r = tc.post("/v1/training/jobs", headers=training_ctx["other"], json=retriever_body)
    assert r.status_code == 404 and r.json()["error"]["code"] == "probe_not_found"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={**retriever_body, "probe_job_id": "prb_missing"},
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "probe_not_found"

    # Cancel a running training job.
    runner.hang = True
    r = tc.post("/v1/training/jobs", headers=trainer, json=_train_body())
    assert r.status_code == 202, r.text
    cancel_id = r.json()["id"]
    for _ in range(100):
        cur = tc.get(f"/v1/training/jobs/{cancel_id}", headers=trainer).json()
        if cur["status"] == "running":
            break
        time.sleep(0.01)
    assert cur["status"] == "running"
    r = tc.post(f"/v1/training/jobs/{cancel_id}/cancel", headers=trainer)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "canceled"
    runner.hang = False
    r = tc.post(f"/v1/training/jobs/{cancel_id}/cancel", headers=trainer)
    assert r.status_code == 409


def test_docker_training_command_and_retriever_probe_cli_mapping(training_ctx: dict[str, Any]) -> None:
    cfg = replace(
        training_ctx["cfg"],
        training_image="registry.example/assoc-train:locked",
        training_gpus="device=0",
    )
    base_request = TrainingRunRequest(
        job_id="trn_docker",
        kind="assoc_train",
        work_dir=cfg.data_dir / "work",
        output_dir=cfg.data_dir / "work" / "output",
        state_dir=cfg.data_dir / "work" / "state",
        project_dir=cfg.resolved_training_project_dir,
        model_dir=cfg.resolved_training_models_dir / "qwen3-test",
        data_dir=cfg.resolved_training_datasets_dir / "assoc-test",
        probe_dir=None,
        resume_checkpoint=cfg.data_dir / "resume.pt",
        recipe={
            "steps": 10, "warmup_steps": 2, "batch_size": 1, "max_length": 64,
            "eval_every": 5, "eval_size": 5, "calibration_size": 2, "seed": 1234,
            "router_supervision": "oracle", "oracle_mode": "replacement",
            "oracle_weight": 1.0, "policy_weight": 0.01, "oracle_min_gain": 0.0,
            "oracle_refresh_every": 0, "router_lr": 0.0005, "film_lr": 0.0001,
            "clip": 1.0, "backbone_lr": 0.001, "max_skip_mlp": 2, "assoc_stride": 3,
            "max_trigger_tokens": {"3": 2}, "tiny": False, "train_backbone": False,
            "no_routing": False,
        },
        device="cuda",
        runtime_profile="test-cuda-v1",
    )
    docker_cmd = DockerTrainingRunner(cfg).build_docker_command(base_request)
    assert docker_cmd[:3] == [cfg.training_docker_bin, "run", "--rm"]
    assert "--network" in docker_cmd and docker_cmd[docker_cmd.index("--network") + 1] == "none"
    assert "--cap-drop=ALL" in docker_cmd
    assert "--security-opt=no-new-privileges" in docker_cmd
    assert docker_cmd[docker_cmd.index("USE_HUB_KERNELS=NO") - 1] == "-e"
    assert docker_cmd[docker_cmd.index("--gpus") + 1] == "device=0"
    mounts = [docker_cmd[i + 1] for i, item in enumerate(docker_cmd) if item == "-v"]
    assert any(m.endswith(":/training/project:ro") for m in mounts)
    assert any(m.endswith(":/training/model:ro") for m in mounts)
    assert any(m.endswith(":/training/data:ro") for m in mounts)
    assert any(m.endswith(":/training/output:rw") for m in mounts)
    assert any(m.endswith(":/training/resume.pt:ro") for m in mounts)
    assert docker_cmd[-len(build_training_cli_args(base_request)) - 2] == cfg.training_image
    assert "registry.example/assoc-train:locked" in docker_cmd

    retriever_request = replace(
        base_request,
        kind="assoc_retriever",
        probe_dir=cfg.data_dir / "probe",
        recipe={"mode": "skip", "hidden": 128, "temperature": 0.01, "epochs": 4,
                "batch_size": 8, "lr": 0.001, "seed": 7},
    )
    argv = build_training_cli_args(retriever_request)
    assert argv[0] == "scripts/train_retriever.py"
    assert argv[argv.index("--mode") + 1] == "skip"
    assert argv[argv.index("--hidden") + 1] == "128"
    assert "--resume" in argv

    probe_request = replace(
        base_request,
        kind="assoc_probe",
        recipe={"sequences": 4, "tokens_per_sequence": 2, "natural": True,
                "batch_size": 1, "max_length": 64, "window": 8, "radius": 3,
                "blocks": [2, 4], "strides": None, "bootstrap": 10,
                "min_gain": 0.0, "seed": 1234, "tiny": False},
    )
    argv = build_training_cli_args(probe_request)
    assert argv[0] == "scripts/probe.py"
    assert "--blocks" in argv and argv[argv.index("--blocks") + 1:argv.index("--blocks") + 3] == ["2", "4"]
    assert "--natural" in argv and "--resume" not in argv

def test_training_asset_same_size_tamper_is_rejected(training_ctx: dict[str, Any]) -> None:
    tc: TestClient = training_ctx["tc"]
    _register_assets(training_ctx)
    model_file = training_ctx["cfg"].resolved_training_models_dir / "qwen3-test" / "model.safetensors"
    original = model_file.read_bytes()
    tampered = b"X" * len(original)
    assert len(tampered) == len(original)
    model_file.write_bytes(tampered)
    try:
        r = tc.post(
            "/v1/training/jobs",
            headers=training_ctx["trainer"],
            json=_train_body(),
        )
        assert r.status_code == 409
        assert r.json()["error"]["code"] == "asset_integrity_error"
    finally:
        model_file.write_bytes(original)


def test_custom_script_upload_and_job_result(training_ctx: dict[str, Any]) -> None:
    tc: TestClient = training_ctx["tc"]
    runner: FakeTrainingRunner = training_ctx["runner"]
    trainer = training_ctx["trainer"]
    admin = training_ctx["admin"]
    other = training_ctx["other"]
    _register_assets(training_ctx)

    script_source = b"print('hello custom training')\n"
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("my_train.py", script_source, "text/x-python")},
        data={"name": "my-train", "description": "custom training script"},
    )
    assert r.status_code == 201, r.text
    script = r.json()
    script_id = script["id"]
    assert script_id.startswith("scr_")
    assert script["name"] == "my-train"
    assert script["description"] == "custom training script"
    assert script["entrypoint"] == "my_train.py"
    assert script["source_filename"] == "my_train.py"
    assert script["size_bytes"] == len(script_source)
    assert script["upload_bytes"] == len(script_source)
    assert script["sha256"] == hashlib.sha256(script_source).hexdigest()
    assert script["file_count"] == 1
    assert script["files"] == ["my_train.py"]
    assert script["key_id"] == training_ctx["key"].id

    listed = tc.get("/v1/training/scripts", headers=trainer).json()
    assert listed["total"] == 1 and listed["items"][0]["id"] == script_id
    assert tc.get("/v1/training/scripts", headers=other).json()["total"] == 0
    assert tc.get("/v1/training/scripts", headers=admin).json()["total"] == 1
    assert tc.get(f"/v1/training/scripts/{script_id}", headers=trainer).status_code == 200
    assert tc.get(f"/v1/training/scripts/{script_id}", headers=other).status_code == 404

    # Multi-file archive requires an explicit entrypoint when there is more than one .py.
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("pkg/main.py", "from util import x\nprint(x)\n")
        zf.writestr("pkg/util.py", "x = 42\n")
    archive_bytes = buf.getvalue()
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("bundle.zip", archive_bytes, "application/zip")},
        data={"name": "bundle"},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("bundle.zip", archive_bytes, "application/zip")},
        data={"name": "bundle", "entrypoint": "pkg/main.py"},
    )
    assert r.status_code == 201, r.text
    bundle_script = r.json()
    assert bundle_script["entrypoint"] == "pkg/main.py"
    assert bundle_script["file_count"] == 2
    assert bundle_script["files"] == ["pkg/main.py", "pkg/util.py"]

    # Invalid uploads.
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../evil.py", "print(1)\n")
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("bad.zip", bad_buf.getvalue(), "application/zip")},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_archive"

    # Submit and run a custom training job.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={
            "kind": "custom",
            "script_id": script_id,
            "script_args": ["--lr", "0.1"],
            "recipe": {"lr": 0.1, "name": "exp"},
            "base_model": "qwen3-test",
            "dataset": "assoc-test",
            "timeout_seconds": 30,
        },
    )
    assert r.status_code == 202, r.text
    submitted = r.json()
    job_id = submitted["id"]
    assert job_id.startswith("cus_")
    assert submitted["kind"] == "custom"
    assert submitted["params_summary"]["script_id"] == script_id
    assert submitted["params_summary"]["entrypoint"] == "my_train.py"
    assert submitted["params_summary"]["script_args"] == ["--lr", "0.1"]

    job = _wait_terminal(tc, trainer, job_id)
    assert job["status"] == "succeeded", job
    training = job["training"]
    assert training["kind"] == "custom"
    assert training["script_id"] == script_id
    assert training["entrypoint"] == "my_train.py"
    assert training["script_args"] == ["--lr", "0.1"]
    assert training["recipe"] == {"lr": 0.1, "name": "exp"}
    assert training["base_model"] == "qwen3-test"
    assert training["dataset"] == "assoc-test"
    assert training["result"]["status"] == "succeeded"
    assert training["result"]["exit_code"] == 0
    assert training["result"]["summary"]["custom"] is True
    call = runner.calls[-1]
    assert call["kind"] == "custom"
    assert call["entrypoint"] == "my_train.py"
    assert call["script_args"] == ["--lr", "0.1"]
    assert call["script_sha256"] == script["sha256"]
    assert Path(call["script_dir"]).name == "custom"
    assert (Path(call["script_dir"]) / "my_train.py").is_file()
    assert Path(call["model_dir"]).name == "qwen3-test"
    assert Path(call["data_dir"]).name == "assoc-test"
    assert "output.txt" in {a["name"] for a in job["artifacts"]}

    result = tc.get(f"/v1/training/jobs/{job_id}/result", headers=trainer).json()
    assert result["status"] == "succeeded"
    assert result["exit_code"] == 0
    assert result["summary"]["custom"] is True
    assert result["error"] is None
    assert "custom" in result["log_tail"]
    assert "output.txt" in {a["name"] for a in result["artifacts"]}
    assert tc.get(f"/v1/training/jobs/{job_id}/result", headers=other).status_code == 403

    # Snapshot survives deleting the uploaded script.
    snapshot_path = Path(call["script_dir"]) / "my_train.py"
    assert snapshot_path.is_file()
    r = tc.delete(f"/v1/training/scripts/{script_id}", headers=trainer)
    assert r.status_code == 200 and r.json()["deleted"] is True
    assert snapshot_path.is_file()
    assert tc.get(f"/v1/training/scripts/{script_id}", headers=trainer).status_code == 404

    # Custom request validation.
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": "scr_missing"},
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "script_not_found"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": bundle_script["id"], "resume_checkpoint_id": "tckpt_x"},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": bundle_script["id"], "probe_job_id": "prb_x"},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": bundle_script["id"], "recipe": {"blob": "x" * 20000}},
    )
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_recipe"
    r = tc.post("/v1/training/jobs", headers=trainer, json={**_train_body(), "script_id": bundle_script["id"]})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    r = tc.post(
        "/v1/training/jobs",
        headers=other,
        json={"kind": "custom", "script_id": bundle_script["id"]},
    )
    assert r.status_code == 404 and r.json()["error"]["code"] == "script_not_found"

    # Tampered script file is detected at submit time.
    bundle_dir = training_ctx["cfg"].resolved_training_scripts_dir / bundle_script["id"] / "files"
    (bundle_dir / "pkg" / "main.py").write_bytes(b"tampered\n")
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": bundle_script["id"]},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "script_integrity_error"


def test_custom_script_uppercase_py_extension(training_ctx: dict[str, Any]) -> None:
    tc: TestClient = training_ctx["tc"]
    trainer = training_ctx["trainer"]
    r = tc.post(
        "/v1/training/scripts",
        headers=trainer,
        files={"file": ("TRAIN.PY", b"print('upper')\n", "text/x-python")},
    )
    assert r.status_code == 201, r.text
    script = r.json()
    assert script["entrypoint"] == "TRAIN.PY"
    r = tc.post(
        "/v1/training/jobs",
        headers=trainer,
        json={"kind": "custom", "script_id": script["id"]},
    )
    assert r.status_code == 202, r.text
    job = _wait_terminal(tc, trainer, r.json()["id"])
    assert job["status"] == "succeeded", job
    listed = tc.get("/v1/training/jobs", headers=trainer).json()
    assert "result" not in listed["items"][0]["training"]


def test_custom_training_docker_command(training_ctx: dict[str, Any]) -> None:
    cfg = replace(
        training_ctx["cfg"],
        training_image="registry.example/assoc-train:locked",
        training_gpus="device=0",
    )
    script_dir = cfg.data_dir / "script_snapshot"
    req = TrainingRunRequest(
        job_id="cus_docker",
        kind="custom",
        work_dir=cfg.data_dir / "work",
        output_dir=cfg.data_dir / "work" / "output",
        state_dir=cfg.data_dir / "work" / "state",
        project_dir=cfg.resolved_training_project_dir,
        model_dir=cfg.resolved_training_models_dir / "qwen3-test",
        data_dir=None,
        probe_dir=None,
        resume_checkpoint=None,
        recipe={"lr": 0.1},
        device="cuda",
        runtime_profile="test-cuda-v1",
        script_dir=script_dir,
        entrypoint="pkg/main.py",
        script_args=("--steps", "5"),
        script_sha256="abc",
    )
    argv = build_training_cli_args(req)
    assert argv == ["pkg/main.py", "--steps", "5"]
    cmd = DockerTrainingRunner(cfg).build_docker_command(req)
    assert cmd[cmd.index("-w") + 1] == "/training/custom"
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    mounts = [cmd[i + 1] for i, item in enumerate(cmd) if item == "-v"]
    assert any(m.endswith(":/training/custom:ro") for m in mounts)
    assert any(m.endswith(":/training/project:ro") for m in mounts)
    assert "PYTHONPATH=/training/custom:/training/project/src" in cmd
    assert "TRAINING_KIND=custom" in cmd
    assert "TRAINING_OUTPUT_DIR=/training/output" in cmd
    assert "TRAINING_MODEL_DIR=/training/model" in cmd
    assert 'TRAINING_RECIPE_JSON={"lr":0.1}' in cmd
    assert cmd[-len(argv) - 2:] == ["python", "-u", *argv]
