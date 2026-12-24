from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_settings, reset_settings_cache
from app.db import Database
from app.main import create_app
from app.security import generate_api_key
from tests.conftest import make_key


def _sso_headers(
    uid: str,
    *,
    username: str | None = None,
    email: str | None = None,
    name: str | None = None,
    groups: str = "family",
    secret: str | None = None,
    secret_header: str = "X-Gateway-SSO-Secret",
) -> dict[str, str]:
    headers = {
        "X-Authentik-Uid": uid,
        "X-Authentik-Username": username or uid,
        "X-Authentik-Email": email or f"{uid}@example.com",
        "X-Authentik-Name": name or uid.title(),
        "X-Authentik-Groups": groups,
    }
    if secret is not None:
        headers[secret_header] = secret
    return headers


def test_sso_auth_secret_disabled_and_upsert(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSO_PROXY_SECRET", "top-secret-value")
    monkeypatch.setenv("SSO_PROXY_SECRET_HEADER", "X-Custom-SSO-Secret")
    monkeypatch.setenv("SSO_ADMIN_GROUPS", "admins, gpu-ops")
    reset_settings_cache()
    cfg = load_settings()

    clock = [datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)]
    app = create_app(cfg, now_fn=lambda: clock[0])

    with TestClient(app) as tc:
        # Missing proxy secret -> 403
        r_no_secret = tc.get("/v1/sso/me", headers=_sso_headers("alice"))
        assert r_no_secret.status_code == 403
        assert r_no_secret.json()["error"]["code"] == "sso_secret_invalid"

        # Wrong proxy secret -> 403
        r_bad_secret = tc.get(
            "/v1/sso/me",
            headers=_sso_headers("alice", secret="wrong", secret_header="x-custom-sso-secret"),
        )
        assert r_bad_secret.status_code == 403
        assert r_bad_secret.json()["error"]["code"] == "sso_secret_invalid"

        # Valid secret (case-insensitive header) but missing UID -> 401
        r_no_uid = tc.get("/v1/sso/me", headers={"x-custom-sso-secret": "top-secret-value"})
        assert r_no_uid.status_code == 401
        assert r_no_uid.json()["error"]["code"] == "unauthorized"

        r_empty_uid = tc.get(
            "/v1/sso/me",
            headers={"X-Custom-SSO-Secret": "top-secret-value", "X-Authentik-Uid": "   "},
        )
        assert r_empty_uid.status_code == 401

        # First login: non-admin group
        r1 = tc.get(
            "/v1/sso/me",
            headers=_sso_headers(
                "uid-alice",
                username="alice",
                email="alice@old.test",
                name="Alice Old",
                groups="family | users | ",
                secret="top-secret-value",
                secret_header="x-custom-sso-secret",
            ),
        )
        assert r1.status_code == 200
        u1 = r1.json()["user"]
        assert u1["id"] == "uid-alice"
        assert u1["username"] == "alice"
        assert u1["email"] == "alice@old.test"
        assert u1["name"] == "Alice Old"
        assert u1["groups"] == ["family", "users"]
        assert u1["is_admin"] is False
        assert u1["first_seen_at"] == u1["last_seen_at"]

        # Second login later: profile & admin group updated, first_seen_at preserved
        clock[0] = clock[0] + timedelta(hours=3)
        r2 = tc.get(
            "/v1/sso/me",
            headers=_sso_headers(
                "uid-alice",
                username="alice2",
                email="alice@new.test",
                name="Alice New",
                groups="family|gpu-ops",
                secret="top-secret-value",
                secret_header="X-Custom-SSO-Secret",
            ),
        )
        assert r2.status_code == 200
        u2 = r2.json()["user"]
        assert u2["username"] == "alice2"
        assert u2["email"] == "alice@new.test"
        assert u2["name"] == "Alice New"
        assert u2["groups"] == ["family", "gpu-ops"]
        assert u2["is_admin"] is True
        assert u2["first_seen_at"] == u1["first_seen_at"]
        assert u2["last_seen_at"] != u1["last_seen_at"]

    # SSO_ENABLED=false -> 403 sso_disabled
    monkeypatch.setenv("SSO_ENABLED", "false")
    reset_settings_cache()
    disabled_app = create_app(load_settings())
    with TestClient(disabled_app) as tc_disabled:
        r_dis = tc_disabled.get(
            "/v1/sso/me",
            headers=_sso_headers("uid-alice", secret="top-secret-value", secret_header="X-Custom-SSO-Secret"),
        )
        assert r_dis.status_code == 403
        assert r_dis.json()["error"]["code"] == "sso_disabled"


def test_sso_self_service_keys_and_isolation(client: TestClient, settings: Settings) -> None:
    db: Database = client.app.state.db
    h_alice = _sso_headers("uid-a", username="alice", groups="family")
    h_bob = _sso_headers("uid-b", username="bob", groups="family")
    h_admin = _sso_headers("uid-adm", username="root-sso", groups="admins|family")

    # Initially unbound: /v1/sso/me reports binding_required=True, and gated endpoints reject 403
    me_init = client.get("/v1/sso/me", headers=h_alice)
    assert me_init.status_code == 200
    assert me_init.json()["binding_required"] is True
    assert me_init.json()["bound_key_count"] == 0
    assert client.get("/v1/sso/overview", headers=h_alice).status_code == 403
    assert client.get("/v1/sso/overview", headers=h_alice).json()["error"]["code"] == "key_binding_required"
    assert (
        client.post("/v1/sso/keys", headers=h_alice, json={"name": "blocked", "scopes": ["blender"]}).status_code
        == 403
    )

    # Bind an initial key for Alice to unlock self-service & console endpoints
    _, alice_seed_token = make_key(db, name="alice-seed", scopes=["blender", "comfyui", "ollama"])
    bind_a = client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": alice_seed_token})
    assert bind_a.status_code == 200
    assert "api_key" not in bind_a.json()
    assert bind_a.json()["owner_id"] == "uid-a"

    # Non-admin cannot request admin scope or custom limits/owner/notes
    bad_admin_scope = client.post(
        "/v1/sso/keys",
        headers=h_alice,
        json={"name": "evil", "scopes": ["blender", "admin"]},
    )
    assert bad_admin_scope.status_code == 403
    assert len(db.list_keys()) == 1

    bad_custom_quota = client.post(
        "/v1/sso/keys",
        headers=h_alice,
        json={"name": "evil2", "scopes": ["blender"], "gpu_seconds_limit": 999999},
    )
    assert bad_custom_quota.status_code == 403
    assert len(db.list_keys()) == 1

    bad_delegate = client.post(
        "/v1/sso/keys",
        headers=h_alice,
        json={"name": "evil3", "scopes": ["blender"], "owner_id": "uid-b"},
    )
    assert bad_delegate.status_code == 403
    assert len(db.list_keys()) == 1

    # Valid self-service creation
    created = client.post(
        "/v1/sso/keys",
        headers=h_alice,
        json={"name": "alice-blender", "scopes": ["blender", "ollama"]},
    )
    assert created.status_code == 201
    cdata = created.json()
    alice_key_id = cdata["id"]
    alice_token = cdata["api_key"]
    assert alice_token.startswith("gpuk_")
    assert cdata["owner_id"] == "uid-a"
    assert cdata["owner"]["username"] == "alice"
    assert cdata["gpu_seconds_limit"] == settings.sso_self_service_default_gpu_seconds
    assert cdata["max_call_seconds"] == settings.sso_self_service_default_max_call_seconds
    assert cdata["max_queue_wait_seconds"] == settings.default_max_queue_wait_seconds
    assert cdata["max_upload_bytes"] == settings.default_max_upload_bytes

    # Secret is never returned again in list/detail
    listed_a = client.get("/v1/sso/keys", headers=h_alice)
    assert listed_a.status_code == 200
    assert len(listed_a.json()) == 2
    assert all("api_key" not in k and "key_hash" not in k for k in listed_a.json())

    fetched_a = client.get(f"/v1/sso/keys/{alice_key_id}", headers=h_alice)
    assert fetched_a.status_code == 200
    assert "api_key" not in fetched_a.json()

    # /v1/me via Bearer reflects bound owner
    me_bearer = client.get("/v1/me", headers={"Authorization": f"Bearer {alice_token}"})
    assert me_bearer.status_code == 200
    assert me_bearer.json()["owner_id"] == "uid-a"
    assert me_bearer.json()["owner"]["username"] == "alice"

    # Alice can rename & toggle enabled on her own key, but cannot edit quota/scopes/notes
    renamed = client.patch(
        f"/v1/sso/keys/{alice_key_id}",
        headers=h_alice,
        json={"name": "alice-renamed", "enabled": False},
    )
    assert renamed.status_code == 200
    assert renamed.json()["name"] == "alice-renamed"
    assert renamed.json()["enabled"] is False

    assert (
        client.patch(
            f"/v1/sso/keys/{alice_key_id}",
            headers=h_alice,
            json={"enabled": True},
        ).status_code
        == 200
    )

    for forbidden_patch in (
        {"gpu_seconds_limit": 9999},
        {"scopes": ["comfyui"]},
        {"notes": "hack"},
        {"max_call_seconds": 100},
        {"owner_id": "uid-b"},
    ):
        resp = client.patch(f"/v1/sso/keys/{alice_key_id}", headers=h_alice, json=forbidden_patch)
        assert resp.status_code == 403

    # Alice cannot call admin-only actions on her key or admin routes
    assert client.post(f"/v1/sso/keys/{alice_key_id}/reset-usage", headers=h_alice).status_code == 403
    assert client.post(f"/v1/sso/keys/{alice_key_id}/owner", headers=h_alice, json={"owner_id": None}).status_code == 403
    assert client.get("/v1/sso/admin/users", headers=h_alice).status_code == 403
    assert client.get("/v1/sso/admin/keys", headers=h_alice).status_code == 403
    assert client.get("/v1/sso/admin/jobs", headers=h_alice).status_code == 403

    # Bob cannot see or touch Alice's key (returns 404, identical to missing key -> no existence leak)
    assert client.get("/v1/sso/keys", headers=h_bob).json() == []
    assert client.get("/v1/sso/keys?owner_id=uid-a", headers=h_bob).status_code == 403
    assert client.get(f"/v1/sso/keys/{alice_key_id}", headers=h_bob).status_code == 404
    assert client.get("/v1/sso/keys/key_does_not_exist", headers=h_bob).status_code == 404
    assert client.patch(f"/v1/sso/keys/{alice_key_id}", headers=h_bob, json={"name": "steal"}).status_code == 404
    assert client.post(f"/v1/sso/keys/{alice_key_id}/revoke", headers=h_bob).status_code == 404

    # Create job + artifact + symlink under Alice's key
    job_dir = settings.jobs_dir / "bl_sso_job_1"
    output_dir = job_dir / "work" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "render.png").write_bytes(b"PNGSSO")
    outside = settings.data_dir / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    os.symlink(outside, output_dir / "leak.txt")

    db.create_job(
        job_id="bl_sso_job_1",
        key_id=alice_key_id,
        kind="blender",
        timeout_seconds=60,
        params_summary={"samples": 16},
        work_dir=str(job_dir / "work"),
    )
    db.update_job(
        "bl_sso_job_1",
        artifacts=[{"name": "render.png", "size": 6, "content_type": "image/png"}],
    )

    # Bob binds his own key so we test post-binding cross-user isolation on /v1/sso/jobs* (404, no existence leak)
    _, bob_seed_token = make_key(db, name="bob-seed", scopes=["blender"])
    assert client.post("/v1/sso/keys/bind", headers=h_bob, json={"api_key": bob_seed_token}).status_code == 200

    # Bob cannot see/access/download/cancel Alice's job (404, no existence leak)
    assert client.get("/v1/sso/jobs", headers=h_bob).json()["total"] == 0
    assert client.get("/v1/sso/jobs?owner_id=uid-a", headers=h_bob).status_code == 403
    assert client.get("/v1/sso/jobs/bl_sso_job_1", headers=h_bob).status_code == 404
    assert client.get("/v1/sso/jobs/bl_nonexistent", headers=h_bob).status_code == 404
    assert client.get("/v1/sso/jobs/bl_sso_job_1/artifacts", headers=h_bob).status_code == 404
    assert client.get("/v1/sso/jobs/bl_sso_job_1/artifacts/render.png", headers=h_bob).status_code == 404
    assert client.post("/v1/sso/jobs/bl_sso_job_1/cancel", headers=h_bob).status_code == 404

    # Alice can see, download artifact, and is still blocked from traversal/symlink
    ov_alice = client.get("/v1/sso/overview", headers=h_alice)
    assert ov_alice.status_code == 200
    assert "host" in ov_alice.json()
    assert "cpu" in ov_alice.json()["host"]
    assert "memory" in ov_alice.json()["host"]

    assert client.get("/v1/sso/jobs", headers=h_alice).json()["total"] == 1
    assert client.get("/v1/sso/jobs/bl_sso_job_1", headers=h_alice).status_code == 200
    assert client.get("/v1/sso/jobs/bl_sso_job_1/artifacts/render.png", headers=h_alice).content == b"PNGSSO"
    assert client.get("/v1/sso/jobs/bl_sso_job_1/artifacts/leak.txt", headers=h_alice).status_code == 403
    assert client.get("/v1/sso/jobs/bl_sso_job_1/artifacts/%2e%2e%2foutside.txt", headers=h_alice).status_code in (
        400,
        403,
    )

    # Admin capabilities: users list, delegated key creation, bind/unbind, reset-usage, all jobs + cancel
    users_resp = client.get("/v1/sso/admin/users", headers=h_admin)
    assert users_resp.status_code == 200
    uids = {u["id"]: u for u in users_resp.json()}
    assert {"uid-a", "uid-b", "uid-adm"}.issubset(uids.keys())
    assert uids["uid-a"]["key_count"] == 2

    # Binding to unknown SSO user fails with 404
    assert (
        client.post(
            "/v1/sso/admin/keys",
            headers=h_admin,
            json={"name": "bad-owner", "scopes": ["blender"], "owner_id": "unknown-user"},
        ).status_code
        == 404
    )

    # Delegated creation for Bob with custom quota and admin scope
    delegated = client.post(
        "/v1/sso/admin/keys",
        headers=h_admin,
        json={
            "name": "for-bob",
            "scopes": ["blender", "admin"],
            "gpu_seconds_limit": 7200,
            "max_call_seconds": 900,
            "notes": "delegated",
            "owner_id": "uid-b",
        },
    )
    assert delegated.status_code == 201
    bob_key_id = delegated.json()["id"]
    assert delegated.json()["owner_id"] == "uid-b"
    assert delegated.json()["scopes"] == ["blender", "admin"]

    # Admin can add usage, reset usage, edit quota, unbind & rebind owner
    db.add_key_gpu_usage(alice_key_id, 150)
    reset_resp = client.post(f"/v1/sso/admin/keys/{alice_key_id}/reset-usage", headers=h_admin)
    assert reset_resp.status_code == 200
    assert reset_resp.json()["gpu_seconds_used"] == 0

    unbind_resp = client.post(f"/v1/sso/keys/{bob_key_id}/owner", headers=h_admin, json={"owner_id": None})
    assert unbind_resp.status_code == 200
    assert unbind_resp.json()["owner_id"] is None
    assert unbind_resp.json()["owner"] is None

    assert (
        client.post(
            f"/v1/sso/keys/{bob_key_id}/owner",
            headers=h_admin,
            json={"owner_id": "missing-uid"},
        ).status_code
        == 404
    )
    rebind_resp = client.post(f"/v1/sso/keys/{bob_key_id}/owner", headers=h_admin, json={"owner_id": "uid-b"})
    assert rebind_resp.status_code == 200
    assert rebind_resp.json()["owner_id"] == "uid-b"

    # Admin sees all jobs and can cancel Alice's queued job
    adm_jobs = client.get("/v1/sso/admin/jobs", headers=h_admin)
    assert adm_jobs.status_code == 200
    assert adm_jobs.json()["total"] == 1
    canceled = client.post("/v1/sso/admin/jobs/bl_sso_job_1/cancel", headers=h_admin)
    assert canceled.status_code == 200
    assert canceled.json()["status"] == "canceled"

    # Alice revokes her own key
    revoked = client.post(f"/v1/sso/keys/{alice_key_id}/revoke", headers=h_alice)
    assert revoked.status_code == 200
    assert revoked.json()["key"]["revoked_at"] is not None

    # Admin status endpoint works and includes host metrics
    st = client.get("/v1/sso/admin/status", headers=h_admin)
    assert st.status_code == 200
    assert "arbiter" in st.json()
    assert "host" in st.json()
    assert "cpu" in st.json()["host"]
    assert "memory" in st.json()["host"]


def test_sso_key_binding_and_gate(client: TestClient, settings: Settings) -> None:
    db: Database = client.app.state.db
    h_alice = _sso_headers("uid-gate-a", username="alice", groups="family")
    h_bob = _sso_headers("uid-gate-b", username="bob", groups="family")
    h_admin = _sso_headers("uid-gate-adm", username="adm", groups="admins")

    # Prepare keys
    key_ok, tok_ok = make_key(db, name="ok-key", scopes=["blender", "ollama"])
    key_revoked, tok_revoked = make_key(db, name="rev-key", scopes=["blender"])
    db.revoke_key(key_revoked.id)
    key_disabled, tok_disabled = make_key(db, name="dis-key", scopes=["blender"])
    db.update_key(key_disabled.id, enabled=False)
    _, tok_admin = make_key(db, name="adm-key", scopes=["admin"])

    # Job under key_ok (to test job endpoints gated before binding)
    db.create_job(
        job_id="bl_gate_job",
        key_id=key_ok.id,
        kind="blender",
        timeout_seconds=60,
        params_summary={},
        work_dir=str(settings.jobs_dir / "bl_gate_job" / "work"),
    )

    # 1. Non-admin starts with binding_required=True and bound_key_count=0 and is gated
    me_alice = client.get("/v1/sso/me", headers=h_alice)
    assert me_alice.status_code == 200
    assert me_alice.json()["binding_required"] is True
    assert me_alice.json()["bound_key_count"] == 0
    assert client.get("/v1/sso/keys", headers=h_alice).json() == []

    ov_alice_blocked = client.get("/v1/sso/overview", headers=h_alice)
    assert ov_alice_blocked.status_code == 403
    assert ov_alice_blocked.json()["error"]["code"] == "key_binding_required"
    assert "host" not in ov_alice_blocked.json()

    ck_alice_blocked = client.post("/v1/sso/keys", headers=h_alice, json={"name": "k", "scopes": ["blender"]})
    assert ck_alice_blocked.status_code == 403
    assert ck_alice_blocked.json()["error"]["code"] == "key_binding_required"

    for method, path in (
        ("GET", "/v1/sso/jobs"),
        ("GET", "/v1/sso/jobs/bl_gate_job"),
        ("GET", "/v1/sso/jobs/bl_gate_job/artifacts"),
        ("GET", "/v1/sso/jobs/bl_gate_job/artifacts/out.png"),
        ("POST", "/v1/sso/jobs/bl_gate_job/cancel"),
    ):
        resp = client.request(method, path, headers=h_alice)
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "key_binding_required"

    # Admin with binding_required=True is NOT gated: overview, jobs, self-create, admin/* all succeed
    me_admin = client.get("/v1/sso/me", headers=h_admin)
    assert me_admin.status_code == 200
    assert me_admin.json()["binding_required"] is True
    assert me_admin.json()["bound_key_count"] == 0
    assert client.get("/v1/sso/keys?mine=true", headers=h_admin).json() == []
    assert client.get("/v1/sso/keys", headers=h_admin).status_code == 200

    ov_admin = client.get("/v1/sso/overview", headers=h_admin)
    assert ov_admin.status_code == 200
    assert "host" in ov_admin.json()
    assert "gpus" in ov_admin.json()
    assert "arbiter" in ov_admin.json()

    assert client.get("/v1/sso/jobs", headers=h_admin).status_code == 200
    assert client.get("/v1/sso/jobs/bl_gate_job", headers=h_admin).status_code == 200
    assert client.get("/v1/sso/admin/status", headers=h_admin).status_code == 200
    assert client.get("/v1/sso/admin/users", headers=h_admin).status_code == 200
    assert client.get("/v1/sso/admin/keys", headers=h_admin).status_code == 200
    assert client.post(f"/v1/sso/keys/{key_ok.id}/reset-usage", headers=h_admin).status_code == 200

    # Unbound admin can also call POST /v1/sso/keys without hitting 403 key_binding_required
    h_admin2 = _sso_headers("uid-gate-adm2", username="adm2", groups="admins")
    adm2_created = client.post(
        "/v1/sso/keys",
        headers=h_admin2,
        json={"name": "adm2-self", "scopes": ["blender"]},
    )
    assert adm2_created.status_code == 201

    # Bearer APIs (/v1/me, /v1/admin/keys, /v1/jobs) remain usable without SSO or binding
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {tok_ok}"}).status_code == 200
    assert client.get("/v1/jobs", headers={"Authorization": f"Bearer {tok_ok}"}).status_code == 200
    assert client.get("/v1/admin/keys", headers={"Authorization": f"Bearer {tok_admin}"}).status_code == 200

    # 2. Invalid/revoked/disabled bind errors
    assert client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": "not-a-key"}).status_code == 401
    assert (
        client.post(
            "/v1/sso/keys/bind",
            headers=h_alice,
            json={"api_key": "gpuk_deadbeef_0000000000000000"},
        ).status_code
        == 401
    )

    rev_bind = client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": tok_revoked})
    assert rev_bind.status_code == 409
    assert rev_bind.json()["error"]["code"] == "key_revoked"

    dis_bind = client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": tok_disabled})
    assert dis_bind.status_code == 403
    assert dis_bind.json()["error"]["code"] == "key_disabled"

    # 3. Successful bind -> unlocks gate, visible in /v1/sso/keys and /v1/me.owner
    ok_bind = client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": tok_ok})
    assert ok_bind.status_code == 200
    bdata = ok_bind.json()
    assert bdata["id"] == key_ok.id
    assert bdata["owner_id"] == "uid-gate-a"
    assert bdata["owner"]["username"] == "alice"
    assert "api_key" not in bdata
    assert "key_hash" not in bdata

    # Idempotent repeat bind by same user returns 200
    idem_bind = client.post("/v1/sso/keys/bind", headers=h_alice, json={"api_key": tok_ok})
    assert idem_bind.status_code == 200
    assert idem_bind.json()["id"] == key_ok.id

    # Another user trying to bind already-bound key -> 409 key_already_bound
    steal_bind = client.post("/v1/sso/keys/bind", headers=h_bob, json={"api_key": tok_ok})
    assert steal_bind.status_code == 409
    assert steal_bind.json()["error"]["code"] == "key_already_bound"

    # /v1/sso/me now reports binding_required=False, bound_key_count=1; /v1/me shows owner
    me_after = client.get("/v1/sso/me", headers=h_alice).json()
    assert me_after["binding_required"] is False
    assert me_after["bound_key_count"] == 1
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {tok_ok}"}).json()["owner"]["id"] == "uid-gate-a"

    # Gated endpoints are now unlocked for Alice
    assert client.get("/v1/sso/overview", headers=h_alice).status_code == 200
    assert client.get("/v1/sso/jobs", headers=h_alice).status_code == 200
    assert client.get("/v1/sso/jobs/bl_gate_job", headers=h_alice).status_code == 200

    # Disabled bound key still counts as bound non-revoked (bound_key_count=1, binding_required=False)
    assert client.patch(f"/v1/sso/keys/{key_ok.id}", headers=h_alice, json={"enabled": False}).status_code == 200
    me_disabled = client.get("/v1/sso/me", headers=h_alice).json()
    assert me_disabled["binding_required"] is False
    assert me_disabled["bound_key_count"] == 1

    # Revoking Alice's only key restores binding_required=True and re-locks overview/jobs/create
    assert client.post(f"/v1/sso/keys/{key_ok.id}/revoke", headers=h_alice).status_code == 200
    me_revoked = client.get("/v1/sso/me", headers=h_alice).json()
    assert me_revoked["binding_required"] is True
    assert me_revoked["bound_key_count"] == 0
    assert client.get("/v1/sso/overview", headers=h_alice).status_code == 403
    assert client.get("/v1/sso/jobs", headers=h_alice).status_code == 403

    # Admin optional binding works and sets binding_required=False
    assert client.post("/v1/sso/keys/bind", headers=h_admin, json={"api_key": tok_admin}).status_code == 200
    assert client.get("/v1/sso/me", headers=h_admin).json()["binding_required"] is False
    assert client.get("/v1/sso/me", headers=h_admin).json()["bound_key_count"] == 1
    assert client.get("/v1/sso/overview", headers=h_admin).status_code == 200
    assert client.get("/v1/sso/jobs", headers=h_admin).status_code == 200


def test_legacy_db_migration_idempotent_and_unbound_keys(temp_data_dir: Path, settings: Settings) -> None:
    plaintext, prefix, key_hash = generate_api_key()
    conn = sqlite3.connect(str(settings.db_path))
    with conn:
        conn.executescript(
            """
            CREATE TABLE api_keys (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                key_prefix TEXT NOT NULL,
                key_hash TEXT NOT NULL UNIQUE,
                scopes TEXT NOT NULL,
                gpu_seconds_limit INTEGER NULL,
                gpu_seconds_used INTEGER NOT NULL DEFAULT 0,
                max_call_seconds INTEGER NOT NULL,
                max_queue_wait_seconds INTEGER NOT NULL,
                max_upload_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                last_used_at TEXT NULL,
                revoked_at TEXT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                notes TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY,
                key_id TEXT NOT NULL REFERENCES api_keys(id),
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT NULL,
                finished_at TEXT NULL,
                queued_seconds REAL NULL,
                gpu_seconds INTEGER NOT NULL DEFAULT 0,
                timeout_seconds INTEGER NOT NULL,
                error_code TEXT NULL,
                error_message TEXT NULL,
                params_summary TEXT NOT NULL DEFAULT '{}',
                prompt_id TEXT NULL,
                artifacts TEXT NOT NULL DEFAULT '[]',
                work_dir TEXT NOT NULL
            );
            CREATE TABLE usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                key_id TEXT NOT NULL REFERENCES api_keys(id),
                job_id TEXT NULL,
                model TEXT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                gpu_seconds INTEGER NOT NULL
            );
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            INSERT INTO api_keys (
                id, name, key_prefix, key_hash, scopes,
                gpu_seconds_limit, gpu_seconds_used,
                max_call_seconds, max_queue_wait_seconds, max_upload_bytes,
                created_at, last_used_at, revoked_at, enabled, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 1, ?)
            """,
            (
                "key_legacy_001",
                "legacy-key",
                prefix,
                key_hash,
                '["blender", "admin"]',
                1000,
                25,
                600,
                60,
                1048576,
                "2026-01-01T00:00:00+00:00",
                "pre-sso",
            ),
        )
    conn.close()

    # Run init_schema twice to verify idempotency and data preservation
    migrated_db = Database(settings.db_path)
    try:
        migrated_db.init_schema()
        migrated_db.init_schema()
        rec = migrated_db.get_key_by_id("key_legacy_001")
        assert rec is not None
        assert rec.name == "legacy-key"
        assert rec.gpu_seconds_used == 25
        assert rec.owner_id is None
    finally:
        migrated_db.close()

    app = create_app(settings)
    with TestClient(app) as tc:
        # Legacy Bearer key still works and reports owner=null
        me = tc.get("/v1/me", headers={"Authorization": f"Bearer {plaintext}"})
        assert me.status_code == 200
        assert me.json()["id"] == "key_legacy_001"
        assert me.json()["owner_id"] is None
        assert me.json()["owner"] is None

        # Legacy /v1/admin/keys still works
        adm_keys = tc.get("/v1/admin/keys", headers={"Authorization": f"Bearer {plaintext}"})
        assert adm_keys.status_code == 200
        assert len(adm_keys.json()) == 1
        assert adm_keys.json()[0]["owner_id"] is None

        # Non-admin SSO user cannot see unbound legacy key; SSO admin can see and bind it
        h_user = _sso_headers("uid-u", username="user", groups="family")
        h_adm = _sso_headers("uid-a", username="admin", groups="admins")
        assert tc.get("/v1/sso/keys", headers=h_user).json() == []
        assert tc.get("/v1/sso/keys/key_legacy_001", headers=h_user).status_code == 404

        all_sso_keys = tc.get("/v1/sso/keys", headers=h_adm).json()
        assert len(all_sso_keys) == 1
        assert all_sso_keys[0]["id"] == "key_legacy_001"
        assert all_sso_keys[0]["owner"] is None

        bound = tc.post(
            "/v1/sso/admin/keys/key_legacy_001/owner",
            headers=h_adm,
            json={"owner_id": "uid-u"},
        )
        assert bound.status_code == 200
        assert bound.json()["owner_id"] == "uid-u"
        assert bound.json()["owner"]["username"] == "user"


def test_root_content_negotiation_and_static_spa(client: TestClient) -> None:
    # Default & explicit JSON return service info JSON
    r_default = client.get("/")
    assert r_default.status_code == 200
    assert r_default.headers["content-type"].startswith("application/json")
    assert r_default.json()["name"] == "gpu-gateway"
    assert r_default.json()["endpoints"]["sso_prefix"] == "/v1/sso"

    r_json = client.get("/", headers={"Accept": "application/json"})
    assert r_json.status_code == 200
    assert r_json.json()["name"] == "gpu-gateway"

    # Browser Accept: text/html returns SPA HTML
    r_html = client.get("/", headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"})
    assert r_html.status_code == 200
    assert r_html.headers["content-type"].startswith("text/html")
    assert "GPU Gateway" in r_html.text
    assert "/static/app.js" in r_html.text
    assert "/static/app.css" in r_html.text
    assert "bind-key-form" in r_html.text
    assert "bind-api-key-input" in r_html.text
    assert "optional-bind-key-form" in r_html.text
    assert "admin-optional-bind-notice" in r_html.text
    assert "host-load-card" in r_html.text
    assert "主机负载" in r_html.text
    assert "admin-status-body" in r_html.text
    assert "admin-users-container" in r_html.text
    assert "create-admin-key-form" in r_html.text
    self_form = r_html.text.split('id="create-self-key-form"', 1)[1].split("</form>", 1)[0]
    admin_form = r_html.text.split('id="create-admin-key-form"', 1)[1].split("</form>", 1)[0]
    edit_scopes = r_html.text.split('id="edit-key-scopes"', 1)[1].split("</div>", 1)[0]
    for scope in ("agy", "memory", "memory_relay"):
        assert f'value="{scope}"' not in self_form
        assert f'<input type="checkbox" name="scopes" value="{scope}" />' in admin_form
        assert f'<input type="checkbox" value="{scope}" />' in edit_scopes
    assert "admin-keys-container" in r_html.text
    assert "admin-jobs-container" in r_html.text
    assert "edit-key-unlimited" in r_html.text
    assert "cdn." not in r_html.text

    # /admin returns the same SPA HTML
    r_admin = client.get("/admin")
    assert r_admin.status_code == 200
    assert r_admin.text == r_html.text

    # Static assets are served
    r_css = client.get("/static/app.css")
    assert r_css.status_code == 200
    assert "--bg:" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/v1/sso/me" in r_js.text
    assert "/v1/sso/keys/bind" in r_js.text
    assert "binding_required" in r_js.text
    assert "me.user.is_admin" in r_js.text
    assert "ov-host-body" in r_js.text
    assert "/v1/sso/admin/keys" in r_js.text

def test_sso_fail_closed_when_proxy_secret_missing(
    temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSO_PROXY_SECRET", "")
    monkeypatch.setenv("SSO_ALLOW_UNVERIFIED_HEADERS", "false")
    reset_settings_cache()
    app = create_app(load_settings())
    with TestClient(app) as tc:
        r = tc.get(
            "/v1/sso/me",
            headers=_sso_headers("attacker", groups="admins"),
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "sso_misconfigured"
