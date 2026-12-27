"""System status, resource sampling, auth, throttling and fetch-metadata tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from app.factory import create_app
from tests.support import make_settings


@pytest.fixture
async def locked_api(tmp_path: Path) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    settings = make_settings(tmp_path, password="correct horse battery staple", mcp_enabled=False)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app


async def test_health_and_system_status_describe_demo_runtime(
    client: httpx.AsyncClient,
) -> None:
    health = await client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    status = await client.get("/api/system/status")
    assert status.status_code == 200
    body = status.json()
    assert body["version"] == "0.1.0-test"
    assert body["auth_required"] is False
    assert body["authenticated"] is True
    assert body["runtime"]["mode"] == "demo"
    assert body["runtime"]["ready"] is True
    assert "simulation" in body["runtime"]["description"].lower()
    assert body["paths"]["workspace"].endswith("workspace")
    assert body["upstream"]["repo_url"] == "https://github.com/tdrussell/diffusion-pipe"
    assert body["limits"]["max_upload_bytes"] == 2 * 1024 * 1024

    runtime = await client.get("/api/system/runtime")
    assert runtime.status_code == 200
    assert runtime.json()["runtime"]["mode"] == "demo"


async def test_resources_returns_cpu_ram_and_gpu_shape(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/system/resources")
    assert response.status_code == 200
    resources = response.json()["resources"]
    assert 0 <= resources["cpu_percent"] <= 100
    assert resources["cpu_logical_cores"] >= 1
    assert resources["ram_total_bytes"] > 0
    assert isinstance(resources["gpus"], list)
    assert "captured_at" in resources


async def test_presets_catalogue_is_complete(client: httpx.AsyncClient) -> None:
    response = await client.get("/api/presets")
    assert response.status_code == 200
    presets = response.json()["presets"]
    ids = [preset["id"] for preset in presets]
    assert ids == [
        "sdxl",
        "flux",
        "chroma",
        "lumina_2",
        "qwen_image",
        "z_image",
        "flux2",
        "hunyuan_video",
        "wan21",
        "ltx_video",
        "flux_kontext",
        "wan22",
        "qwen_image_edit",
        "hunyuan_image",
        "auraflow",
        "hunyuan_video_15",
        "anima",
        "ernie_image",
        "ltx2",
        "ideogram4",
        "krea2",
        "minimax_h3",
        "qwen_image21",
        "moss_image",
        "minimax_h3_image",
        "cosmos",
        "hidream",
        "sd3",
        "cosmos_predict2",
        "omnigen2",
    ]
    assert len(ids) == 30
    assert len({preset["id"] for preset in presets}) == len(presets)
    for preset in presets:
        assert preset["fields"], preset["id"]
        assert preset["supports_lora"] is True
        assert preset["training_defaults"]["epochs"] >= 1
        assert preset["optimizer_defaults"]["type"]
        assert preset["downloads"], preset["id"]
        for download in preset["downloads"]:
            assert download["label"].strip()
            assert download["repo"].count("/") == 1, (preset["id"], download["repo"])
            assert " " not in download["repo"]
            assert isinstance(download["files"], list)
            assert isinstance(download["targets"], list)
            assert isinstance(download["auto_download"], bool)
            assert isinstance(download["note"], str)
        assert preset["download_paths"], preset["id"]
        field_keys = {field["key"] for field in preset["fields"]}
        for default_path in preset["download_paths"]:
            assert default_path["field"] in field_keys
            assert default_path["path"]
        field_keys = {field["key"] for field in preset["fields"]}
        for field in preset["fields"]:
            if field["kind"] == "select" or (field["kind"] == "number" and field["required"]):
                assert field["default"] is not None, (preset["id"], field["key"])
        assert field_keys, preset["id"]
    by_id = {preset["id"]: preset for preset in presets}
    assert by_id["hunyuan_video"]["supports_full_finetune"] is False
    assert by_id["ltx_video"]["supports_full_finetune"] is False
    assert by_id["sdxl"]["supports_full_finetune"] is True
    assert by_id["cosmos"]["supports_full_finetune"] is False
    assert by_id["hidream"]["supports_full_finetune"] is False
    assert by_id["sd3"]["supports_full_finetune"] is False
    assert by_id["omnigen2"]["supports_full_finetune"] is False
    assert by_id["wan22"]["supports_full_finetune"] is True
    assert by_id["hunyuan_video_15"]["supports_full_finetune"] is True
    assert by_id["qwen_image21"]["supports_full_finetune"] is True
    assert by_id["minimax_h3_image"]["supports_full_finetune"] is True
    assert by_id["flux2"]["media_kind"] == "image"
    assert by_id["flux"]["downloads"][0]["repo"] == "black-forest-labs/FLUX.1-dev"
    assert by_id["qwen_image"]["downloads"][0]["repo"] == "Qwen/Qwen-Image"
    assert by_id["z_image"]["downloads"][1]["repo"] == "ostris/zimage_turbo_training_adapter"
    assert by_id["minimax_h3_image"]["downloads"][1]["repo"] == (
        "circlestone-labs/MiniMax-H3-Image-Undistill-Lora"
    )
    z_image_fields = {field["key"]: field for field in by_id["z_image"]["fields"]}
    assert z_image_fields["merge_adapter"]["required"] is False


async def test_auth_required_protects_api_and_cookie_session_works(
    locked_api: tuple[httpx.AsyncClient, FastAPI],
) -> None:
    client, _app = locked_api
    status = await client.get("/api/auth/status")
    assert status.json() == {"required": True, "authenticated": False}

    protected = await client.get("/api/jobs")
    assert protected.status_code == 401
    assert protected.json()["detail"] == "Authentication required."

    wrong = await client.post("/api/auth/login", json={"password": "nope"})
    assert wrong.status_code == 401
    assert "set-cookie" not in wrong.headers

    bearer = await client.get(
        "/api/jobs", headers={"Authorization": "Bearer correct horse battery staple"}
    )
    assert bearer.status_code == 200

    login = await client.post("/api/auth/login", json={"password": "correct horse battery staple"})
    assert login.status_code == 204
    cookie_header = login.headers["set-cookie"]
    assert "dpg_session=" in cookie_header
    assert "HttpOnly" in cookie_header
    assert "samesite=strict" in cookie_header.lower()

    status_after = await client.get("/api/auth/status")
    assert status_after.json() == {"required": True, "authenticated": True}
    assert (await client.get("/api/jobs")).status_code == 200

    logout = await client.post("/api/auth/logout")
    assert logout.status_code == 204
    assert (await client.get("/api/jobs")).status_code == 401
    assert (await client.get("/api/auth/status")).json()["authenticated"] is False


async def test_repeated_bad_logins_are_throttled_globally(
    locked_api: tuple[httpx.AsyncClient, FastAPI],
) -> None:
    client, _app = locked_api
    for _ in range(5):
        response = await client.post("/api/auth/login", json={"password": "wrong"})
        assert response.status_code == 401
    throttled = await client.post(
        "/api/auth/login", json={"password": "correct horse battery staple"}
    )
    assert throttled.status_code == 429
    assert int(throttled.headers["retry-after"]) >= 1


async def test_cross_site_fetch_metadata_is_rejected(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/api/datasets",
        json={"name": "Cross site"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert response.status_code == 403
    assert "Cross-site" in response.json()["detail"]
    same_origin = await client.get("/api/jobs", headers={"Sec-Fetch-Site": "same-origin"})
    assert same_origin.status_code == 200


async def test_missing_frontend_build_returns_actionable_root(
    client: httpx.AsyncClient,
) -> None:
    response = await client.get("/")
    assert response.status_code == 503
    assert "pnpm build" in response.json()["detail"]


def test_settings_reject_unknown_runtime_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DIFFUSION_PIPE_GUI_RUNTIME", "magic")
    with pytest.raises(ValueError, match="deepspeed"):
        make_settings(tmp_path).from_env(tmp_path)
