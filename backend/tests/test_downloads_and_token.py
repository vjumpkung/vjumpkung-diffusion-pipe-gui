"""HF token settings, model download endpoints and first-training auto-download."""

from __future__ import annotations

import asyncio
import tomllib
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI

from app.config import Settings
from app.container import AppContainer
from app.domain.entities import DownloadProgress, RuntimeInfo
from app.factory import create_app
from tests.support import create_dataset, make_settings, training_payload, wait_for_job


async def test_hf_token_is_saved_cleared_and_never_leaked(
    client: httpx.AsyncClient,
    app: FastAPI,
    settings: Settings,
) -> None:
    container = cast(AppContainer, app.state.container)
    status = (await client.get("/api/system/status")).json()
    assert status["hf_token_configured"] is False
    assert status["hf_token_source"] == "none"

    empty = await client.put("/api/settings/hf-token", json={"token": "   "})
    assert empty.status_code == 422

    token = "hf_settings_test_secret"
    saved = await client.put("/api/settings/hf-token", json={"token": token})
    assert saved.status_code == 200
    assert saved.json() == {"configured": True, "source": "settings"}
    assert token not in saved.text

    status_after = await client.get("/api/system/status")
    assert status_after.json()["hf_token_configured"] is True
    assert status_after.json()["hf_token_source"] == "settings"
    assert token not in status_after.text
    assert container.hf_token.token() == token
    assert (settings.data_root / "settings.json").is_file()

    cleared = await client.delete("/api/settings/hf-token")
    assert cleared.status_code == 204
    status_cleared = (await client.get("/api/system/status")).json()
    assert status_cleared["hf_token_configured"] is False
    assert status_cleared["hf_token_source"] == "none"
    assert container.hf_token.token() is None


async def test_environment_hf_token_is_fallback_and_settings_token_overrides(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path, hf_token="hf_environment_test")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            status = (await client.get("/api/system/status")).json()
            assert status["hf_token_configured"] is True
            assert status["hf_token_source"] == "environment"

            await client.put("/api/settings/hf-token", json={"token": "hf_saved_override"})
            overridden = (await client.get("/api/system/status")).json()
            assert overridden["hf_token_source"] == "settings"

            await client.delete("/api/settings/hf-token")
            fallback = (await client.get("/api/system/status")).json()
            assert fallback["hf_token_source"] == "environment"
            container = cast(AppContainer, app.state.container)
            assert container.hf_token.token() == "hf_environment_test"


async def test_download_page_fetches_preset_files_with_saved_token(
    client: httpx.AsyncClient,
    app: FastAPI,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = cast(AppContainer, app.state.container)
    calls: list[tuple[str, tuple[str, ...], Path, str | None]] = []

    async def fake_download(
        *,
        repo: str,
        files: Sequence[str],
        destination: Path,
        token: str | None,
        on_progress: Callable[[DownloadProgress], None],
    ) -> None:
        calls.append((repo, tuple(files), destination, token))
        downloaded = 0
        for relative in files:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fake-model")
            downloaded += len(b"fake-model")
        on_progress(
            DownloadProgress(
                downloaded_bytes=downloaded,
                total_bytes=downloaded,
                files_downloaded=len(files),
                files_total=len(files),
                current_file=None,
            )
        )

    monkeypatch.setattr(container.downloader, "download_repository", fake_download)
    await client.put("/api/settings/hf-token", json={"token": "hf_download_test"})
    started = await client.post("/api/downloads", json={"preset_id": "sdxl"})
    assert started.status_code == 202, started.text
    task = started.json()["task"]
    assert task["preset_id"] == "sdxl"
    assert task["status"] in {"queued", "running", "completed"}

    deadline = asyncio.get_running_loop().time() + 5
    overview: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        overview = (await client.get("/api/downloads")).json()
        finished = next(item for item in overview["tasks"] if item["id"] == task["id"])
        if finished["status"] in {"completed", "failed"}:
            task = finished
            break
        await asyncio.sleep(0.03)
    assert task["status"] == "completed", task
    assert task["files_downloaded"] == 1
    assert task["downloaded_bytes"] == len(b"fake-model")
    assert calls[0][0] == "stabilityai/stable-diffusion-xl-base-1.0"
    assert calls[0][1] == ("sd_xl_base_1.0.safetensors",)
    assert calls[0][3] == "hf_download_test"
    target = (
        settings.workspace_root
        / "models"
        / "sdxl"
        / "stabilityai"
        / "stable-diffusion-xl-base-1.0"
        / "sd_xl_base_1.0.safetensors"
    )
    assert target.read_bytes() == b"fake-model"
    sdxl = next(item for item in overview["presets"] if item["preset_id"] == "sdxl")
    assert sdxl["downloaded"] is True
    assert sdxl["files_existing"] == sdxl["files_total"] >= 1

    # Starting the same preset again reuses the completed files quickly.
    duplicate = await client.post("/api/downloads", json={"preset_id": "sdxl"})
    assert duplicate.status_code == 202
    assert duplicate.json()["task"]["id"] != task["id"]


class _FakeRunningTraining:
    @property
    def pid(self) -> int:
        return 4242

    async def read_lines(self) -> AsyncIterator[str]:
        yield "[Step 0001/0001] epoch=1 loss=0.1 lr=2e-5 grad_norm=1.0"

    async def wait(self) -> int:
        return 0

    async def terminate(self) -> None:
        return None


async def test_first_real_training_auto_downloads_missing_managed_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_settings(tmp_path, runtime_mode="deepspeed")
    app = create_app(settings)
    container = cast(AppContainer, app.state.container)
    fake_runtime = RuntimeInfo(
        mode="deepspeed",
        ready=True,
        problem=None,
        hint=None,
        dp_dir=str(settings.dp_dir),
        train_script=str(settings.dp_dir / "train.py"),
        python_executable=str(settings.dp_python),
        launcher="deepspeed",
        working_dir=str(tmp_path),
        upstream_commit=None,
        platform="linux",
        description="Fake test runtime",
    )
    monkeypatch.setattr(container.runtime_inspector, "inspect", lambda: fake_runtime)

    downloaded: list[str] = []

    async def fake_download(
        *,
        repo: str,
        files: Sequence[str],
        destination: Path,
        token: str | None,
        on_progress: Callable[[DownloadProgress], None],
    ) -> None:
        downloaded.append(repo)
        for relative in files:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"auto-model")
        on_progress(
            DownloadProgress(
                downloaded_bytes=len(files) * len(b"auto-model"),
                total_bytes=len(files) * len(b"auto-model"),
                files_downloaded=len(files),
                files_total=len(files),
                current_file=None,
            )
        )

    monkeypatch.setattr(container.downloader, "download_repository", fake_download)
    launched: list[list[str]] = []

    async def fake_launch(argv: list[str], cwd: str, log_path: Path) -> _FakeRunningTraining:
        _ = (cwd, log_path)
        launched.append(argv)
        return _FakeRunningTraining()

    monkeypatch.setattr(container.launcher, "launch", fake_launch)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            dataset = await create_dataset(client, "Auto download dataset")
            payload = training_payload("sdxl", dataset["id"])
            payload["model"]["checkpoint_path"] = ""
            payload["training"]["epochs"] = 1
            payload["training"]["max_steps"] = 1
            payload["training"]["save_every_n_epochs"] = 1
            preview = (await client.post("/api/training/preview", json=payload)).json()
            assert preview["valid"] is True, preview["errors"]
            expected_path = (
                settings.workspace_root
                / "models"
                / "sdxl"
                / "stabilityai"
                / "stable-diffusion-xl-base-1.0"
                / "sd_xl_base_1.0.safetensors"
            )
            preview_config = tomllib.loads(preview["config_toml"])
            assert preview_config["model"]["checkpoint_path"] == str(expected_path)
            assert any(warning["field"] == "model" for warning in preview["warnings"]), preview[
                "warnings"
            ]

            queued = await client.post("/api/training/jobs", json=payload)
            assert queued.status_code == 202, queued.text
            job = queued.json()
            started = await client.post("/api/queue/start")
            assert started.status_code == 202, started.text
            finished = await wait_for_job(client, job["id"])
            assert finished["status"] == "completed", finished
            assert downloaded == ["stabilityai/stable-diffusion-xl-base-1.0"]
            assert expected_path.read_bytes() == b"auto-model"
            assert launched
            log = (await client.get(f"/api/jobs/{job['id']}/logs")).json()["content"]
            assert "PREPARING MODEL FILES" in log
            assert "MODEL DOWNLOAD COMPLETE" in log
