"""The MCP endpoint: tools are thin in-process calls to the REST routes."""

from __future__ import annotations

import base64
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import httpx
import httpx2
import pytest
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError

from app.config import Settings
from app.container import AppContainer
from app.domain.entities import DownloadProgress
from app.factory import create_app
from app.mcp_server import format as fmt
from app.mcp_server.loopback import error_for, path_segment
from tests.support import PNG_BYTES, REPO_ROOT, create_dataset, make_settings

PASSWORD = "mcp-secret-password"
MCP_URL = "http://testserver/api/mcp"
RPC_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}
EXPECTED_TOOLS = {
    "get_overview",
    "list_presets",
    "get_preset",
    "set_hf_token",
    "list_datasets",
    "get_dataset",
    "create_dataset",
    "update_dataset",
    "delete_dataset",
    "export_dataset_toml",
    "add_dataset_folder",
    "update_dataset_folder",
    "delete_dataset_folder",
    "list_dataset_media",
    "upload_dataset_media",
    "view_dataset_media",
    "set_captions",
    "delete_dataset_media",
    "list_download_catalog",
    "start_model_download",
    "list_downloads",
    "get_download",
    "preview_training",
    "submit_training_job",
    "list_jobs",
    "get_job",
    "wait_for_job",
    "get_job_logs",
    "list_job_artifacts",
    "get_job_config",
    "cancel_job",
    "retry_job",
    "delete_job",
    "start_next_job",
}


@asynccontextmanager
async def mcp_session(
    app: FastAPI, headers: dict[str, str] | None = None
) -> AsyncIterator[Client[Any]]:
    """A real FastMCP client wired to the ASGI app in the current event loop."""

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
        **kwargs: Any,
    ) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app, raise_app_exceptions=False),
            headers=headers,
            timeout=timeout or httpx2.Timeout(30.0),
            auth=auth,
            follow_redirects=kwargs.get("follow_redirects", True),
        )

    transport = StreamableHttpTransport(MCP_URL, headers=headers, httpx_client_factory=factory)
    async with Client(transport) as client:
        yield client


@asynccontextmanager
async def mcp_app(tmp_path: Path, **overrides: Any) -> AsyncIterator[tuple[FastAPI, Settings]]:
    """Build an app with MCP enabled and own its lifespan in the test task."""
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        yield app, settings


async def call(client: Any, tool: str, /, **arguments: Any) -> dict[str, Any]:
    result = await client.call_tool(tool, arguments)
    return json.loads(result.content[0].text)


async def call_error(client: Any, tool: str, /, **arguments: Any) -> str:
    with pytest.raises(ToolError) as info:
        await client.call_tool(tool, arguments)
    return str(info.value)


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def rpc(method: str, params: dict[str, Any] | None = None, request_id: int = 1) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": params or {},
    }


# ---------------------------------------------------------------------------
# Catalog, instructions and schemas
# ---------------------------------------------------------------------------


async def test_tool_catalog_annotations_and_schemas(tmp_path: Path) -> None:
    async with mcp_app(tmp_path) as (app, _settings), mcp_session(app) as mcp:
        tools = {tool.name: tool for tool in await mcp.list_tools()}
        assert set(tools) == EXPECTED_TOOLS
        assert len(tools) == 34

        def hints(name: str) -> Any:
            return tools[name].annotations

        assert hints("get_overview").read_only_hint is True
        assert hints("preview_training").read_only_hint is True
        assert hints("submit_training_job").read_only_hint is False
        assert hints("submit_training_job").destructive_hint is False
        assert hints("delete_job").destructive_hint is True
        assert hints("delete_dataset").destructive_hint is True
        assert hints("delete_dataset_media").destructive_hint is True
        assert hints("update_dataset").idempotent_hint is True
        assert hints("update_dataset_folder").idempotent_hint is True
        assert hints("set_captions").idempotent_hint is True
        assert hints("start_model_download").open_world_hint is True
        assert all(
            hints(name).open_world_hint is False
            for name in EXPECTED_TOOLS - {"start_model_download"}
        )

        preview = tools["preview_training"].input_schema
        assert preview["required"] == ["preset_id"]
        training = preview["properties"]["training"]
        assert any(option.get("additionalProperties") is False for option in training["anyOf"])
        assert "epochs" in json.dumps(training)
        assert training["anyOf"][0]["description"]
        assert "launch" in preview["properties"]
        assert "checkpoint_name" in json.dumps(preview["properties"]["launch"])
        assert set(tools["submit_training_job"].input_schema["required"]) == {
            "preset_id",
            "name",
        }
        assert set(tools["list_presets"].input_schema["properties"]) == {
            "media_kind",
            "supports_full_finetune",
        }
        assert "image" in json.dumps(tools["list_presets"].input_schema)
        assert "video" in json.dumps(tools["list_presets"].input_schema)
        assert tools["get_job_logs"].input_schema["properties"]["tail_lines"]["maximum"] == 400
        assert tools["list_job_artifacts"].input_schema["properties"]["limit"]["maximum"] == 500
        assert tools["list_dataset_media"].input_schema["properties"]["limit"]["maximum"] == 500

        instructions = mcp.instructions or ""
        assert "get_overview" in instructions
        assert "start_next_job" in instructions
        assert "preview_training" in instructions
        assert len(instructions.split()) <= 700


# ---------------------------------------------------------------------------
# System, presets and HF token
# ---------------------------------------------------------------------------


async def test_overview_presets_and_hf_token(tmp_path: Path) -> None:
    async with mcp_app(tmp_path) as (app, _settings), mcp_session(app) as mcp:
        overview = await call(mcp, "get_overview", include_resources=False)
        assert overview["queue"] == {
            "state": "idle",
            "queued": 0,
            "running_job_id": None,
        }
        assert overview["runtime"]["mode"] == "demo"
        assert overview["runtime"]["ready"] is True
        assert overview["auth_required"] is False
        assert overview["authenticated"] is True
        assert overview["hf_token_configured"] is False
        assert overview["hf_token_source"] == "none"
        assert overview["queued_jobs"] == []
        assert overview["active_downloads"] == []
        assert "resources" not in overview

        full = await call(mcp, "get_overview")
        assert "resources" in full
        assert "gpus" in full["resources"]

        presets = await call(mcp, "list_presets")
        assert presets["total"] == 30
        assert len(presets["presets"]) == 30
        assert all("training_defaults" not in item for item in presets["presets"])
        videos = await call(mcp, "list_presets", media_kind="video")
        assert videos["presets"]
        assert all(item["media_kind"] == "video" for item in videos["presets"])
        no_full = await call(mcp, "list_presets", supports_full_finetune=False)
        assert no_full["presets"]
        assert all(item["supports_full_finetune"] is False for item in no_full["presets"])

        sdxl = await call(mcp, "get_preset", preset_id="sdxl")
        template = sdxl["request_template"]
        assert template["preset_id"] == "sdxl"
        assert template["model"]["checkpoint_path"]
        assert template["model"]["dtype"] == "bfloat16"
        assert template["dataset_id"] == "<id from list_datasets>"
        assert "name" in sdxl["missing_required"]
        assert "dataset_id" in sdxl["missing_required"]
        assert sdxl["downloads"]
        assert sdxl["download_paths"]
        assert sdxl["download_status"]["downloaded"] is False

        message = await call_error(mcp, "get_preset", preset_id="nope")
        assert "HTTP 404" in message and "list_presets" in message

        secret = "hf_mcp_secret_value_123"
        result = await mcp.call_tool("set_hf_token", {"hf_token": secret})
        assert secret not in result.content[0].text
        assert json.loads(result.content[0].text) == {
            "hf_token_configured": True,
            "hf_token_source": "settings",
        }
        overview_result = await mcp.call_tool("get_overview", {"include_resources": False})
        assert secret not in overview_result.content[0].text
        unchanged = await call(mcp, "set_hf_token")
        assert unchanged["hf_token_configured"] is True
        cleared = await call(mcp, "set_hf_token", hf_token="")
        assert cleared["hf_token_configured"] is False
        assert cleared["hf_token_source"] == "none"


# ---------------------------------------------------------------------------
# Datasets, folders, media and captions
# ---------------------------------------------------------------------------


async def test_dataset_media_workflow(tmp_path: Path) -> None:
    async with mcp_app(tmp_path) as (app, settings), mcp_session(app) as mcp:
        created = await call(mcp, "create_dataset", name="Cat set")
        dataset_id = created["id"]
        folder_id = created["folders"][0]["id"]
        assert created["folders"][0]["name"] == "images"
        assert created["folders"][0]["path"].startswith("datasets/")

        added = await call(
            mcp,
            "add_dataset_folder",
            dataset_id=dataset_id,
            name="extra",
            num_repeats=3,
        )
        extra = next(folder for folder in added["folders"] if folder["name"] == "extra")
        extra_id = extra["id"]
        renamed = await call(
            mcp,
            "update_dataset_folder",
            dataset_id=dataset_id,
            folder_id=extra_id,
            name="renamed",
        )
        renamed_folder = next(folder for folder in renamed["folders"] if folder["id"] == extra_id)
        assert renamed_folder["name"] == "renamed"
        assert renamed_folder["num_repeats"] == 3
        repeated = await call(
            mcp,
            "update_dataset_folder",
            dataset_id=dataset_id,
            folder_id=extra_id,
            num_repeats=5,
        )
        repeated_folder = next(folder for folder in repeated["folders"] if folder["id"] == extra_id)
        assert repeated_folder["name"] == "renamed"
        assert repeated_folder["num_repeats"] == 5

        uploaded = await call(
            mcp,
            "upload_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            filename="cat.png",
            content_base64=b64(PNG_BYTES),
            caption="a cat",
        )
        assert uploaded["media"]["media_name"] == "cat.png"
        assert uploaded["media"]["has_caption"] is True
        assert uploaded["media"]["caption"] == "a cat"
        second = await call(
            mcp,
            "upload_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            filename="dog.png",
            content_base64="data:image/png;base64," + b64(PNG_BYTES),
        )
        assert second["media"]["has_caption"] is False

        listing = await call(mcp, "list_dataset_media", dataset_id=dataset_id, folder_id=folder_id)
        assert listing["total"] == 2
        assert listing["missing_captions"] == 1
        by_name = {item["media_name"]: item for item in listing["media"]}
        assert by_name["cat.png"]["caption"] == "a cat"
        assert "caption" not in by_name["dog.png"]
        gaps = await call(
            mcp,
            "list_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            only_missing_captions=True,
        )
        assert [item["media_name"] for item in gaps["media"]] == ["dog.png"]

        captions = await call(
            mcp,
            "set_captions",
            dataset_id=dataset_id,
            folder_id=folder_id,
            captions={
                "dog": "a dog",
                "cat.png": "a cat on a mat",
                "ghost": "none",
            },
        )
        assert captions["updated"] == 2
        assert [item["name"] for item in captions["failed"]] == ["ghost"]
        folder_dir = settings.workspace_root / "datasets" / "library" / dataset_id / folder_id
        assert (folder_dir / "cat.txt").read_text(encoding="utf-8") == "a cat on a mat"

        image = await mcp.call_tool(
            "view_dataset_media",
            {"dataset_id": dataset_id, "folder_id": folder_id, "media_name": "cat.png"},
        )
        assert image.content[0].type == "image"
        assert image.content[0].mime_type == "image/png"
        assert base64.b64decode(image.content[0].data) == PNG_BYTES

        exported = await mcp.call_tool("export_dataset_toml", {"dataset_id": dataset_id})
        assert "directory" in exported.content[0].text

        before = await call(mcp, "get_dataset", dataset_id=dataset_id)
        assert "media" not in before["folders"][0]
        updated = await call(
            mcp,
            "update_dataset",
            dataset_id=dataset_id,
            name="Cat set v2",
            description="Updated",
        )
        assert updated["name"] == "Cat set v2"
        assert updated["description"] == "Updated"
        assert updated["options"] == before["options"]
        renamed_again = await call(mcp, "update_dataset", dataset_id=dataset_id, name="Cat set v3")
        assert renamed_again["description"] == "Updated"
        assert renamed_again["options"] == before["options"]
        with_media = await call(mcp, "get_dataset", dataset_id=dataset_id, include_media=True)
        assert any(media["media_name"] == "cat.png" for media in with_media["folders"][0]["media"])

        bad = await call_error(
            mcp,
            "upload_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            filename="bad.png",
            content_base64="!!! not base64 !!!",
        )
        assert bad.startswith("HTTP 422")
        too_big = await call_error(
            mcp,
            "upload_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            filename="huge.png",
            content_base64=b64(b"x" * 3_000_001),
        )
        assert too_big.startswith("HTTP 413") and "multipart" in too_big

        removed = await call(
            mcp,
            "delete_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            media_names=["cat.png", "ghost.png"],
        )
        assert removed["deleted"] == 1
        assert [item["name"] for item in removed["failed"]] == ["ghost.png"]
        assert not (folder_dir / "cat.txt").exists()
        refused_result = await call(
            mcp,
            "delete_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            media_names=["../outside"],
        )
        assert refused_result["deleted"] == 0
        assert refused_result["failed"][0]["error"].startswith("HTTP 422")

        huge = folder_dir / "huge.png"
        huge.write_bytes(b"0" * (2 * 1024 * 1024 + 1))
        large = await call_error(
            mcp,
            "view_dataset_media",
            dataset_id=dataset_id,
            folder_id=folder_id,
            media_name="huge.png",
        )
        assert large.startswith("HTTP 413")
        assert (
            f"http://testserver/api/datasets/{dataset_id}/folders/{folder_id}/media/huge.png"
            in large
        )

        folder_deleted = await call(
            mcp, "delete_dataset_folder", dataset_id=dataset_id, folder_id=extra_id
        )
        assert [folder["id"] for folder in folder_deleted["folders"]] == [folder_id]

        path_attack = await call_error(mcp, "delete_dataset", dataset_id="folders/dogs")
        assert path_attack.startswith("HTTP 422") and "single name" in path_attack
        assert (await call(mcp, "get_dataset", dataset_id=dataset_id))["id"] == dataset_id

        deleted = await call(mcp, "delete_dataset", dataset_id=dataset_id)
        assert deleted == {"deleted": dataset_id}
        message = await call_error(mcp, "get_dataset", dataset_id=dataset_id)
        assert message.startswith("HTTP 404") and "list_*" in message


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


async def test_downloads_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with mcp_app(tmp_path) as (app, settings):
        await _run_downloads_flow(app, settings, monkeypatch)


async def _run_downloads_flow(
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
    async with mcp_session(app) as mcp:
        await call(mcp, "set_hf_token", hf_token="hf_mcp_download_test")
        catalog = await call(mcp, "list_download_catalog")
        assert catalog["total"] == 30
        sdxl = next(item for item in catalog["presets"] if item["preset_id"] == "sdxl")
        assert sdxl["downloaded"] is False
        assert sdxl["downloads"][0]["repo"] == "stabilityai/stable-diffusion-xl-base-1.0"
        video_catalog = await call(mcp, "list_download_catalog", media_kind="video")
        assert video_catalog["presets"]
        assert all(item["media_kind"] == "video" for item in video_catalog["presets"])

        started = await call(mcp, "start_model_download", preset_id="sdxl")
        assert started["preset_id"] == "sdxl"
        done = await call(
            mcp,
            "get_download",
            download_id=started["id"],
            wait_seconds=20,
        )
        assert done["status"] == "completed"
        assert done["progress_percent"] == 100.0
        assert done["files_downloaded"] == 1
        assert calls and calls[0][0] == "stabilityai/stable-diffusion-xl-base-1.0"
        assert calls[0][3] == "hf_mcp_download_test"
        target = (
            settings.workspace_root
            / "models"
            / "sdxl"
            / "stabilityai"
            / "stable-diffusion-xl-base-1.0"
            / "sd_xl_base_1.0.safetensors"
        )
        assert target.read_bytes() == b"fake-model"

        assert (await call(mcp, "list_downloads", active_only=True))["downloads"] == []
        listed = await call(mcp, "list_downloads")
        assert [item["id"] for item in listed["downloads"]] == [started["id"]]
        refreshed = await call(mcp, "list_download_catalog")
        sdxl_after = next(item for item in refreshed["presets"] if item["preset_id"] == "sdxl")
        assert sdxl_after["downloaded"] is True
        message = await call_error(mcp, "get_download", download_id="missing")
        assert message.startswith("HTTP 404") and "list_downloads" in message


# ---------------------------------------------------------------------------
# Training, queue, logs and outputs
# ---------------------------------------------------------------------------


async def test_preview_submit_run_logs_artifacts_and_queue(
    tmp_path: Path,
) -> None:
    async with mcp_app(tmp_path) as (app, _settings), mcp_session(app) as mcp:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            await _run_training_flow(client, mcp)


async def _run_training_flow(client: httpx.AsyncClient, mcp: Any) -> None:
    dataset = await create_dataset(client, "MCP training")
    empty = await call(mcp, "preview_training", preset_id="sdxl")
    assert empty["valid"] is False
    assert empty["errors"]
    assert (await call(mcp, "list_jobs"))["total"] == 0

    preset = await call(mcp, "get_preset", preset_id="sdxl")
    template = preset["request_template"]
    args = {
        key: template[key]
        for key in (
            "preset_id",
            "adapter_mode",
            "dataset_id",
            "output_folder",
            "model",
            "training",
            "adapter",
            "optimizer",
            "launch",
            "overrides_toml",
        )
    }
    args.update(
        name="MCP run",
        dataset_id=dataset["id"],
        output_folder="training_runs/mcp-run",
    )
    args["training"] = {
        **template["training"],
        "epochs": 1,
        "max_steps": 3,
        "save_every_n_epochs": 1,
    }
    preview = await call(mcp, "preview_training", **args)
    assert preview["valid"] is True, preview
    assert preview["errors"] == []
    assert "train.toml" in preview["command"]
    assert "[model]" in preview["config_toml"]
    assert "directory" in preview["dataset_toml"]
    assert preview["output_dir"] == "training_runs/mcp-run"
    assert (await call(mcp, "list_jobs"))["total"] == 0

    submitted = await call(mcp, "submit_training_job", **args)
    job = submitted["job"]
    assert job["status"] == "queued"
    assert "start_next_job" in submitted["note"]
    second = (
        await call(
            mcp,
            "submit_training_job",
            **{
                **args,
                "name": "MCP run 2",
                "output_folder": "training_runs/mcp-run-2",
            },
        )
    )["job"]
    queued = await call(mcp, "list_jobs", status="queued")
    assert queued["total"] == 2
    positions = {item["id"]: item["queue_position"] for item in queued["jobs"]}
    assert positions[job["id"]] == 0
    assert positions[second["id"]] == 1
    assert (await call(mcp, "get_job_logs", job_id=second["id"]))["eof"] is False

    started = await call(mcp, "start_next_job")
    assert started["job"]["id"] == job["id"]
    assert started["job"]["status"] in {"running", "completed"}
    finished = await call(mcp, "wait_for_job", job_id=job["id"], timeout_seconds=20)
    assert finished["status"] == "completed", finished
    assert finished["timed_out"] is False
    assert finished["progress"]["step"] == 3
    assert finished["output_dir"] == "training_runs/mcp-run"
    assert (await call(mcp, "get_job", job_id=second["id"]))["status"] == "queued"

    tail = await call(mcp, "get_job_logs", job_id=job["id"])
    assert "TRAINING COMPLETE!" in tail["log"]
    assert tail["eof"] is True
    assert tail["next_offset"] > 0
    idle = await call(mcp, "get_job_logs", job_id=job["id"], offset=tail["next_offset"])
    assert idle["log"] == ""
    assert idle["eof"] is True
    assert idle["next_offset"] == tail["next_offset"]

    page = await call(mcp, "list_job_artifacts", job_id=job["id"], limit=2)
    assert page["returned"] == 2
    assert page["next_offset"] == 2
    rest = await call(
        mcp,
        "list_job_artifacts",
        job_id=job["id"],
        offset=page["next_offset"],
        limit=100,
    )
    files = page["files"] + rest["files"]
    assert len(files) == page["total"] >= 4
    assert page["zip_url"].endswith(f"/api/jobs/{job['id']}/download")
    downloaded = await client.get(files[0]["download_url"].removeprefix("http://testserver"))
    assert downloaded.status_code == 200
    archive = await client.get(page["zip_url"].removeprefix("http://testserver"))
    assert archive.status_code == 200
    assert archive.headers["content-type"].startswith("application/zip")

    raw_job = (await client.get(f"/api/jobs/{job['id']}")).json()
    config = await call(mcp, "get_job_config", job_id=job["id"])
    assert config["config_toml"] == raw_job["config_toml"]
    assert config["dataset_toml"] == raw_job["dataset_toml"]
    assert config["command"] == raw_job["command"]
    assert config["launch"]["num_gpus"] == 1

    cancelled = await call(mcp, "cancel_job", job_id=second["id"])
    assert cancelled["status"] == "cancelled"
    retried = await call(mcp, "retry_job", job_id=second["id"])
    retry_job = retried["job"]
    assert retry_job["status"] == "queued"
    assert retry_job["id"] != second["id"]
    assert "start_next_job" in retried["note"]
    deleted = await call(mcp, "delete_job", job_id=second["id"])
    assert deleted == {"deleted": second["id"]}
    missing = await call_error(mcp, "get_job", job_id=second["id"])
    assert missing.startswith("HTTP 404")
    not_retryable = await call_error(mcp, "retry_job", job_id=job["id"])
    assert not_retryable.startswith("HTTP 409")

    started_retry = await call(mcp, "start_next_job")
    assert started_retry["job"]["id"] == retry_job["id"]
    retry_finished = await call(mcp, "wait_for_job", job_id=retry_job["id"], timeout_seconds=20)
    assert retry_finished["status"] == "completed"
    await call(mcp, "delete_job", job_id=retry_job["id"])


async def test_invalid_path_segments_are_refused(tmp_path: Path) -> None:
    async with mcp_app(tmp_path) as (app, _settings), mcp_session(app) as mcp:
        for bad in ("a/b", "a\\b", ".", "..", ""):
            for tool, arguments in (
                ("get_job", {"job_id": bad}),
                ("get_dataset", {"dataset_id": bad}),
                ("get_download", {"download_id": bad}),
            ):
                message = await call_error(mcp, tool, **arguments)
                assert message.startswith("HTTP 422"), (tool, message)
                assert "single name" in message
    with pytest.raises(ToolError):
        path_segment("../outside")


# ---------------------------------------------------------------------------
# Transport, authentication and configuration
# ---------------------------------------------------------------------------


async def test_authenticated_tool_calls_forward_credentials(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path, password=PASSWORD))
    headers = {"Authorization": f"Bearer {PASSWORD}"}
    async with app.router.lifespan_context(app):
        async with mcp_session(app, headers=headers) as mcp:
            overview = await call(mcp, "get_overview", include_resources=False)
            assert overview["auth_required"] is True
            assert overview["authenticated"] is True
            created = await call(mcp, "create_dataset", name="Authed")
            assert created["name"] == "Authed"

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as rest:
            refused = await rest.post(
                "/api/mcp",
                json=rpc("tools/list"),
                headers=RPC_HEADERS,
            )
            assert refused.status_code == 401
            assert "www-authenticate" not in refused.headers
            assert refused.json() == {"detail": "Authentication required."}

            wrong = await rest.post(
                "/api/mcp",
                json=rpc("tools/list"),
                headers={**RPC_HEADERS, "Authorization": "Bearer wrong"},
            )
            assert wrong.status_code == 401

            bearer = {**RPC_HEADERS, "Authorization": f"Bearer {PASSWORD}"}
            initialized = await rest.post(
                "/api/mcp",
                json=rpc(
                    "initialize",
                    {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "pytest", "version": "1"},
                    },
                ),
                headers=bearer,
            )
            assert initialized.status_code == 200
            result = initialized.json()["result"]
            assert result["serverInfo"]["name"] == "Diffusion Pipe GUI"
            assert "get_overview" in result["instructions"]
            listed = await rest.post(
                "/api/mcp", json=rpc("tools/list", request_id=2), headers=bearer
            )
            assert len(listed.json()["result"]["tools"]) == 34
            called = await rest.post(
                "/api/mcp",
                json=rpc(
                    "tools/call",
                    {"name": "get_overview", "arguments": {"include_resources": False}},
                    request_id=3,
                ),
                headers=bearer,
            )
            assert (
                json.loads(called.json()["result"]["content"][0]["text"])["authenticated"] is True
            )

            assert (
                await rest.post("/api/auth/login", json={"password": PASSWORD})
            ).status_code == 204
            via_cookie = await rest.post(
                "/api/mcp",
                json=rpc("tools/call", {"name": "list_jobs", "arguments": {}}, request_id=4),
                headers=RPC_HEADERS,
            )
            assert via_cookie.status_code == 200
            assert "result" in via_cookie.json()

            cross_site = await rest.post(
                "/api/mcp",
                json=rpc("tools/list"),
                headers={**bearer, "Sec-Fetch-Site": "cross-site"},
            )
            assert cross_site.status_code == 403
            assert (await rest.get("/api/mcp", headers=bearer)).status_code == 405
            too_big = await rest.post(
                "/api/mcp",
                content=b"x" * (4 * 1024 * 1024 + 1),
                headers=bearer,
            )
            assert too_big.status_code == 413


async def test_loopback_host_and_origin_are_guarded(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as rest:
            body = rpc("tools/list")
            bad_host = await rest.post(
                "/api/mcp",
                json=body,
                headers={**RPC_HEADERS, "Host": "evil.example"},
            )
            assert bad_host.status_code == 421
            good_host = await rest.post(
                "/api/mcp",
                json=body,
                headers={**RPC_HEADERS, "Host": "127.0.0.1:8000"},
            )
            assert good_host.status_code == 200
            bad_origin = await rest.post(
                "/api/mcp",
                json=body,
                headers={**RPC_HEADERS, "Origin": "http://evil.example"},
            )
            assert bad_origin.status_code == 403


async def test_the_endpoint_can_be_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(make_settings(tmp_path, mcp_enabled=False))
    assert not hasattr(app.state, "mcp_http")
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as rest:
            response = await rest.post("/api/mcp", json=rpc("tools/list"), headers=RPC_HEADERS)
            assert response.status_code == 404
            assert response.json() == {"detail": "Not Found"}
            assert (await rest.get("/api/system/status")).status_code == 200

    monkeypatch.setenv("DIFFUSION_PIPE_GUI_MCP", "0")
    assert Settings.from_env(repo_root=REPO_ROOT).mcp_enabled is False
    monkeypatch.setenv("DIFFUSION_PIPE_GUI_MCP", "1")
    assert Settings.from_env(repo_root=REPO_ROOT).mcp_enabled is True


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_take_lines_holds_back_an_unterminated_line() -> None:
    lines, consumed = fmt.take_lines("one\ntwo\nthr", 10, final=False)
    assert lines == ["one", "two"] and consumed == len("one\ntwo\n")
    lines, consumed = fmt.take_lines("one\ntwo\nthr", 10, final=True)
    assert lines == ["one", "two", "thr"] and consumed is None
    lines, consumed = fmt.take_lines("a\nb\nc\n", 2, final=False)
    assert lines == ["a", "b"] and consumed == 4
    lines, consumed = fmt.take_lines("é\nb\n", 1, final=False)
    assert lines == ["é"] and consumed == len("é\n".encode())
    assert fmt.take_lines("", 5, final=False) == ([], None)
    assert fmt.take_lines("partial", 5, final=False) == ([], 0)
    assert fmt.take_lines("partial", 5, final=True) == (["partial"], None)


def test_tail_of_drops_the_cut_first_line_and_collapses_progress() -> None:
    lines, earlier = fmt.tail_of(
        "cut\x1b[1m off\nbar 1\rbar 2\rbar 3\n\nlast\n", 5, starts_mid_line=True
    )
    assert lines == ["bar 3", "last"] and earlier is True
    lines, earlier = fmt.tail_of("a\nb\nc\n", 2, starts_mid_line=False)
    assert lines == ["b", "c"] and earlier is True


def test_error_for_flattens_validation_errors_and_hints() -> None:
    response = httpx.Response(
        422,
        json={
            "detail": "The training configuration is not valid",
            "errors": [
                {
                    "field": "training.epochs",
                    "message": "Epochs must be between 1 and 1,000,000.",
                    "severity": "error",
                }
            ],
        },
    )
    message = str(error_for(response))
    assert message.startswith(
        "HTTP 422: The training configuration is not valid: "
        "training.epochs: Epochs must be between 1 and 1,000,000."
    )
    too_many = httpx.Response(
        429,
        headers={"Retry-After": "30"},
        json={"detail": "Too many failed login attempts"},
    )
    assert "Wait 30 seconds" in str(error_for(too_many))
    missing = httpx.Response(404, json={"detail": "Job 'x' was not found"})
    assert "list_*" in str(error_for(missing))
