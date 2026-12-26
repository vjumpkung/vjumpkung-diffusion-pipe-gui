"""Test data builders shared by backend tests."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from httpx import AsyncClient

from app.config import Settings
from app.domain.presets import get_preset

REPO_ROOT = Path(__file__).resolve().parents[2]
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9ZlWQAAAAASUVORK5CYII="
)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    workspace = tmp_path / "workspace"
    settings = Settings(
        repo_root=REPO_ROOT,
        workspace_root=workspace,
        data_root=workspace / ".diffusion-pipe-gui",
        web_dir=tmp_path / "web",
        dp_dir=tmp_path / "diffusion-pipe",
        dp_python=tmp_path / "diffusion-pipe" / ".venv" / "bin" / "python",
        dp_launcher=None,
        runtime_mode="demo",
        password=None,
        cookie_secure=False,
        max_upload_bytes=2 * 1024 * 1024,
        demo_step_delay=0.002,
        version="0.1.0-test",
        upstream_reference="test-reference",
    )
    return settings.model_copy(update=overrides)


def training_payload(
    preset_id: str,
    dataset_id: str,
    *,
    name: str = "Test run",
    output_folder: str = "training_runs/test-run",
) -> dict[str, Any]:
    preset = get_preset(preset_id)
    model: dict[str, str] = {}
    for field in preset.fields:
        if field.kind == "path":
            model[field.key] = f"/models/{preset.id}/{field.key}" if field.required else ""
        else:
            model[field.key] = field.default or ""
    training = preset.training_defaults.model_dump(mode="json")
    adapter = preset.adapter_defaults.model_dump(mode="json")
    adapter.pop("type", None)
    optimizer = preset.optimizer_defaults.model_dump(mode="json")
    return {
        "name": name,
        "preset_id": preset_id,
        "adapter_mode": "lora",
        "output_folder": output_folder,
        "dataset_id": dataset_id,
        "model": model,
        "training": training,
        "adapter": adapter,
        "optimizer": optimizer,
        "launch": {
            "num_gpus": 1,
            "cache_only": False,
            "regenerate_cache": False,
            "trust_cache": False,
            "resume_mode": "none",
            "checkpoint_name": "",
            "master_port": 29500,
        },
        "overrides_toml": "",
    }


async def create_dataset(
    client: AsyncClient, name: str = "Test dataset", *, upload: bool = True
) -> dict[str, Any]:
    response = await client.post(
        "/api/datasets",
        json={"name": name, "description": "A tiny dataset for tests"},
    )
    assert response.status_code == 201, response.text
    dataset = response.json()
    if upload:
        folder_id = dataset["folders"][0]["id"]
        upload_response = await client.post(
            f"/api/datasets/{dataset['id']}/folders/{folder_id}/uploads",
            files=[
                ("files", ("cat.png", PNG_BYTES, "image/png")),
                ("files", ("cat.txt", b"a cat, watercolor", "text/plain")),
                ("files", ("dog.png", PNG_BYTES, "image/png")),
                ("files", ("dog.txt", b"a dog, sketch", "text/plain")),
            ],
        )
        assert upload_response.status_code == 200, upload_response.text
        dataset = upload_response.json()
    return dataset


async def wait_for_job(
    client: AsyncClient,
    job_id: str,
    statuses: Iterable[str] = ("completed",),
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    targets = set(statuses)
    deadline = asyncio.get_running_loop().time() + timeout
    last: dict[str, Any] = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] in targets:
            return last
        await asyncio.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not reach {targets}; last state: {last}")
