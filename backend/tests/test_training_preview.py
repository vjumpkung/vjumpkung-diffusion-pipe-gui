"""Training preview tests: presets, snapshots, validation, overrides and runtime readiness."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import httpx

from app.domain.presets import list_presets
from app.factory import create_app
from tests.support import create_dataset, make_settings, training_payload


async def test_every_preset_renders_valid_upstream_shaped_toml(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Preview dataset")
    for preset in list_presets():
        payload = training_payload(preset.id, dataset["id"])
        response = await client.post("/api/training/preview", json=payload)
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["valid"] is True, (preset.id, preview["errors"])
        assert preview["errors"] == []
        assert preview["runtime"]["mode"] == "demo"
        assert preview["checks"] and all(check["ok"] for check in preview["checks"])
        assert "${" not in preview["config_toml"]
        config = tomllib.loads(preview["config_toml"])
        assert config["model"]["type"] == preset.model_type
        assert config["output_dir"].endswith("training_runs\\test-run") or config[
            "output_dir"
        ].endswith("training_runs/test-run")
        assert config["dataset"].endswith("dataset.toml")
        assert config["adapter"]["type"] == "lora"
        assert config["adapter"]["rank"] == preset.adapter_defaults.rank
        assert config["optimizer"]["type"] == preset.optimizer_defaults.type
        assert "monitoring" not in config
        assert "eval_datasets" not in config
        assert "max_steps" not in config
        if preset.optimizer_defaults.type == "automagic":
            assert "lr" not in config["optimizer"]
            assert config["optimizer"]["weight_decay"] == 0.01
        if preset.id == "qwen_image":
            assert config["blocks_to_swap"] == 8
            assert config["caching_batch_size"] == 8
            assert config["gradient_accumulation_steps"] == 4
        if preset.id in {"flux", "chroma"}:
            assert config["model"]["flux_shift"] is True
        if preset.id == "z_image":
            assert config["model"]["text_encoders"][0]["type"] == "lumina2"
            assert "merge_adapters" not in config["model"]
        if preset.id == "flux2":
            assert config["model"]["text_encoders"][0]["type"] == "flux2"
            assert config["model"]["shift"] == 3
        if preset.id == "wan22":
            assert config["model"]["min_t"] == 0.0
            assert config["model"]["max_t"] == 0.875
            assert config["model"]["transformer_path"].startswith("/models/wan22/")
        if preset.id == "wan21":
            assert config["model"]["type"] == "wan"
            assert "transformer_path" not in config["model"]
        if preset.id == "minimax_h3":
            assert config["model"]["type"] == "minimax_h3"
            assert config["model"]["audio_vae"].startswith("/models/minimax_h3/")
            assert config["model"]["cfg"] == 4
            assert config["model"]["text_encoders"][0]["type"] == "minimax"
            assert config["blocks_to_swap"] == 48
            assert config["activation_checkpointing"] == "unsloth"
        if preset.id == "minimax_h3_image":
            assert config["model"]["type"] == "minimax_h3"
            assert config["model"]["merge_adapters"] == ["/models/minimax_h3_image/merge_adapter"]
            assert "audio_vae" not in config["model"]
        if preset.id == "qwen_image21":
            assert config["model"]["type"] == "qwen_image21"
            assert config["model"]["text_encoders"][0]["type"] == "qwen_image"
            assert "merge_adapters" not in config["model"]
        if preset.id == "hunyuan_video_15":
            assert config["model"]["text_encoders"] == [
                {
                    "paths": [
                        "/models/hunyuan_video_15/text_encoder_path",
                        "/models/hunyuan_video_15/byt5_path",
                    ],
                    "type": "hunyuan_video_15",
                }
            ]
            assert "shift" not in config["model"]
        if preset.id == "ltx2":
            assert config["model"]["text_encoder"] == "/models/ltx2/text_encoder"
            assert config["model"]["diffusion_model_dtype"] == "float8"
            assert config["model"]["shift"] == 1.0
        if preset.id in {"ideogram4", "krea2", "moss_image"}:
            assert config["model"]["text_encoders"][0]["type"] == preset.id
        if preset.id == "ernie_image":
            assert config["model"]["text_encoders"][0]["type"] == "flux2"
            assert config["model"]["shift"] == 3.0
        if preset.id == "cosmos_predict2":
            assert config["model"]["transformer_dtype"] == "bfloat16"
            assert config["model"]["t5_path"].startswith("/models/cosmos_predict2/")
        if preset.id == "hidream":
            assert config["model"]["llama3_4bit"] is True
            assert config["model"]["flux_shift"] is False
        if preset.id == "auraflow":
            assert config["model"]["max_sequence_length"] == 768.0
        if preset.id == "anima":
            assert config["model"]["llm_adapter_lr"] == 0.0
        if preset.id == "sdxl":
            assert config["activation_checkpointing"] is True
            assert config["model"]["unet_lr"] == 4e-5
            assert config["model"]["checkpoint_path"].startswith("/models/sdxl/")
        assert ("video_clip_mode" in config) is (preset.media_kind == "video")
        argv = preview["argv"]
        assert "--deepspeed" in argv and "--config" in argv
        assert "--num_gpus" in argv
        assert "<job-id>" in preview["command"]


async def test_model_fields_are_typed_normalised_and_optional_paths_are_omitted(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Typed model fields")
    payload = training_payload("z_image", dataset["id"])
    payload["model"]["diffusion_model"] = "relative/model.safetensors"
    payload["model"]["merge_adapter"] = "/models/z-image/turbo-adapter.safetensors"
    payload["model"]["diffusion_model_dtype"] = "bfloat16"
    payload["adapter_mode"] = "full"
    preview = (await client.post("/api/training/preview", json=payload)).json()
    assert preview["valid"] is True, preview["errors"]
    config = tomllib.loads(preview["config_toml"])
    assert Path(config["model"]["diffusion_model"]).parts[-2:] == (
        "relative",
        "model.safetensors",
    )
    assert config["model"]["merge_adapters"] == ["/models/z-image/turbo-adapter.safetensors"]
    assert config["model"]["diffusion_model_dtype"] == "bfloat16"
    assert "adapter" not in config

    payload["model"]["diffusion_model_dtype"] = "float4"
    payload["model"]["diffusion_model"] = ""
    invalid = (await client.post("/api/training/preview", json=payload)).json()
    assert invalid["valid"] is False
    fields = {error["field"] for error in invalid["errors"]}
    assert "model.diffusion_model_dtype" in fields
    assert "model.diffusion_model" in fields
    assert invalid["config_toml"] is None


async def test_preview_explains_missing_inputs_and_unknown_presets(
    client: httpx.AsyncClient,
) -> None:
    empty_payload = training_payload("sdxl", "")
    empty_payload["name"] = " "
    empty_payload["output_folder"] = "../escape"
    response = await client.post("/api/training/preview", json=empty_payload)
    assert response.status_code == 200
    preview = response.json()
    assert preview["valid"] is False
    fields = {error["field"] for error in preview["errors"]}
    assert {"name", "dataset_id", "output_folder"} <= fields
    checks = {check["id"]: check for check in preview["checks"]}
    assert checks["job_name"]["ok"] is False
    assert checks["dataset"]["ok"] is False
    assert checks["output"]["ok"] is False
    assert checks["runtime"]["ok"] is True
    assert preview["config_toml"] is None

    unknown = training_payload("sdxl", "ds_x")
    unknown["preset_id"] = "not-a-model"
    response = await client.post("/api/training/preview", json=unknown)
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert body["errors"][0]["field"] == "preset_id"
    assert body["checks"][0]["id"] == "preset"
    assert body["checks"][0]["ok"] is False


async def test_full_finetune_removes_adapter_and_respects_preset_support(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Full fine-tune dataset")
    payload = training_payload("sdxl", dataset["id"])
    payload["adapter_mode"] = "full"
    full = (await client.post("/api/training/preview", json=payload)).json()
    assert full["valid"] is True, full["errors"]
    assert "adapter" not in tomllib.loads(full["config_toml"])

    lora_only = training_payload("hunyuan_video", dataset["id"])
    lora_only["adapter_mode"] = "full"
    rejected = (await client.post("/api/training/preview", json=lora_only)).json()
    assert rejected["valid"] is False
    assert any(error["field"] == "adapter_mode" for error in rejected["errors"])


async def test_training_constraints_catch_impossible_precision_configs(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Constraint dataset")
    cases: list[tuple[dict[str, Any], str]] = []

    bad_pipeline = training_payload("sdxl", dataset["id"])
    bad_pipeline["launch"]["num_gpus"] = 1
    bad_pipeline["training"]["pipeline_stages"] = 2
    cases.append((bad_pipeline, "pipeline_stages"))

    bad_block_swap = training_payload("sdxl", dataset["id"])
    bad_block_swap["adapter_mode"] = "full"
    bad_block_swap["training"]["blocks_to_swap"] = 8
    cases.append((bad_block_swap, "blocks_to_swap"))

    bad_betas = training_payload("sdxl", dataset["id"])
    bad_betas["optimizer"]["betas"] = "0.9"
    cases.append((bad_betas, "optimizer.betas"))

    bad_lr = training_payload("sdxl", dataset["id"])
    bad_lr["optimizer"]["lr"] = 0
    cases.append((bad_lr, "optimizer.lr"))

    bad_release = training_payload("sdxl", dataset["id"])
    bad_release["optimizer"]["type"] = "adamw_optimi"
    bad_release["optimizer"]["gradient_release"] = True
    cases.append((bad_release, "optimizer.gradient_release"))

    bad_rank = training_payload("sdxl", dataset["id"])
    bad_rank["adapter"]["rank"] = 0
    cases.append((bad_rank, "adapter.rank"))

    for payload, expected_field in cases:
        preview = (await client.post("/api/training/preview", json=payload)).json()
        assert preview["valid"] is False, expected_field
        fields = {error["field"] for error in preview["errors"]}
        assert any(
            field == expected_field or field.endswith(f".{expected_field}") for field in fields
        ), (expected_field, preview["errors"])
        assert preview["config_toml"] is None

    good = training_payload("sdxl", dataset["id"])
    good["launch"]["num_gpus"] = 4
    good["training"]["pipeline_stages"] = 2
    good["launch"]["master_port"] = 29601
    preview = (await client.post("/api/training/preview", json=good)).json()
    assert preview["valid"] is True, preview["errors"]
    assert "29601" in preview["argv"]
    assert preview["argv"][preview["argv"].index("--num_gpus") + 1] == "4"


async def test_advanced_toml_overrides_merge_but_cannot_replace_managed_or_secret_fields(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Override dataset")
    payload = training_payload("wan22", dataset["id"])
    payload["overrides_toml"] = "\n".join(
        [
            "epochs = 3",
            "max_steps = 7",
            "[model]",
            "min_t = 0.0",
            "max_t = 0.875",
            "transformer_path = '/workspace/models/wan-low-noise'",
            "[[model.text_encoders]]",
        ]
    ).replace("[[model.text_encoders]]", "")
    preview = (await client.post("/api/training/preview", json=payload)).json()
    assert preview["valid"] is True, preview["errors"]
    config = tomllib.loads(preview["config_toml"])
    assert config["epochs"] == 3
    assert config["max_steps"] == 7
    assert config["model"]["type"] == "wan"
    assert config["model"]["min_t"] == 0.0
    assert config["model"]["max_t"] == 0.875
    assert config["model"]["transformer_path"] == "/workspace/models/wan-low-noise"
    assert any(warning["field"] == "overrides_toml" for warning in preview["warnings"])

    invalid_documents = [
        ("epochs = [", "overrides_toml"),
        ("output_dir = '/tmp/elsewhere'", "overrides_toml"),
        ("dataset = '/tmp/other.toml'", "overrides_toml"),
        ("[monitoring]\nenable_wandb = false", "overrides_toml"),
        ("[adapter]\ntype = 'lora'", "overrides_toml"),
        ("[model]\ntype = 'sdxl'", "overrides_toml"),
        ("[model]\napi_key = 'secret'", "overrides_toml"),
        ("[optimizer]\nlr = 'fast'", None),
    ]
    for document, expected_field in invalid_documents:
        attempt = training_payload("sdxl", dataset["id"])
        attempt["overrides_toml"] = document
        result = (await client.post("/api/training/preview", json=attempt)).json()
        if expected_field is None:
            # Pydantic's typed form fields stay strict, but an override can set a TOML type.
            # The TOML is still syntactically valid, so the override is accepted as written.
            assert result["valid"] is True, result["errors"]
        else:
            assert result["valid"] is False, document
            fields = {error["field"] for error in result["errors"]}
            assert expected_field in fields, (document, result["errors"])
            assert result["config_toml"] is None


async def test_resume_requires_existing_run_folder(
    client: httpx.AsyncClient, settings: Any
) -> None:
    dataset = await create_dataset(client, "Resume dataset")
    payload = training_payload("sdxl", dataset["id"])
    payload["launch"]["resume_mode"] = "latest"
    latest = (await client.post("/api/training/preview", json=payload)).json()
    assert latest["valid"] is False
    assert any(error["field"] == "launch.resume_mode" for error in latest["errors"])

    run_dir = settings.workspace_root / "training_runs" / "test-run" / "20260101_00-00-00"
    run_dir.mkdir(parents=True)
    payload["launch"]["resume_mode"] = "specific"
    payload["launch"]["checkpoint_name"] = "missing-folder"
    specific = (await client.post("/api/training/preview", json=payload)).json()
    assert specific["valid"] is False
    assert any(error["field"] == "launch.checkpoint_name" for error in specific["errors"])

    payload["launch"]["checkpoint_name"] = run_dir.name
    valid = (await client.post("/api/training/preview", json=payload)).json()
    assert valid["valid"] is True, valid["errors"]
    assert "--resume_from_checkpoint=20260101_00-00-00" in valid["argv"]

    payload["launch"]["resume_mode"] = "latest"
    payload["launch"]["checkpoint_name"] = ""
    valid_latest = (await client.post("/api/training/preview", json=payload)).json()
    assert valid_latest["valid"] is True, valid_latest["errors"]
    assert "--resume_from_checkpoint" in valid_latest["argv"]


async def test_queue_rejects_invalid_request_with_field_errors(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Queue validation dataset")
    payload = training_payload("sdxl", dataset["id"])
    payload["name"] = ""
    response = await client.post("/api/training/jobs", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["detail"]
    assert any(error["field"] == "name" for error in body["errors"])


async def test_real_runtime_missing_is_reported_by_preview_and_blocks_queue(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path, runtime_mode="deepspeed")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            dataset = await create_dataset(client, "Real runtime dataset")
            payload = training_payload("sdxl", dataset["id"])
            preview = (await client.post("/api/training/preview", json=payload)).json()
            assert preview["valid"] is False
            assert preview["runtime"]["mode"] == "deepspeed"
            assert preview["runtime"]["ready"] is False
            assert preview["runtime"]["problem"]
            assert any(error["field"] == "runtime" for error in preview["errors"])
            assert preview["checks"][-2]["id"] == "runtime" and preview["checks"][-2]["ok"] is False
            assert preview["config_toml"] is not None

            queued = await client.post("/api/training/jobs", json=payload)
            assert queued.status_code == 409
            status = (await client.get("/api/system/status")).json()
            assert status["runtime"]["problem"] == preview["runtime"]["problem"]


async def test_http_request_contract_is_strict(client: httpx.AsyncClient) -> None:
    dataset = await create_dataset(client, "Strict contract dataset")
    payload = training_payload("sdxl", dataset["id"])
    payload["training"]["epochs"] = "lots"
    response = await client.post("/api/training/preview", json=payload)
    assert response.status_code == 422

    payload = training_payload("sdxl", dataset["id"])
    payload["unexpected_field"] = True
    response = await client.post("/api/training/preview", json=payload)
    assert response.status_code == 422
