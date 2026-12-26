"""Queue and job lifecycle tests using the real demo trainer subprocess."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, cast

import httpx
from fastapi import FastAPI

from app.application.dto import TrainingRequest
from app.config import Settings
from app.container import AppContainer
from app.domain.entities import Job, JobProgress, JobStatus
from tests.support import create_dataset, training_payload, wait_for_job


def _quick_payload(dataset_id: str, *, name: str) -> dict[str, Any]:
    payload = training_payload("sdxl", dataset_id, name=name)
    payload["training"]["epochs"] = 1
    payload["training"]["max_steps"] = 3
    payload["training"]["save_every_n_epochs"] = 1
    return payload


async def test_complete_job_flow_logs_outputs_downloads_and_delete(
    client: httpx.AsyncClient, app: FastAPI, settings: Settings
) -> None:
    dataset = await create_dataset(client, "Job dataset")
    queued = await client.post(
        "/api/training/jobs", json=_quick_payload(dataset["id"], name="Smoke run")
    )
    assert queued.status_code == 202, queued.text
    job = queued.json()
    assert job["status"] == "queued"
    assert job["runtime_mode"] == "demo"
    assert job["name"] == "Smoke run"
    assert job["model_type"] == "sdxl"
    assert job["progress"]["max_steps"] == 3
    assert job["progress"]["total_epochs"] == 1
    assert job["run_dir"] is None
    assert "train.toml" in " ".join(job["argv"])

    listed = await client.get("/api/jobs")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()["jobs"]] == [job["id"]]

    started = await client.post("/api/queue/start")
    assert started.status_code == 202, started.text
    assert started.json()["job"]["id"] == job["id"]
    assert started.json()["job"]["status"] in {"running", "completed"}

    finished = await wait_for_job(client, job["id"])
    assert finished["status"] == "completed"
    assert finished["returncode"] == 0
    assert finished["error"] is None
    assert finished["finished_at"]
    assert finished["started_at"]
    assert finished["run_dir"]
    assert Path(finished["run_dir"]).is_dir()
    assert finished["progress"]["step"] == 3
    assert finished["progress"]["epoch"] == 1
    assert finished["progress"]["loss"] is not None
    assert finished["progress"]["loss"] > 0
    assert finished["pid"] is None
    assert "/api/jobs/" not in " ".join(finished["argv"])
    assert "output_dir" in finished["config_toml"]
    assert "dataset" in finished["config_toml"]
    # The saved snapshots must be the exact TOML files the demo trainer received.
    job_dir = settings.data_root / "jobs" / job["id"]
    assert (job_dir / "train.toml").read_text(encoding="utf-8") == finished["config_toml"]
    assert (job_dir / "dataset.toml").read_text(encoding="utf-8") == finished["dataset_toml"]

    log_response = await client.get(f"/api/jobs/{job['id']}/logs", params={"offset": 0})
    assert log_response.status_code == 200
    log = log_response.json()
    assert log["reset"] is False
    assert "TRAINING COMPLETE!" in log["content"]
    assert "[demo]" in log["content"]
    assert "=== COMPLETED" in log["content"]
    assert log["next_offset"] == log["total_size"] == len(log["content"].encode("utf-8"))

    first_part = (
        await client.get(f"/api/jobs/{job['id']}/logs", params={"offset": 0, "limit": 17})
    ).json()
    assert first_part["next_offset"] == 17
    assert first_part["reset"] is False
    second_part = (
        await client.get(
            f"/api/jobs/{job['id']}/logs",
            params={"offset": first_part["next_offset"], "limit": 40},
        )
    ).json()
    assert second_part["reset"] is False
    assert len(first_part["content"]) <= 17
    assert second_part["content"]
    reset = (
        await client.get(
            f"/api/jobs/{job['id']}/logs",
            params={"offset": log["total_size"] + 100},
        )
    ).json()
    assert reset["reset"] is True
    assert reset["next_offset"] == log["total_size"]
    assert "TRAINING COMPLETE!" in reset["content"]

    outputs_response = await client.get(f"/api/jobs/{job['id']}/outputs")
    assert outputs_response.status_code == 200
    outputs = outputs_response.json()
    assert outputs["available"] is True
    assert outputs["count"] == len(outputs["files"]) >= 4
    paths = {item["path"] for item in outputs["files"]}
    assert "final/SIMULATION_ONLY_step3.json" in paths
    assert "epoch1/SIMULATION_ONLY_adapter.json" in paths
    assert "global_step3/SIMULATION_ONLY_checkpoint.json" in paths
    assert "train.toml" in paths
    assert any(item["kind"] == "checkpoint" for item in outputs["files"])
    assert any(item["kind"] == "config" for item in outputs["files"])
    final_item = next(item for item in outputs["files"] if item["path"].startswith("final/"))
    assert "SIMULATION_ONLY" in final_item["name"]
    assert final_item["download_url"].startswith(f"/api/jobs/{job['id']}/files?path=")
    assert outputs["total_size"] == sum(item["size"] for item in outputs["files"])

    downloaded = await client.get(final_item["download_url"])
    assert downloaded.status_code == 200
    assert "simulation_only" in downloaded.text
    archive_response = await client.get(f"/api/jobs/{job['id']}/download")
    assert archive_response.status_code == 200
    assert archive_response.headers["content-type"].startswith("application/zip")
    with zipfile.ZipFile(io.BytesIO(archive_response.content)) as archive:
        assert "final/SIMULATION_ONLY_step3.json" in archive.namelist()
        assert archive.read("train.toml").decode("utf-8") == finished["config_toml"]

    traversal = await client.get(f"/api/jobs/{job['id']}/files", params={"path": "../../jobs.json"})
    assert traversal.status_code == 404
    missing_job = await client.get("/api/jobs/job_missing")
    assert missing_job.status_code == 404
    empty_queue = await client.post("/api/queue/start")
    assert empty_queue.status_code == 409

    deleted = await client.delete(f"/api/jobs/{job['id']}")
    assert deleted.status_code == 204
    assert (await client.get(f"/api/jobs/{job['id']}")).status_code == 404
    # Deleting history leaves the collected training outputs in place.
    assert Path(finished["run_dir"]).is_dir()
    assert not job_dir.exists()
    _ = app


async def test_single_worker_conflict_cancel_and_queued_retry(
    client: httpx.AsyncClient, settings: Settings
) -> None:
    dataset = await create_dataset(client, "Cancel dataset")
    settings.demo_step_delay = 0.06
    long_payload = _quick_payload(dataset["id"], name="Long run")
    long_payload["training"]["max_steps"] = 40
    first = (await client.post("/api/training/jobs", json=long_payload)).json()
    second_payload = _quick_payload(dataset["id"], name="Queued run")
    second_payload["output_folder"] = "training_runs/test-run-2"
    second = (await client.post("/api/training/jobs", json=second_payload)).json()

    started = await client.post("/api/queue/start")
    assert started.status_code == 202
    assert started.json()["job"]["id"] == first["id"]
    running = await client.get(f"/api/jobs/{first['id']}")
    assert running.json()["status"] in {"running", "completed"}
    conflict = await client.post("/api/queue/start")
    assert conflict.status_code == 409
    assert "already running" in conflict.json()["detail"]

    cancelled_response = await client.post(f"/api/jobs/{first['id']}/cancel")
    assert cancelled_response.status_code == 200, cancelled_response.text
    cancelled = cancelled_response.json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["cancel_requested"] is True
    assert cancelled["finished_at"]
    # Cancelling twice is a conflict, not a second state transition.
    again = await client.post(f"/api/jobs/{first['id']}/cancel")
    assert again.status_code == 409
    cancel_log = (await client.get(f"/api/jobs/{first['id']}/logs")).json()["content"]
    assert "=== CANCELLED" in cancel_log

    next_started = await client.post("/api/queue/start")
    assert next_started.status_code == 202
    assert next_started.json()["job"]["id"] == second["id"]
    second_finished = await wait_for_job(client, second["id"])
    assert second_finished["status"] == "completed"
    assert second_finished["run_dir"] != cancelled["run_dir"]

    retried_response = await client.post(f"/api/jobs/{first['id']}/retry")
    assert retried_response.status_code == 202, retried_response.text
    retried = retried_response.json()["job"]
    assert retried["id"] != first["id"]
    assert retried["status"] == "queued"
    assert retried["name"] == "Long run (retry)"
    assert retried["output_folder"] == first["output_folder"]
    assert retried["dataset_toml"] == first["dataset_toml"]
    assert "settings/models" not in retried["config_toml"]

    cancel_queued = await client.post(f"/api/jobs/{retried['id']}/cancel")
    assert cancel_queued.status_code == 200
    assert cancel_queued.json()["status"] == "cancelled"
    retry_completed_again = await client.post(f"/api/jobs/{second['id']}/retry")
    assert retry_completed_again.status_code == 409

    first_delete = await client.delete(f"/api/jobs/{first['id']}")
    assert first_delete.status_code == 204
    delete_running = await client.delete(f"/api/jobs/{retried['id']}")
    assert delete_running.status_code == 204


async def test_failed_trainer_is_classified_and_can_be_retried(
    client: httpx.AsyncClient,
    app: FastAPI,
) -> None:
    container = cast(AppContainer, app.state.container)
    dataset = await create_dataset(client, "Failure dataset")
    dataset_entity = await container.datasets.get_dataset(dataset["id"])
    request = TrainingRequest.model_validate(
        _quick_payload(dataset["id"], name="Broken output folder")
    )
    job_id = container.ids.new_id("job")
    job_dir = container.settings.data_root / "jobs" / job_id
    runtime = container.runtime_inspector.inspect()
    prepared = container.builder.prepare(request, job_dir, runtime, dataset_entity)
    assert prepared.valid and prepared.config_dict is not None
    assert prepared.dataset_toml is not None and prepared.command is not None
    # Point output_dir at an existing file so the demo trainer exits non-zero.
    broken_file = Path(dataset["folders"][0]["path"]) / "cat.png"
    broken_config = container.codec.dumps({**prepared.config_dict, "output_dir": str(broken_file)})
    job = Job(
        id=job_id,
        name="Broken output folder",
        preset_id="sdxl",
        preset_name="SDXL",
        model_type="sdxl",
        adapter_mode="lora",
        dataset_id=dataset["id"],
        dataset_name=dataset_entity.name,
        output_folder="training_runs/failure-test",
        output_dir=str(broken_file),
        config_toml=broken_config,
        dataset_toml=prepared.dataset_toml,
        launch=prepared.launch,
        argv=prepared.argv,
        command=prepared.command,
        runtime_mode="demo",
        status=JobStatus.QUEUED,
        created_at=container.clock.now_iso(),
        progress=JobProgress(max_steps=3, total_epochs=1),
    )
    await container.queue.enqueue(job)
    start = await client.post("/api/queue/start")
    assert start.status_code == 202
    failed = await wait_for_job(client, job_id, statuses=("failed",))
    assert failed["status"] == "failed"
    assert failed["returncode"] not in (None, 0)
    assert "Trainer exited with code" in failed["error"]
    assert failed["run_dir"] is None
    outputs = (await client.get(f"/api/jobs/{job_id}/outputs")).json()
    assert outputs["available"] is False
    assert outputs["files"] == []
    assert (await client.get(f"/api/jobs/{job_id}/download")).status_code == 404
    log = (await client.get(f"/api/jobs/{job_id}/logs")).json()["content"]
    assert "=== FAILED" in log
    assert "Traceback" in log or "FileExistsError" in log or "Error" in log

    retried = await client.post(f"/api/jobs/{job_id}/retry")
    assert retried.status_code == 202
    new_job = retried.json()["job"]
    assert new_job["status"] == "queued"
    assert new_job["id"] != job_id
    # The retry keeps the broken snapshot on purpose, proving it is a fresh attempt.
    assert "output_dir" in new_job["config_toml"]
    await client.post(f"/api/jobs/{new_job['id']}/cancel")
    await client.delete(f"/api/jobs/{new_job['id']}")
    await client.delete(f"/api/jobs/{job_id}")


async def test_recover_running_jobs_marks_orphans_interrupted(
    client: httpx.AsyncClient,
    app: FastAPI,
) -> None:
    container = cast(AppContainer, app.state.container)
    dataset = await create_dataset(client, "Recovery dataset")
    queued = (
        await client.post(
            "/api/training/jobs", json=_quick_payload(dataset["id"], name="Orphan run")
        )
    ).json()
    job = await container.queue.get_job(queued["id"])
    job.transition(JobStatus.RUNNING, container.clock.now_iso())
    job.pid = 999999
    await container.repository.save(job)
    await container.queue.recover_running_jobs()
    recovered = await container.queue.get_job(job.id)
    assert recovered.status == JobStatus.INTERRUPTED
    assert recovered.pid is None
    assert "backend stopped" in (recovered.error or "")
    assert recovered.finished_at
