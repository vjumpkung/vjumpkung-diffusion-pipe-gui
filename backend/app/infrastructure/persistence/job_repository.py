"""JSON-file job repository with an asyncio lock and atomic replacements."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, cast

from ...domain.entities import Job
from ...domain.errors import NotFoundError


class JsonJobRepository:
    def __init__(self, path: Path) -> None:
        self._path: Path = path
        self._lock: asyncio.Lock = asyncio.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)

    async def list_all(self) -> list[Job]:
        async with self._lock:
            return self._read_all()

    async def get(self, job_id: str) -> Job | None:
        async with self._lock:
            for job in self._read_all():
                if job.id == job_id:
                    return job
            return None

    async def add(self, job: Job) -> None:
        async with self._lock:
            jobs = self._read_all()
            if any(existing.id == job.id for existing in jobs):
                raise ValueError(f"Job '{job.id}' already exists")
            jobs.append(job)
            self._write_all(jobs)

    async def save(self, job: Job) -> None:
        async with self._lock:
            jobs = self._read_all()
            for index, existing in enumerate(jobs):
                if existing.id == job.id:
                    jobs[index] = job
                    self._write_all(jobs)
                    return
            raise NotFoundError(f"Job '{job.id}' was not found")

    async def delete(self, job_id: str) -> None:
        async with self._lock:
            jobs = self._read_all()
            remaining = [job for job in jobs if job.id != job_id]
            if len(remaining) == len(jobs):
                raise NotFoundError(f"Job '{job_id}' was not found")
            self._write_all(remaining)

    def _read_all(self) -> list[Job]:
        if not self._path.is_file():
            return []
        try:
            raw = cast(object, json.loads(self._path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not read job store: {error}") from error
        if not isinstance(raw, dict):
            raise RuntimeError("Job store has an unexpected format")
        document = cast(dict[str, Any], raw)
        records = document.get("jobs", [])
        if not isinstance(records, list):
            raise RuntimeError("Job store 'jobs' must be a list")
        jobs: list[Job] = []
        for record in records:
            if not isinstance(record, dict):
                raise RuntimeError("Job store contains a non-object job record")
            jobs.append(Job.from_record(cast(dict[str, Any], record)))
        return jobs

    def _write_all(self, jobs: list[Job]) -> None:
        payload: dict[str, Any] = {
            "schema": 1,
            "jobs": [job.to_record() for job in jobs],
        }
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self._path)
