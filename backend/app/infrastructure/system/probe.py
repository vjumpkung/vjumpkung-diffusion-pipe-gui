"""Cross-platform CPU/RAM telemetry and optional NVIDIA GPU telemetry via nvidia-smi."""

from __future__ import annotations

import shutil
import subprocess

import psutil

from ...domain.entities import GpuSample, SystemSnapshot
from ...domain.ports import Clock

_QUERY = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu"
_MIB = 1024 * 1024


class PsutilSystemMonitor:
    def __init__(self, clock: Clock) -> None:
        self._clock: Clock = clock
        # Prime psutil's non-blocking CPU counter so the first sample is meaningful.
        psutil.cpu_percent(interval=None)

    def snapshot(self) -> SystemSnapshot:
        memory = psutil.virtual_memory()
        logical = psutil.cpu_count(logical=True) or 1
        physical = psutil.cpu_count(logical=False)
        gpus, gpu_error = self._read_gpus()
        return SystemSnapshot(
            captured_at=self._clock.now_iso(),
            cpu_percent=max(0.0, min(100.0, float(psutil.cpu_percent(interval=None)))),
            cpu_logical_cores=logical,
            cpu_physical_cores=physical,
            ram_total_bytes=int(memory.total),
            ram_used_bytes=int(memory.used),
            gpus=gpus,
            gpu_error=gpu_error,
        )

    def _read_gpus(self) -> tuple[list[GpuSample], str | None]:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return [], "NVIDIA telemetry is unavailable (nvidia-smi was not found)."
        try:
            completed = subprocess.run(
                [
                    executable,
                    f"--query-gpu={_QUERY}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return [], "NVIDIA telemetry could not be read."
        if completed.returncode != 0:
            return [], "NVIDIA telemetry is unavailable on this host."
        samples: list[GpuSample] = []
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            sample = self._parse_gpu_line(line)
            if sample is not None:
                samples.append(sample)
        if not samples:
            return [], "No NVIDIA GPUs were reported."
        return samples, None

    def _parse_gpu_line(self, line: str) -> GpuSample | None:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            return None
        try:
            index = int(parts[0])
            name = parts[1]
            utilization = max(0.0, min(100.0, float(parts[2])))
            memory_used = max(0, int(float(parts[3]) * _MIB))
            memory_total = max(1, int(float(parts[4]) * _MIB))
        except ValueError:
            return None
        temperature: int | None = None
        try:
            temperature = int(float(parts[5]))
        except ValueError:
            temperature = None
        return GpuSample(
            index=index,
            name=name,
            utilization_percent=utilization,
            memory_used_bytes=memory_used,
            memory_total_bytes=memory_total,
            temperature_c=temperature,
        )
