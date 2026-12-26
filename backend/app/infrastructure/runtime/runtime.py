"""Runtime detection and local subprocess adapters for real and demo training."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

from ...config import Settings
from ...domain.entities import RuntimeInfo
from ...domain.ports import HFTokenProvider


def _signal_process_group(pid: int, sig: int) -> None:
    getpgid = getattr(os, "getpgid", None)
    killpg = getattr(os, "killpg", None)
    if getpgid is None or killpg is None:
        raise ProcessLookupError("POSIX process groups are unavailable")
    group = getpgid(pid)
    killpg(int(group), sig)


class SubprocessTraining:
    """Wraps an asyncio subprocess as the ``RunningTraining`` port."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process: asyncio.subprocess.Process = process

    @property
    def pid(self) -> int:
        if self._process.pid is None:
            raise RuntimeError("The trainer process has no PID")
        return self._process.pid

    async def read_lines(self) -> AsyncIterator[str]:
        stream = self._process.stdout
        if stream is None:
            return
        buffer = b""
        while True:
            chunk = await stream.read(65_536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                yield line.decode("utf-8", errors="replace").rstrip("\r")
        if buffer:
            yield buffer.decode("utf-8", errors="replace").rstrip("\r")

    async def wait(self) -> int:
        returncode = await self._process.wait()
        return int(returncode if returncode is not None else -1)

    async def terminate(self) -> None:
        if self._process.returncode is not None:
            await self.wait()
            return
        if os.name == "nt":
            await self._terminate_windows()
            return
        await self._terminate_posix()

    async def _terminate_windows(self) -> None:
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(self.pid),
                "/T",
                "/F",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            with contextlib.suppress(TimeoutError, OSError, ProcessLookupError):
                await asyncio.wait_for(killer.wait(), timeout=5)
        except (OSError, ProcessLookupError):
            pass
        if self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._process.kill()
        with contextlib.suppress(TimeoutError, OSError, ProcessLookupError):
            await asyncio.wait_for(self._process.wait(), timeout=5)

    async def _terminate_posix(self) -> None:
        try:
            _signal_process_group(self.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._process.terminate()
        try:
            await asyncio.wait_for(self._process.wait(), timeout=5)
            return
        except TimeoutError:
            pass
        try:
            _signal_process_group(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except (ProcessLookupError, PermissionError, OSError):
            with contextlib.suppress(ProcessLookupError, OSError):
                self._process.kill()
        with contextlib.suppress(TimeoutError, OSError, ProcessLookupError):
            await asyncio.wait_for(self._process.wait(), timeout=5)


class LocalProcessLauncher:
    """Starts training in a new process group without invoking a shell."""

    def __init__(self, settings: Settings, token_provider: HFTokenProvider | None = None) -> None:
        self._settings: Settings = settings
        self._token_provider: HFTokenProvider | None = token_provider
        self._environment: dict[str, str] = dict(os.environ)
        self._environment.pop("DIFFUSION_PIPE_GUI_PASSWORD", None)
        self._environment.pop("HF_TOKEN", None)
        self._environment["PYTHONUNBUFFERED"] = "1"

    async def launch(self, argv: list[str], cwd: str, log_path: Path) -> SubprocessTraining:
        _ = log_path  # The supervisor writes logs; the child only emits to stdout/stderr.
        environment = dict(self._environment)
        token = self._token_provider.token() if self._token_provider is not None else None
        if token:
            environment["HF_TOKEN"] = token
        if self._settings.runtime_mode == "demo":
            environment["DIFFUSION_PIPE_GUI_DEMO_STEP_DELAY"] = str(self._settings.demo_step_delay)
        if sys.platform == "win32":
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=cwd,
                env=environment,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        return SubprocessTraining(process)


class RuntimeDetectionService:
    """Detects whether real DeepSpeed training is runnable, or reports the built-in demo."""

    def __init__(self, settings: Settings, platform_name: str | None = None) -> None:
        self._settings: Settings = settings
        self._platform: str = platform_name or sys.platform
        self._upstream_commit: str | None = self._read_upstream_commit()

    def inspect(self) -> RuntimeInfo:
        if self._settings.runtime_mode == "demo":
            return self._demo_info()
        return self._deepspeed_info()

    def _demo_info(self) -> RuntimeInfo:
        simulator = Path(__file__).with_name("simulate_train.py").resolve()
        working_dir = (
            self._settings.data_root
            if self._settings.data_root.is_dir()
            else self._settings.repo_root
        )
        return RuntimeInfo(
            mode="demo",
            ready=True,
            problem=None,
            hint=None,
            dp_dir=str(self._settings.dp_dir),
            train_script=str(simulator),
            python_executable=sys.executable,
            launcher=sys.executable,
            working_dir=str(working_dir),
            upstream_commit=self._upstream_commit,
            platform=self._platform,
            description=(
                "Built-in simulation runtime. Runs follow the real queue, logs and outputs, "
                "but no GPU training occurs."
            ),
        )

    def _deepspeed_info(self) -> RuntimeInfo:
        dp_dir = self._settings.dp_dir
        train_script = dp_dir / "train.py"
        launcher = self._resolve_launcher()
        problem: str | None = None
        hint: str | None = None
        if not self._platform.startswith("linux"):
            problem = (
                "Diffusion-pipe training needs Linux. DeepSpeed does not support native Windows."
            )
            hint = (
                "Run the app inside WSL 2 or Linux, or use the Docker image on RunPod / Vast.ai. "
                "The Deploy page has copyable setup commands."
            )
        elif not dp_dir.is_dir():
            problem = f"Diffusion-pipe checkout not found at {dp_dir}."
            hint = (
                "Run scripts/install-runtime.sh on Linux/WSL, or set "
                "DIFFUSION_PIPE_GUI_DP_DIR to an existing checkout."
            )
        elif not train_script.is_file():
            problem = f"train.py was not found in {dp_dir}."
            hint = "The configured diffusion-pipe checkout is incomplete. Reinstall or update it."
        elif not self._settings.dp_python.is_file():
            problem = f"Diffusion-pipe Python was not found at {self._settings.dp_python}."
            hint = (
                "Create the environment with uv and install requirements.txt, or set "
                "DIFFUSION_PIPE_GUI_DP_PYTHON."
            )
        elif launcher is None:
            problem = "The DeepSpeed launcher was not found in the diffusion-pipe environment."
            hint = (
                "Install diffusion-pipe requirements, or set DIFFUSION_PIPE_GUI_DP_LAUNCHER "
                "to the deepspeed executable."
            )
        return RuntimeInfo(
            mode="deepspeed",
            ready=problem is None,
            problem=problem,
            hint=hint,
            dp_dir=str(dp_dir),
            train_script=str(train_script),
            python_executable=str(self._settings.dp_python),
            launcher=str(launcher) if launcher is not None else "deepspeed",
            working_dir=str(dp_dir),
            upstream_commit=self._upstream_commit,
            platform=self._platform,
            description="Real DeepSpeed training using the upstream diffusion-pipe train.py.",
        )

    def _resolve_launcher(self) -> Path | None:
        if self._settings.dp_launcher is not None:
            return self._settings.dp_launcher if self._settings.dp_launcher.is_file() else None
        parent = self._settings.dp_python.parent
        for name in ("deepspeed", "deepspeed.exe"):
            candidate = parent / name
            if candidate.is_file():
                return candidate
        found = shutil.which("deepspeed")
        return Path(found) if found else None

    def _read_upstream_commit(self) -> str | None:
        dp_dir = self._settings.dp_dir
        if not dp_dir.is_dir():
            return None
        try:
            completed = subprocess.run(
                ["git", "-C", str(dp_dir), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        value = completed.stdout.strip()
        return value or None
