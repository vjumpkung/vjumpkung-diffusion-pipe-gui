"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import ConfigDict

from .domain.base import StrictModel

UPSTREAM_URL = "https://github.com/tdrussell/diffusion-pipe"
UPSTREAM_REFERENCE = "fa36dccb1c5cd0b9f70303a63d1670809b1fff2c"
MCP_PATH = "/api/mcp"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser().resolve() if value else default.resolve()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error


def _read_version(repo_root: Path) -> str:
    version_file = repo_root / "VERSION"
    if version_file.is_file():
        value = version_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    return "0.1.0"


class Settings(StrictModel):
    """Resolved settings. Construct directly in tests or use ``from_env``."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        validate_assignment=True,
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )

    repo_root: Path
    workspace_root: Path
    data_root: Path
    web_dir: Path
    dp_dir: Path
    dp_python: Path
    dp_launcher: Path | None
    runtime_mode: str
    password: str | None
    cookie_secure: bool
    max_upload_bytes: int
    demo_step_delay: float
    version: str
    upstream_reference: str = UPSTREAM_REFERENCE
    hf_token: str | None = None
    mcp_enabled: bool = True

    @property
    def database_root(self) -> Path:
        return self.data_root

    def ensure_directories(self) -> None:
        for path in (
            self.workspace_root,
            self.data_root,
            self.data_root / "jobs",
            self.data_root / "tmp",
            self.workspace_root / "datasets" / "library",
            self.workspace_root / "training_runs",
        ):
            path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, repo_root: Path | None = None) -> Settings:
        root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
        workspace = _env_path("DIFFUSION_PIPE_GUI_WORKSPACE_ROOT", root / "workspace")
        data = _env_path("DIFFUSION_PIPE_GUI_DATA_ROOT", workspace / ".diffusion-pipe-gui")
        dp_dir = _env_path("DIFFUSION_PIPE_GUI_DP_DIR", root / "diffusion-pipe")
        dp_python = _env_path("DIFFUSION_PIPE_GUI_DP_PYTHON", dp_dir / ".venv" / "bin" / "python")
        raw_launcher = os.environ.get("DIFFUSION_PIPE_GUI_DP_LAUNCHER", "").strip()
        launcher = Path(raw_launcher).expanduser().resolve() if raw_launcher else None
        mode = os.environ.get("DIFFUSION_PIPE_GUI_RUNTIME", "deepspeed").strip().lower()
        if mode not in {"deepspeed", "demo"}:
            raise ValueError("DIFFUSION_PIPE_GUI_RUNTIME must be 'deepspeed' or 'demo'")
        password = os.environ.get("DIFFUSION_PIPE_GUI_PASSWORD", "")
        secure = os.environ.get("DIFFUSION_PIPE_GUI_COOKIE_SECURE", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        return cls(
            repo_root=root,
            workspace_root=workspace,
            data_root=data,
            web_dir=_env_path("DIFFUSION_PIPE_GUI_WEB_DIR", root / "backend" / "web"),
            dp_dir=dp_dir,
            dp_python=dp_python,
            dp_launcher=launcher,
            runtime_mode=mode,
            password=password or None,
            cookie_secure=secure,
            max_upload_bytes=_env_int("DIFFUSION_PIPE_GUI_MAX_UPLOAD_BYTES", 512 * 1024 * 1024),
            demo_step_delay=_env_float("DIFFUSION_PIPE_GUI_DEMO_STEP_DELAY", 0.12),
            version=_read_version(root),
            upstream_reference=os.environ.get("DIFFUSION_PIPE_GUI_UPSTREAM_REF", "").strip()
            or UPSTREAM_REFERENCE,
            hf_token=os.environ.get("HF_TOKEN", "").strip() or None,
            mcp_enabled=os.environ.get("DIFFUSION_PIPE_GUI_MCP", "1").strip() != "0",
        )
