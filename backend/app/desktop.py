"""Desktop launcher: ``python -m app.desktop`` opens the app in a pywebview window."""

from __future__ import annotations

import socket
import sys
import threading
import time
from typing import Any

import uvicorn
from fastapi import FastAPI

from .config import Settings
from .factory import create_app

HOST = "127.0.0.1"
PREFERRED_PORT = 17861
START_TIMEOUT_SECONDS = 60
STOP_TIMEOUT_SECONDS = 60
WINDOW_TITLE = "Diffusion Pipe GUI"


def pick_port() -> int:
    for candidate in (PREFERRED_PORT, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((HOST, candidate))
            except OSError:
                continue
            port: int = probe.getsockname()[1]
            return port
    raise RuntimeError("No free port is available on 127.0.0.1")


class DesktopServer:
    """Runs one uvicorn worker in a daemon thread and shuts it down through its lifespan."""

    def __init__(self, app: FastAPI, port: int) -> None:
        config = uvicorn.Config(
            app,
            host=HOST,
            port=port,
            workers=1,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=5,
        )
        self._server: uvicorn.Server = uvicorn.Server(config)
        self._thread: threading.Thread = threading.Thread(
            target=self._server.run, name="diffusion-pipe-gui-uvicorn", daemon=True
        )

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + START_TIMEOUT_SECONDS
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The backend server failed to start")
            time.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=STOP_TIMEOUT_SECONDS)

    @property
    def is_running(self) -> bool:
        return self._thread.is_alive()


def main() -> int:
    try:
        import webview
    except ImportError:
        print(
            "pywebview is not installed, so the desktop window cannot open.\n"
            "Install it with: uv sync --extra desktop\n"
            "Or run the backend and open the URL in a browser.",
            file=sys.stderr,
        )
        return 1
    settings: Settings = Settings.from_env()
    if not (settings.web_dir / "index.html").is_file():
        print(
            f"The frontend build was not found at {settings.web_dir}.\n"
            "Build it first with 'pnpm build' in the frontend directory.",
            file=sys.stderr,
        )
        return 1
    settings.ensure_directories()
    storage = settings.data_root / "webview"
    storage.mkdir(parents=True, exist_ok=True)
    port = pick_port()
    app = create_app(settings)
    server = DesktopServer(app, port)
    server.start()
    if settings.mcp_enabled:
        print(f"MCP endpoint (while this window is open): http://{HOST}:{port}/api/mcp")
    webview_module: Any = webview
    try:
        webview_module.create_window(
            WINDOW_TITLE,
            f"http://{HOST}:{port}/",
            width=1440,
            height=900,
            min_size=(1024, 700),
            confirm_close=True,
            text_select=True,
        )
        webview_module.start(private_mode=False, storage_path=str(storage))
    except Exception as error:
        print(
            f"Could not open the desktop window ({error}).\n"
            "Start the backend with uvicorn and use a web browser instead.",
            file=sys.stderr,
        )
        return 1
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
