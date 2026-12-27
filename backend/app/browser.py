"""Local browser launcher: ``python -m app.browser`` starts the server and opens a tab."""

from __future__ import annotations

import os
import socket
import sys
import time
import webbrowser

from .config import Settings
from .desktop import HOST, DesktopServer
from .factory import create_app


def choose_port(preferred: int) -> int:
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((HOST, candidate))
            except OSError:
                continue
            port: int = probe.getsockname()[1]
            return port
    raise RuntimeError("No free port is available on 127.0.0.1")


def main() -> int:
    settings: Settings = Settings.from_env()
    if not (settings.web_dir / "index.html").is_file():
        print(
            f"The frontend build was not found at {settings.web_dir}.\n"
            "Build it first with 'pnpm build' in the frontend directory.",
            file=sys.stderr,
        )
        return 1
    settings.ensure_directories()
    try:
        preferred = int(os.environ.get("DIFFUSION_PIPE_GUI_PORT", "8000"))
    except ValueError:
        preferred = 8000
    port = choose_port(preferred)
    url = f"http://{HOST}:{port}/"
    app = create_app(settings)
    server = DesktopServer(app, port)
    server.start()
    print(f"Diffusion Pipe GUI: {url}")
    if settings.mcp_enabled:
        print(f"MCP endpoint: {url}api/mcp")
    runtime = app.state.container.system.runtime_info()
    print(f"Runtime: {runtime.mode} — {runtime.description}")
    if os.environ.get("DIFFUSION_PIPE_GUI_NO_BROWSER", "").strip() not in {"1", "true", "yes"}:
        try:
            webbrowser.open(url)
        except Exception:
            print("Could not open a browser automatically. Open the URL above manually.")
    print("Press Ctrl+C to stop.")
    try:
        while server.is_running:
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\nStopping Diffusion Pipe GUI…")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
