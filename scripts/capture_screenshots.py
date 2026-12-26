"""Regenerate documentation screenshots against a running DEMO-runtime server.

Prerequisites:

    uv run --with pillow --project backend python scripts/seed_demo.py
    uv run --with playwright playwright install chromium
    # start a demo server, for example: bash run.sh --browser --demo
    uv run --with playwright --project backend python scripts/capture_screenshots.py \
        --base-url http://127.0.0.1:8000 --out docs/images

Set PLAYWRIGHT_CHROMIUM_EXECUTABLE to use a specific Chromium binary.
The script refuses to run against a real DeepSpeed runtime and never queues jobs.
Jobs screenshots are captured only when jobs already exist (seed some through the UI
first for the richest hero images).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from playwright.sync_api import Page, sync_playwright


def get_json(base_url: str, path: str) -> dict[str, Any]:
    with urlopen(base_url.rstrip("/") + path, timeout=20) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


def wait_for_ready(page: Page) -> None:
    page.get_by_text("Ready to add to the queue.", exact=True).wait_for(timeout=12_000)


def prepare_sdxl(page: Page, base_url: str) -> None:
    page.goto(base_url + "/#/training/sdxl", wait_until="domcontentloaded")
    page.wait_for_timeout(1_600)
    page.locator("#model-sdxl-checkpoint_path").fill(
        "/workspace/models/sdxl-base-1.0.safetensors"
    )
    page.locator("#training-name").fill("Nocturne SDXL LoRA")
    page.locator("#output-folder").fill("training_runs/sdxl-nocturne")
    page.locator("#training-epochs").fill("12")
    wait_for_ready(page)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(500)


def prepare_flux(page: Page, base_url: str) -> None:
    page.goto(base_url + "/#/training/flux", wait_until="domcontentloaded")
    page.wait_for_timeout(1_600)
    page.locator("#model-flux-diffusers_path").fill("/workspace/models/FLUX.1-dev")
    page.locator("#training-name").fill("Nocturne FLUX.1 LoRA")
    page.locator("#output-folder").fill("training_runs/flux-nocturne")
    page.locator("#training-epochs").fill("10")
    wait_for_ready(page)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(500)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    base_url: str = args.base_url.rstrip("/")
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    status = get_json(base_url, "/api/system/status")
    if status.get("runtime", {}).get("mode") != "demo":
        print(
            "Refusing to capture: the server is not using the demo runtime. "
            "Screenshots are generated only against an explicitly labelled demo workspace.",
            file=sys.stderr,
        )
        return 2
    datasets = get_json(base_url, "/api/datasets").get("datasets", [])
    if not any(int(item.get("media", 0)) > 0 for item in datasets):
        print(
            "No dataset with media was found. Run scripts/seed_demo.py against this workspace first.",
            file=sys.stderr,
        )
        return 2
    jobs = get_json(base_url, "/api/jobs").get("jobs", [])
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE") or None

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=executable)

        def page_for(
            scheme: str, width: int = 1440, height: int = 1000, mobile: bool = False
        ) -> Page:
            context = browser.new_context(
                viewport={"width": width, "height": height},
                color_scheme="dark" if scheme == "dark" else "light",
                is_mobile=mobile,
                device_scale_factor=1,
            )
            page = context.new_page()
            return page

        # Datasets
        page = page_for("light")
        page.goto(base_url + "/#/datasets", wait_until="domcontentloaded")
        page.wait_for_timeout(1_100)
        page.screenshot(path=str(out / "datasets.png"))
        dataset_name = next(
            (item["name"] for item in datasets if item["name"] == "Nocturne atelier"),
            next(item["name"] for item in datasets if int(item.get("media", 0)) > 0),
        )
        page.get_by_role("button", name=dataset_name, exact=True).first.click()
        page.wait_for_timeout(1_000)
        page.screenshot(path=str(out / "dataset-editor.png"))
        page.locator("dialog[open]").get_by_role(
            "button", name="Settings", exact=True
        ).click()
        page.wait_for_timeout(800)
        page.screenshot(path=str(out / "dataset-settings.png"))
        page.locator("dialog[open]").get_by_role("button", name="Close dialog").click()
        page.context.close()

        # Training light
        page = page_for("light")
        prepare_sdxl(page, base_url)
        page.screenshot(path=str(out / "training-light.png"))
        page.locator(
            "section[aria-labelledby='preview-heading']"
        ).scroll_into_view_if_needed()
        page.evaluate("window.scrollBy(0, -40)")
        page.wait_for_timeout(600)
        page.screenshot(path=str(out / "training-command.png"))
        page.context.close()

        # Training dark
        page = page_for("dark")
        prepare_flux(page, base_url)
        page.screenshot(path=str(out / "training-dark.png"))
        page.context.close()

        # Jobs, if any exist
        if jobs:
            for scheme in ("light", "dark"):
                page = page_for(scheme)
                page.goto(base_url + "/#/jobs", wait_until="domcontentloaded")
                page.wait_for_timeout(2_100)
                page.screenshot(path=str(out / f"hero-{scheme}.png"))
                page.context.close()

        # Static guides
        for route, filename in (
            ("deploy", "deploy.png"),
            ("settings", "settings.png"),
            ("about", "about.png"),
        ):
            page = page_for("light", height=1000)
            page.goto(base_url + f"/#/{route}", wait_until="domcontentloaded")
            page.wait_for_timeout(1_000)
            page.screenshot(path=str(out / filename))
            page.context.close()

        # Mobile
        page = page_for("light", width=390, height=844, mobile=True)
        prepare_sdxl(page, base_url)
        page.screenshot(path=str(out / "mobile-training.png"))
        page.context.close()

        browser.close()
    print(f"Screenshots written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
