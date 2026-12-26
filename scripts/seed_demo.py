"""Seed a deterministic, attractive demo workspace through the real API.

Requires Pillow for generating the sample artwork:

    uv run --with pillow --project backend python scripts/seed_demo.py

Everything goes through FastAPI's in-process ASGI transport, so this exercises dataset
creation, folder management, uploads, caption pairing and metadata updates exactly as
the browser would. Re-running the script against the same workspace is a no-op.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import httpx  # noqa: E402

from app.config import Settings  # noqa: E402
from app.factory import create_app  # noqa: E402


def gradient(top: tuple[int, int, int], bottom: tuple[int, int, int], size: int) -> Any:
    from PIL import Image

    image = Image.new("RGB", (size, size), top)
    pixels = image.load()
    assert pixels is not None
    for y in range(size):
        ratio = y / max(1, size - 1)
        eased = ratio * ratio * (3 - 2 * ratio)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * eased) for i in range(3))
        for x in range(size):
            pixels[x, y] = color
    return image


def render_scene(kind: str, seed: int, size: int = 640) -> bytes:
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(seed)
    if kind in {"harbor", "ridge", "dusk", "mist"}:
        palettes = {
            "harbor": (
                (17, 28, 54),
                (70, 96, 140),
                (246, 220, 170),
                (23, 39, 63),
                (39, 61, 92),
            ),
            "ridge": (
                (24, 40, 78),
                (123, 132, 174),
                (211, 235, 247),
                (31, 45, 76),
                (52, 70, 104),
            ),
            "dusk": (
                (62, 46, 87),
                (242, 157, 110),
                (255, 230, 168),
                (94, 49, 72),
                (51, 39, 65),
            ),
            "mist": (
                (205, 222, 214),
                (137, 164, 171),
                (254, 240, 206),
                (89, 115, 116),
                (62, 84, 93),
            ),
        }
        top, bottom, orb, hill_a, hill_b = palettes[kind]
        image = gradient(top, bottom, size)
        draw = ImageDraw.Draw(image, "RGBA")
        if kind in {"harbor", "ridge"}:
            for _ in range(64):
                x, y = rng.randint(8, size - 8), rng.randint(8, int(size * 0.52))
                radius = rng.choice([1, 1, 1, 2, 2])
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=(255, 250, 220, rng.randint(80, 190)),
                )
        orb_x = {"harbor": 438, "ridge": 212, "dusk": 418, "mist": 230}[kind]
        orb_y = {"harbor": 212, "ridge": 178, "dusk": 258, "mist": 200}[kind]
        radius = {"harbor": 46, "ridge": 54, "dusk": 72, "mist": 40}[kind]
        glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow, "RGBA")
        glow_draw.ellipse(
            (
                orb_x - radius * 2.2,
                orb_y - radius * 2.2,
                orb_x + radius * 2.2,
                orb_y + radius * 2.2,
            ),
            fill=(*orb, 46),
        )
        glow = glow.filter(ImageFilter.GaussianBlur(34))
        image = Image.alpha_composite(image.convert("RGBA"), glow)
        draw = ImageDraw.Draw(image, "RGBA")
        draw.ellipse(
            (orb_x - radius, orb_y - radius, orb_x + radius, orb_y + radius), fill=orb
        )
        if kind == "harbor":
            draw.rectangle((0, int(size * 0.64), size, size), fill=(43, 77, 108, 255))
            for index in range(18):
                y = int(size * 0.65) + index * 15
                width = max(10, radius * 2 - index * 4)
                draw.rounded_rectangle(
                    (orb_x - width // 2, y, orb_x + width // 2, y + 4),
                    radius=2,
                    fill=(255, 228, 184, max(18, 120 - index * 6)),
                )
        for layer, color in enumerate((hill_a, hill_b)):
            points = [(0, size)]
            phase = rng.uniform(0, math.tau)
            for x in range(0, size + 16, 16):
                y = (
                    size * (0.57 + layer * 0.13)
                    + math.sin(x / (86 + layer * 32) + phase) * (32 - layer * 7)
                    + math.sin(x / 31 + phase) * 8
                )
                points.append((x, int(y)))
            points.extend([(size, size), (0, size)])
            draw.polygon(points, fill=(*color, 255))
        if kind == "dusk":
            for x in (120, 168, 207, 495, 540):
                h = rng.randint(34, 64)
                draw.line(
                    (x, int(size * 0.76), x, int(size * 0.76) + h),
                    fill=(34, 34, 48, 255),
                    width=4,
                )
                draw.ellipse(
                    (x - 18, int(size * 0.76) - 14, x + 18, int(size * 0.76) + 18),
                    fill=(39, 42, 55, 255),
                )
        if kind == "mist":
            for index in range(4):
                y = int(size * (0.68 + index * 0.06))
                draw.ellipse(
                    (-80, y, size + 80, y + 70), fill=(235, 239, 231, 50 - index * 8)
                )
    else:
        backdrops = {
            "lanterns": ((22, 49, 57), (135, 87, 95), (255, 214, 128)),
            "ceramics": ((221, 191, 171), (116, 140, 152), (250, 238, 214)),
            "vessels": ((46, 55, 84), (135, 97, 112), (245, 201, 145)),
        }
        top, bottom, accent = backdrops[kind]
        image = gradient(top, bottom, size)
        draw = ImageDraw.Draw(image, "RGBA")
        table_y = int(size * 0.74)
        draw.rectangle((0, table_y, size, size), fill=(28, 34, 41, 190))
        draw.line((0, table_y, size, table_y), fill=(251, 226, 190, 100), width=2)
        if kind == "lanterns":
            for cy, cx, radius, alpha in (
                (150, 180, 46, 190),
                (225, 340, 72, 230),
                (140, 492, 38, 170),
                (112, 95, 24, 150),
            ):
                glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                ImageDraw.Draw(glow, "RGBA").ellipse(
                    (
                        cx - radius * 2,
                        cy - radius * 2,
                        cx + radius * 2,
                        cy + radius * 2,
                    ),
                    fill=(255, 185, 92, 70),
                )
                glow = glow.filter(ImageFilter.GaussianBlur(24))
                image = Image.alpha_composite(image.convert("RGBA"), glow)
            draw = ImageDraw.Draw(image, "RGBA")
            for cy, cx, radius in (
                (150, 180, 46),
                (225, 340, 72),
                (140, 492, 38),
                (112, 95, 24),
            ):
                draw.line((cx, 0, cx, cy - radius), fill=(37, 33, 42, 220), width=2)
                draw.rounded_rectangle(
                    (cx - radius * 0.72, cy - radius, cx + radius * 0.72, cy + radius),
                    radius=int(radius * 0.65),
                    fill=(*accent, 235),
                    outline=(255, 245, 213, 180),
                    width=2,
                )
                draw.line(
                    (cx, cy - radius, cx, cy + radius),
                    fill=(195, 111, 86, 120),
                    width=1,
                )
            draw.ellipse((224, table_y - 10, 456, table_y + 30), fill=(15, 23, 28, 150))
        else:
            for _ in range(6):
                x, y = rng.randint(40, size - 40), rng.randint(50, table_y - 160)
                radius = rng.randint(26, 80)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill=(*accent, rng.randint(24, 60)),
                )
            cx = 320
            base_y = table_y + 6
            draw.ellipse(
                (cx - 190, base_y - 18, cx + 190, base_y + 22), fill=(15, 24, 31, 130)
            )
            body = [
                (cx - 90, base_y),
                (cx - 128, base_y - 116),
                (cx - 94, base_y - 228),
                (cx - 46, base_y - 262),
                (cx + 54, base_y - 262),
                (cx + 102, base_y - 224),
                (cx + 128, base_y - 112),
                (cx + 96, base_y),
            ]
            draw.polygon(body, fill=(218, 190, 162, 245))
            draw.line(
                (cx - 64, base_y - 238, cx - 64, base_y - 14),
                fill=(255, 247, 231, 130),
                width=8,
            )
            draw.ellipse(
                (cx - 54, base_y - 280, cx + 54, base_y - 238), fill=(120, 82, 70, 255)
            )
            draw.arc(
                (cx - 92, base_y - 120, cx + 86, base_y + 34),
                200,
                342,
                fill=(89, 116, 133, 160),
                width=10,
            )
            draw.arc(
                (cx - 88, base_y - 152, cx + 68, base_y - 4),
                210,
                320,
                fill=(244, 223, 197, 150),
                width=5,
            )
            if kind == "ceramics":
                for index, color in enumerate(
                    ((93, 132, 143, 255), (224, 143, 121, 255))
                ):
                    ox = 152 if index == 0 else 503
                    draw.ellipse(
                        (ox - 62, base_y - 8, ox + 62, base_y + 20),
                        fill=(15, 24, 31, 120),
                    )
                    draw.pieslice(
                        (ox - 56, base_y - 112, ox + 56, base_y + 8), 0, 180, fill=color
                    )
                    draw.ellipse(
                        (ox - 56, base_y - 68, ox + 56, base_y - 24),
                        fill=color,
                        outline=(248, 233, 212, 150),
                        width=3,
                    )
    image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


NOCTURNE_FIRST_FOLDER = [
    (
        "moonlit-harbor",
        "harbor",
        11,
        "a quiet harbor at blue hour, a pale moon over layered hills, small reflected lights on still water, painterly",
    ),
    (
        "indigo-ridge",
        "ridge",
        23,
        "an indigo mountain ridge under a bright cold moon, scattered stars, calm minimal night landscape",
    ),
    (
        "amber-dusk",
        "dusk",
        37,
        "an amber dusk over rolling hills, a large warm sun, sparse tree silhouettes, muted plum foreground",
    ),
    (
        "sea-mist",
        "mist",
        41,
        "pale sea mist drifting across soft sage hills, a low cream sun, quiet atmospheric landscape",
    ),
]

NOCTURNE_SECOND_FOLDER = [
    (
        "paper-lanterns",
        "lanterns",
        53,
        "three glowing paper lanterns hanging above a dark table, warm amber light, teal and plum studio background",
    ),
    (
        "ceramic-study",
        "ceramics",
        67,
        "a tall hand-thrown ceramic vase with two smaller bowls on a dark table, dusty earth tones, soft studio light",
    ),
    (
        "evening-vessels",
        "vessels",
        71,
        "a pale stoneware vase in a moonlit studio, warm circular highlights, restrained nighttime palette",
    ),
]


async def seed(settings: Settings) -> None:
    settings.ensure_directories()
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://seed.local"
        ) as client:
            existing = (await client.get("/api/datasets")).json()["datasets"]
            if any(item["name"] == "Nocturne atelier" for item in existing):
                print("Demo datasets already exist; nothing to seed.")
                return

            created = await client.post(
                "/api/datasets",
                json={
                    "name": "Nocturne atelier",
                    "description": "A small visual study in low light: moonlit landscapes and quiet still lifes, with paired captions for LoRA experiments.",
                },
            )
            created.raise_for_status()
            dataset = created.json()
            dataset_id = dataset["id"]
            first_folder = dataset["folders"][0]

            options = {
                "resolutions": [768, 1024],
                "enable_ar_bucket": True,
                "min_ar": 0.5,
                "max_ar": 2,
                "num_ar_buckets": 9,
                "frame_buckets": [1],
                "skip_empty_caption": True,
                "caption_prefix": "nocturne, ",
                "cache_shuffle_num": 4,
                "cache_shuffle_delimiter": ", ",
            }
            renamed = await client.patch(
                f"/api/datasets/{dataset_id}/folders/{first_folder['id']}",
                json={"name": "moonlit landscapes", "num_repeats": 2},
            )
            renamed.raise_for_status()
            updated = await client.patch(
                f"/api/datasets/{dataset_id}",
                json={
                    "name": "Nocturne atelier",
                    "description": "A small visual study in low light: moonlit landscapes and quiet still lifes, with paired captions for LoRA experiments.",
                    "options": options,
                },
            )
            updated.raise_for_status()

            first_files: list[tuple[str, tuple[str, bytes, str]]] = []
            for name, kind, seed_value, caption in NOCTURNE_FIRST_FOLDER:
                first_files.append(
                    (
                        "files",
                        (f"{name}.png", render_scene(kind, seed_value), "image/png"),
                    )
                )
                first_files.append(
                    ("files", (f"{name}.txt", caption.encode("utf-8"), "text/plain"))
                )
            first_upload = await client.post(
                f"/api/datasets/{dataset_id}/folders/{first_folder['id']}/uploads",
                files=first_files,
            )
            first_upload.raise_for_status()

            second = await client.post(
                f"/api/datasets/{dataset_id}/folders",
                json={"name": "still lifes", "num_repeats": 1},
            )
            second.raise_for_status()
            second_folder = next(
                folder
                for folder in second.json()["folders"]
                if folder["name"] == "still lifes"
            )

            second_files: list[tuple[str, tuple[str, bytes, str]]] = []
            for name, kind, seed_value, caption in NOCTURNE_SECOND_FOLDER:
                second_files.append(
                    (
                        "files",
                        (f"{name}.png", render_scene(kind, seed_value), "image/png"),
                    )
                )
                second_files.append(
                    ("files", (f"{name}.txt", caption.encode("utf-8"), "text/plain"))
                )
            second_upload = await client.post(
                f"/api/datasets/{dataset_id}/folders/{second_folder['id']}/uploads",
                files=second_files,
            )
            second_upload.raise_for_status()

            empty = await client.post(
                "/api/datasets",
                json={
                    "name": "Texture studies",
                    "description": "Scratch space for close-up material and surface tests. Upload media before queueing a run.",
                },
            )
            empty.raise_for_status()
            print(
                f"Seeded 'Nocturne atelier' ({dataset_id}) with 7 captioned images in 2 folders, "
                "plus an empty 'Texture studies' dataset."
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=ROOT / "workspace",
        help="Workspace root for the demo data.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="App data root (defaults inside workspace).",
    )
    args = parser.parse_args()
    workspace = args.workspace.expanduser().resolve()
    data_root = (
        args.data.expanduser().resolve()
        if args.data
        else workspace / ".diffusion-pipe-gui"
    )
    settings = Settings(
        repo_root=ROOT,
        workspace_root=workspace,
        data_root=data_root,
        web_dir=ROOT / "backend" / "web",
        dp_dir=workspace / "diffusion-pipe",
        dp_python=workspace / "diffusion-pipe" / ".venv" / "bin" / "python",
        dp_launcher=None,
        runtime_mode="demo",
        password=None,
        cookie_secure=False,
        max_upload_bytes=512 * 1024 * 1024,
        demo_step_delay=0.25,
        version="0.1.0",
    )
    asyncio.run(seed(settings))
    print(f"Workspace: {workspace}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
