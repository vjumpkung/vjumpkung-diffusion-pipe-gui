"""Dataset, managed folder, media and caption tools."""

from __future__ import annotations

import base64
import binascii
import mimetypes
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from pydantic import Field

from .format import DI, RO, W, drop_empty, paginate, reply, truncate
from .loopback import Loopback, path_segment

# One MCP request body is capped at 4 MiB; base64 adds about a third.
MAX_UPLOAD_BYTES = 3_000_000
MAX_VIEW_BYTES = 2 * 1024 * 1024
MAX_BATCH = 500

DatasetId = Annotated[str, Field(description="A dataset id from list_datasets")]
FolderId = Annotated[str, Field(description="A folder id from get_dataset")]
DatasetOptions = Annotated[
    dict[str, Any] | None,
    Field(
        description="Complete dataset options object. Omit to use defaults on create "
        "or to keep the current options on update. Read get_dataset first."
    ),
]


def _dataset_path(dataset_id: str, suffix: str = "") -> str:
    return f"/api/datasets/{path_segment(dataset_id)}{suffix}"


def _folder_path(dataset_id: str, folder_id: str, suffix: str = "") -> str:
    return f"/api/datasets/{path_segment(dataset_id)}/folders/{path_segment(folder_id)}{suffix}"


def _require_folder(dataset: dict[str, Any], dataset_id: str, folder_id: str) -> dict[str, Any]:
    folder: dict[str, Any] | None = next(
        (item for item in dataset.get("folders") or [] if item["id"] == folder_id),
        None,
    )
    if folder is None:
        raise ToolError(
            f"HTTP 404: Folder '{folder_id}' was not found in dataset '{dataset_id}'. "
            "Call get_dataset for valid folder ids"
        )
    return folder


def _compact_media(
    media: dict[str, Any],
    *,
    caption_max_chars: int = 300,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "media_name": media["media_name"],
        "stem": media["stem"],
        "kind": media["kind"],
        "size_bytes": media["size"],
        "has_caption": media["has_caption"],
    }
    caption = (media.get("caption") or "").strip()
    if caption:
        out["caption"] = truncate(caption, caption_max_chars)
    return out


def _dataset_summary(row: dict[str, Any]) -> dict[str, Any]:
    return drop_empty(
        {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description") or None,
            "resolutions": row.get("resolutions"),
            "folders": row.get("folders"),
            "media": row.get("media"),
            "captioned": row.get("captioned"),
            "images": row.get("images"),
            "videos": row.get("videos"),
            "updated_at": row.get("updated_at"),
        }
    )


def _compact_dataset(
    gw: Loopback,
    row: dict[str, Any],
    *,
    include_media: bool = False,
) -> dict[str, Any]:
    folders: list[dict[str, Any]] = []
    for folder in row.get("folders") or []:
        item = drop_empty(
            {
                "id": folder["id"],
                "name": folder["name"],
                "num_repeats": folder["num_repeats"],
                "path": gw.relative(folder.get("path")),
                "media_count": folder.get("media_count"),
                "captioned_count": folder.get("captioned_count"),
            }
        )
        if include_media:
            item["media"] = [_compact_media(media) for media in folder.get("media") or []]
        folders.append(item)
    return drop_empty(
        {
            "id": row["id"],
            "name": row["name"],
            "description": row.get("description") or None,
            "options": row.get("options"),
            "folders": folders,
            "media_count": row.get("media_count"),
            "captioned_count": row.get("captioned_count"),
            "image_count": row.get("image_count"),
            "video_count": row.get("video_count"),
            "updated_at": row.get("updated_at"),
        }
    )


def _media_lookup(folder: dict[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for media in folder.get("media") or []:
        lookup[media["media_name"].casefold()] = media["media_name"]
        lookup[media["stem"].casefold()] = media["media_name"]
    return lookup


def register(mcp: FastMCP, gw: Loopback) -> None:
    @mcp.tool(annotations=RO)
    async def list_datasets() -> ToolResult:
        """List the managed datasets with media and caption counts."""
        payload = await gw.json("GET", "/api/datasets")
        datasets = [_dataset_summary(row) for row in payload["datasets"]]
        return reply({"total": len(datasets), "datasets": datasets})

    @mcp.tool(annotations=RO)
    async def get_dataset(
        dataset_id: DatasetId,
        include_media: Annotated[
            bool, Field(description="Include every folder's media entries in this result")
        ] = False,
    ) -> ToolResult:
        """Read one dataset's options and folders with their ids.

        Media is omitted by default to keep the result small; use
        list_dataset_media to page through it, or set include_media=true.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        return reply(_compact_dataset(gw, row, include_media=include_media))

    @mcp.tool(annotations=W)
    async def create_dataset(
        name: Annotated[str, Field(min_length=1, max_length=80)],
        description: Annotated[str, Field(max_length=500)] = "",
        options: DatasetOptions = None,
    ) -> ToolResult:
        """Create a managed dataset with a first folder named 'images'.

        The dataset stores media under the workspace. Options control resolutions,
        aspect-ratio and frame buckets, caption prefix/shuffle/advanced TOML.
        Omit options for the defaults; use get_dataset to see the full shape.
        Names are unique case-insensitively.
        """
        body: dict[str, Any] = {"name": name, "description": description}
        if options is not None:
            body["options"] = options
        row = await gw.json("POST", "/api/datasets", json=body)
        return reply(_compact_dataset(gw, row))

    @mcp.tool(annotations=DI)
    async def update_dataset(
        dataset_id: DatasetId,
        name: Annotated[str, Field(min_length=1, max_length=80)],
        description: Annotated[str | None, Field(max_length=500)] = None,
        options: DatasetOptions = None,
    ) -> ToolResult:
        """Update a dataset's name, description and options.

        Omitted description/options keep their current values. Options, when
        given, replace the complete options object; read it with get_dataset
        first. Queued/running jobs snapshot the rendered configs, but their media
        still comes from this live dataset; avoid changing captions, media or
        folders until those jobs finish.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        body = {
            "name": name,
            "description": row.get("description", "") if description is None else description,
            "options": row["options"] if options is None else options,
        }
        updated = await gw.json("PATCH", _dataset_path(dataset_id), json=body)
        return reply(_compact_dataset(gw, updated))

    @mcp.tool(annotations=DI)
    async def delete_dataset(dataset_id: DatasetId) -> ToolResult:
        """Delete a dataset, its metadata and its managed media folder.

        Past jobs and collected training outputs are untouched, but a queued or
        running job that uses this dataset's media can fail. Cancel such jobs
        first. This is irreversible.
        """
        await gw.call("DELETE", _dataset_path(dataset_id))
        return reply({"deleted": dataset_id})

    @mcp.tool(annotations=RO)
    async def export_dataset_toml(dataset_id: DatasetId) -> ToolResult:
        """Render a dataset as the TOML text diffusion-pipe consumes."""
        payload = await gw.json("GET", _dataset_path(dataset_id, "/config"))
        return ToolResult(content=payload["toml"])

    @mcp.tool(annotations=W)
    async def add_dataset_folder(
        dataset_id: DatasetId,
        name: Annotated[str, Field(min_length=1, max_length=60)],
        num_repeats: Annotated[int, Field(ge=1, le=1000)] = 1,
    ) -> ToolResult:
        """Add an empty media folder inside a dataset.

        Folder names are unique inside the dataset. The result lists all folders
        with their ids, which upload and caption tools use as folder_id.
        """
        row = await gw.json(
            "POST",
            _dataset_path(dataset_id, "/folders"),
            json={"name": name, "num_repeats": num_repeats},
        )
        return reply(_compact_dataset(gw, row))

    @mcp.tool(annotations=DI)
    async def update_dataset_folder(
        dataset_id: DatasetId,
        folder_id: FolderId,
        name: Annotated[str | None, Field(min_length=1, max_length=60)] = None,
        num_repeats: Annotated[int | None, Field(ge=1, le=1000)] = None,
    ) -> ToolResult:
        """Rename a dataset folder or change its repeat count.

        Omitted fields keep their current values, so a rename never resets the
        repeat count and a repeat change never renames the folder.
        """
        dataset = await gw.json("GET", _dataset_path(dataset_id))
        folder = _require_folder(dataset, dataset_id, folder_id)
        row = await gw.json(
            "PATCH",
            _folder_path(dataset_id, folder_id),
            json={
                "name": folder["name"] if name is None else name,
                "num_repeats": (folder["num_repeats"] if num_repeats is None else num_repeats),
            },
        )
        return reply(_compact_dataset(gw, row))

    @mcp.tool(annotations=DI)
    async def delete_dataset_folder(
        dataset_id: DatasetId,
        folder_id: FolderId,
    ) -> ToolResult:
        """Delete a dataset folder with its media and captions.

        The last remaining folder cannot be deleted. A queued or running job that
        uses this dataset can fail after deletion, so finish or cancel it first.
        This is irreversible.
        """
        row = await gw.json("DELETE", _folder_path(dataset_id, folder_id))
        return reply(_compact_dataset(gw, row))

    @mcp.tool(annotations=RO)
    async def list_dataset_media(
        dataset_id: DatasetId,
        folder_id: Annotated[
            str | None, Field(description="Only media in this folder; null means all folders")
        ] = None,
        only_missing_captions: Annotated[
            bool, Field(description="Only media without caption text")
        ] = False,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=1, le=MAX_BATCH)] = 100,
        caption_max_chars: Annotated[
            int, Field(ge=0, le=5000, description="Shorten longer captions")
        ] = 300,
    ) -> ToolResult:
        """List dataset media with captions, one page at a time.

        An entry without caption text has no 'caption' key. 'missing_captions'
        counts media without caption text across the selected folders.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        folders: list[dict[str, Any]] = row.get("folders") or []
        if folder_id is not None:
            folders = [_require_folder(row, dataset_id, folder_id)]
        entries: list[dict[str, Any]] = []
        missing = 0
        for folder in folders:
            for media in folder.get("media") or []:
                caption = (media.get("caption") or "").strip()
                is_missing = not caption
                if is_missing:
                    missing += 1
                if only_missing_captions and not is_missing:
                    continue
                entries.append(
                    {
                        "folder_id": folder["id"],
                        "folder_name": folder["name"],
                        **_compact_media(media, caption_max_chars=caption_max_chars),
                    }
                )
        window, meta = paginate(entries, offset, limit)
        return reply(
            {
                "dataset_id": dataset_id,
                "missing_captions": missing,
                **meta,
                "media": window,
            }
        )

    @mcp.tool(annotations=DI)
    async def upload_dataset_media(
        dataset_id: DatasetId,
        folder_id: FolderId,
        filename: Annotated[
            str,
            Field(
                max_length=180,
                description="File name with an image/video extension, e.g. cat.png or clip.mp4",
            ),
        ],
        content_base64: Annotated[
            str,
            Field(
                max_length=4_100_000,
                description="The media file, base64 encoded (data: prefix accepted)",
            ),
        ],
        caption: Annotated[
            str | None,
            Field(max_length=20_000, description="Optional caption saved as <stem>.txt"),
        ] = None,
    ) -> ToolResult:
        """Upload one image or video (max 3 MB decoded) into a managed folder.

        Supported images: png, jpg, jpeg, webp, bmp, gif. Supported videos: mp4,
        webm, mov, mkv, avi. Re-uploading the same name replaces the media. For
        larger files or batches, use the REST multipart route
        POST /api/datasets/{dataset_id}/folders/{folder_id}/uploads with field
        'files' (see docs/api.md). Pass a caption to write its .txt sidecar.
        Avoid replacing media used by a queued or running job.
        """
        encoded = content_base64.strip()
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[-1]
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise ToolError(
                "HTTP 422: content_base64 is not valid base64. Send the base64 text "
                "of the media file without line breaks"
            ) from None
        if not raw:
            raise ToolError("HTTP 422: content_base64 is empty. Send the media bytes")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ToolError(
                f"HTTP 413: The media is {len(raw)} bytes, over the "
                f"{MAX_UPLOAD_BYTES}-byte limit of this tool. Use the REST multipart "
                "upload route for larger files"
            )
        base_name = filename.replace("\\", "/").split("/")[-1].strip()
        if not base_name:
            raise ToolError("HTTP 422: filename is invalid")
        before = await gw.json("GET", _dataset_path(dataset_id))
        before_folder = _require_folder(before, dataset_id, folder_id)
        before_names = {media["media_name"] for media in before_folder.get("media") or []}
        mime = mimetypes.guess_type(base_name)[0] or "application/octet-stream"
        saved = await gw.json(
            "POST",
            _folder_path(dataset_id, folder_id, "/uploads"),
            files=[("files", (filename, raw, mime))],
        )
        saved_folder = _require_folder(saved, dataset_id, folder_id)
        media = next(
            (
                item
                for item in saved_folder.get("media") or []
                if item["media_name"].casefold() == base_name.casefold()
            ),
            None,
        )
        if media is None:
            media = next(
                (
                    item
                    for item in saved_folder.get("media") or []
                    if item["media_name"] not in before_names
                ),
                None,
            )
        if media is None:
            raise ToolError("HTTP 404: The uploaded media was not found in the folder")
        if caption is not None:
            saved = await gw.json(
                "PATCH",
                _folder_path(
                    dataset_id,
                    folder_id,
                    f"/media/{path_segment(media['media_name'])}",
                ),
                json={"caption": caption},
            )
            saved_folder = _require_folder(saved, dataset_id, folder_id)
            media = next(
                (
                    item
                    for item in saved_folder.get("media") or []
                    if item["media_name"] == media["media_name"]
                ),
                media,
            )
        return reply(
            {
                "dataset_id": dataset_id,
                "folder_id": folder_id,
                "media": _compact_media(media, caption_max_chars=20_000),
            }
        )

    @mcp.tool(annotations=RO)
    async def view_dataset_media(
        dataset_id: DatasetId,
        folder_id: FolderId,
        media_name: Annotated[str, Field(description="A media_name from list_dataset_media")],
    ) -> Image:
        """Look at one image (returned as image content, max 2 MiB).

        Videos are not decoded; the error includes their REST URL. Larger images
        are refused with their download URL instead of being loaded.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        folder = _require_folder(row, dataset_id, folder_id)
        media = next(
            (item for item in folder.get("media") or [] if item["media_name"] == media_name),
            None,
        )
        if media is None:
            raise ToolError(
                f"HTTP 404: Media file '{media_name}' was not found. "
                "Call list_dataset_media for valid names"
            )
        path = _folder_path(dataset_id, folder_id, f"/media/{path_segment(media_name)}")
        url = f"{gw.base_url()}{path}"
        if media["kind"] != "image":
            raise ToolError(
                f"HTTP 422: Only image media can be viewed here. Download it from {url}"
            )
        if media["size"] > MAX_VIEW_BYTES:
            raise ToolError(
                f"HTTP 413: The image is {media['size']} bytes, over the "
                f"{MAX_VIEW_BYTES}-byte limit of view_dataset_media. Fetch it from {url}"
            )
        response = await gw.call("GET", path)
        if len(response.content) > MAX_VIEW_BYTES:
            raise ToolError(
                f"HTTP 413: The image is {len(response.content)} bytes, over the "
                f"{MAX_VIEW_BYTES}-byte limit of view_dataset_media. Fetch it from {url}"
            )
        media_type = response.headers.get("content-type", "image/png")
        return Image(data=response.content, format=media_type.split("/")[-1])

    @mcp.tool(annotations=DI)
    async def set_captions(
        dataset_id: DatasetId,
        folder_id: FolderId,
        captions: Annotated[
            dict[str, str],
            Field(
                min_length=1,
                max_length=MAX_BATCH,
                description="Media file name or stem -> caption text (max 500 entries)",
            ),
        ],
    ) -> ToolResult:
        """Write or replace captions for many media files in one folder.

        Keys are media file names (cat.png) or stems (cat). Each entry succeeds
        or fails independently; 'failed' lists keys with no matching media.
        Caption text is stored in <stem>.txt next to the media. Avoid editing
        captions of a dataset used by a queued or running job.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        folder = _require_folder(row, dataset_id, folder_id)
        lookup = _media_lookup(folder)
        updated = 0
        failed: list[dict[str, str]] = []
        for key, text in captions.items():
            actual = lookup.get(key.casefold())
            if actual is None:
                failed.append(
                    {
                        "name": key,
                        "error": "HTTP 404: No media with this file name or stem in the folder",
                    }
                )
                continue
            try:
                await gw.json(
                    "PATCH",
                    _folder_path(dataset_id, folder_id, f"/media/{path_segment(actual)}"),
                    json={"caption": text},
                )
                updated += 1
            except ToolError as error:
                failed.append({"name": key, "error": str(error)})
        return reply(drop_empty({"updated": updated, "failed": failed or None}))

    @mcp.tool(annotations=DI)
    async def delete_dataset_media(
        dataset_id: DatasetId,
        folder_id: FolderId,
        media_names: Annotated[
            list[str],
            Field(
                min_length=1,
                max_length=MAX_BATCH,
                description="Media file names or stems to delete (max 500)",
            ),
        ],
    ) -> ToolResult:
        """Delete media and their captions from a dataset folder.

        Each file succeeds or fails independently; 'failed' lists names that did
        not exist or were invalid. A caption is kept while another media file
        with the same stem remains. A queued or running job that uses this
        dataset can fail, so finish or cancel it first. This is irreversible.
        """
        row = await gw.json("GET", _dataset_path(dataset_id))
        folder = _require_folder(row, dataset_id, folder_id)
        lookup = _media_lookup(folder)
        deleted = 0
        failed: list[dict[str, str]] = []
        for name in media_names:
            actual = lookup.get(name.casefold(), name)
            try:
                await gw.call(
                    "DELETE",
                    _folder_path(dataset_id, folder_id, f"/media/{path_segment(actual)}"),
                )
                deleted += 1
            except ToolError as error:
                failed.append({"name": name, "error": str(error)})
        return reply(drop_empty({"deleted": deleted, "failed": failed or None}))
