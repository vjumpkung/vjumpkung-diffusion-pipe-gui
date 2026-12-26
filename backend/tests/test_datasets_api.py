"""Dataset management API tests: CRUD, folders, uploads, captions and path safety."""

from __future__ import annotations

import io
import tomllib
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from app.domain.entities import DatasetOptions
from app.domain.errors import NotFoundError, UploadTooLargeError
from app.factory import create_app
from tests.support import PNG_BYTES, create_dataset, make_settings


async def test_dataset_lifecycle_uploads_pairs_captions_and_renders_toml(
    client: httpx.AsyncClient,
) -> None:
    empty = await client.get("/api/datasets")
    assert empty.status_code == 200
    assert empty.json() == {"datasets": []}

    dataset = await create_dataset(client, "Portraits")
    assert dataset["name"] == "Portraits"
    assert len(dataset["folders"]) == 1
    folder = dataset["folders"][0]
    assert folder["name"] == "images"
    assert sorted(item["media_name"] for item in folder["media"]) == ["cat.png", "dog.png"]
    cat = next(item for item in folder["media"] if item["media_name"] == "cat.png")
    assert cat["caption"] == "a cat, watercolor"
    assert cat["has_caption"] is True
    assert cat["kind"] == "image"

    summary = await client.get("/api/datasets")
    assert summary.status_code == 200
    listing = summary.json()["datasets"]
    assert listing[0]["name"] == "Portraits"
    assert listing[0]["media"] == 2
    assert listing[0]["captioned"] == 2
    assert listing[0]["resolutions"] == [512]

    detail = await client.get(f"/api/datasets/{dataset['id']}")
    assert detail.status_code == 200
    assert detail.json()["description"] == "A tiny dataset for tests"

    config = await client.get(f"/api/datasets/{dataset['id']}/config")
    assert config.status_code == 200
    rendered = config.json()["toml"]
    parsed = tomllib.loads(rendered)
    assert parsed["resolutions"] == [512]
    assert parsed["enable_ar_bucket"] is True
    assert parsed["frame_buckets"] == [1]
    assert parsed["directory"][0]["path"] == folder["path"]
    assert parsed["directory"][0]["num_repeats"] == 1
    assert "[[directory]]" in rendered

    media = await client.get(f"/api/datasets/{dataset['id']}/folders/{folder['id']}/media/cat.png")
    assert media.status_code == 200
    assert media.content == PNG_BYTES
    assert media.headers["content-type"].startswith("image/png")
    assert media.headers["cache-control"] == "no-cache"

    edited = await client.patch(
        f"/api/datasets/{dataset['id']}/folders/{folder['id']}/media/cat.png",
        json={"caption": "a curious cat, linocut"},
    )
    assert edited.status_code == 200
    cat = next(
        item for item in edited.json()["folders"][0]["media"] if item["media_name"] == "cat.png"
    )
    assert cat["caption"] == "a curious cat, linocut"

    deleted_media = await client.delete(
        f"/api/datasets/{dataset['id']}/folders/{folder['id']}/media/dog.png"
    )
    assert deleted_media.status_code == 200
    assert [item["media_name"] for item in deleted_media.json()["folders"][0]["media"]] == [
        "cat.png"
    ]
    assert not (Path(folder["path"]) / "dog.txt").exists()

    deleted = await client.delete(f"/api/datasets/{dataset['id']}")
    assert deleted.status_code == 204
    assert (await client.get(f"/api/datasets/{dataset['id']}")).status_code == 404
    assert not Path(folder["path"]).exists()


async def test_folders_and_general_options_round_trip(client: httpx.AsyncClient) -> None:
    dataset = await create_dataset(client, "Folder test")
    dataset_id = dataset["id"]
    folder_id = dataset["folders"][0]["id"]

    options = {
        "resolutions": [512, 768],
        "enable_ar_bucket": True,
        "min_ar": 0.5,
        "max_ar": 2,
        "num_ar_buckets": 9,
        "frame_buckets": [1, 33],
        "skip_empty_caption": False,
        "caption_prefix": "masterpiece, ",
        "cache_shuffle_num": 10,
        "cache_shuffle_delimiter": ", ",
    }
    updated = await client.patch(
        f"/api/datasets/{dataset_id}",
        json={
            "name": "Folder test renamed",
            "description": "Resolution and frame buckets",
            "options": options,
        },
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["name"] == "Folder test renamed"
    assert body["options"]["resolutions"] == [512, 768]
    assert body["options"]["frame_buckets"] == [1, 33]
    assert body["options"]["max_ar"] == 2.0
    assert body["options"]["skip_empty_caption"] is False

    added = await client.post(
        f"/api/datasets/{dataset_id}/folders",
        json={"name": "style reference", "num_repeats": 3},
    )
    assert added.status_code == 201
    style_folder = next(f for f in added.json()["folders"] if f["name"] == "style reference")
    assert style_folder["num_repeats"] == 3
    assert Path(style_folder["path"]).is_dir()

    renamed_folder = await client.patch(
        f"/api/datasets/{dataset_id}/folders/{style_folder['id']}",
        json={"name": "style refs", "num_repeats": 2},
    )
    assert renamed_folder.status_code == 200
    renamed = next(f for f in renamed_folder.json()["folders"] if f["id"] == style_folder["id"])
    assert renamed["name"] == "style refs"
    assert renamed["num_repeats"] == 2

    duplicate = await client.post(
        f"/api/datasets/{dataset_id}/folders",
        json={"name": "STYLE REFS", "num_repeats": 1},
    )
    assert duplicate.status_code == 422

    removed = await client.delete(f"/api/datasets/{dataset_id}/folders/{style_folder['id']}")
    assert removed.status_code == 200
    assert [folder["id"] for folder in removed.json()["folders"]] == [folder_id]
    assert not Path(style_folder["path"]).exists()
    last_folder = await client.delete(f"/api/datasets/{dataset_id}/folders/{folder_id}")
    assert last_folder.status_code == 422
    assert "at least one folder" in last_folder.json()["detail"]

    rendered = (await client.get(f"/api/datasets/{dataset_id}/config")).json()["toml"]
    parsed = tomllib.loads(rendered)
    assert parsed["resolutions"] == [512, 768]
    assert parsed["frame_buckets"] == [1, 33]
    assert parsed["caption_prefix"] == "masterpiece, "
    assert parsed["cache_shuffle_num"] == 10
    assert parsed["skip_empty_caption"] is False


async def test_dataset_validation_and_duplicate_names(client: httpx.AsyncClient) -> None:
    created = await client.post("/api/datasets", json={"name": "Characters"})
    assert created.status_code == 201
    duplicate = await client.post("/api/datasets", json={"name": "characters"})
    assert duplicate.status_code == 422
    assert "already exists" in duplicate.json()["detail"]

    blank = await client.post("/api/datasets", json={"name": "   "})
    assert blank.status_code == 422

    dataset = created.json()
    base_options = dataset["options"]
    invalid_cases = [
        {"resolutions": []},
        {"resolutions": [32]},
        {"min_ar": 3.0, "max_ar": 2.0},
        {"num_ar_buckets": 0},
        {"frame_buckets": []},
        {"frame_buckets": [2, 4]},
        {"frame_buckets": [1, 33, 33]},
        {"cache_shuffle_num": 101},
        {"cache_shuffle_delimiter": ""},
    ]
    for change in invalid_cases:
        response = await client.patch(
            f"/api/datasets/{dataset['id']}",
            json={
                "name": "Characters",
                "description": "",
                "options": {**base_options, **change},
            },
        )
        assert response.status_code == 422, change
        assert response.json()["detail"]


async def test_dataset_advanced_overrides_support_cosmos_buckets_and_protect_paths(
    client: httpx.AsyncClient,
) -> None:
    created = await client.post("/api/datasets", json={"name": "Cosmos buckets"})
    assert created.status_code == 201
    dataset = created.json()
    base_options = dataset["options"]
    assert base_options["advanced_toml"] == ""

    options = {
        **base_options,
        "resolutions": [960],
        "advanced_toml": "size_buckets = [[960, 960, 1], [960, 704, 1]]\nsubsample_ratio = 0.5",
    }
    updated = await client.patch(
        f"/api/datasets/{dataset['id']}",
        json={"name": "Cosmos buckets", "description": "", "options": options},
    )
    assert updated.status_code == 200, updated.text
    assert "subsample_ratio = 0.5" in updated.json()["options"]["advanced_toml"]
    rendered = (await client.get(f"/api/datasets/{dataset['id']}/config")).json()["toml"]
    parsed = tomllib.loads(rendered)
    assert parsed["size_buckets"] == [[960, 960, 1], [960, 704, 1]]
    assert parsed["subsample_ratio"] == 0.5
    assert len(parsed["directory"]) == 1

    bad_documents = [
        "size_buckets = [",
        "directory = []",
        "control_path = '/tmp/elsewhere'",
        "cache_dir = '/tmp/cache'",
        "[directory]\npath = '/tmp'",
    ]
    for document in bad_documents:
        response = await client.patch(
            f"/api/datasets/{dataset['id']}",
            json={
                "name": "Cosmos buckets",
                "description": "",
                "options": {**base_options, "advanced_toml": document},
            },
        )
        assert response.status_code == 422, document
        assert response.json()["field"] == "advanced_toml"
    # A failed update must leave the previous advanced override and directories intact.
    current = (await client.get(f"/api/datasets/{dataset['id']}")).json()
    assert "size_buckets" in current["options"]["advanced_toml"]
    assert current["options"]["advanced_toml"] != "directory = []"


async def test_upload_pairs_by_stem_sanitises_names_and_ignores_other_files(
    client: httpx.AsyncClient,
) -> None:
    dataset = await create_dataset(client, "Upload edge cases", upload=False)
    folder_id = dataset["folders"][0]["id"]
    response = await client.post(
        f"/api/datasets/{dataset['id']}/folders/{folder_id}/uploads",
        files=[
            ("files", ("../../portrait.png", PNG_BYTES, "image/png")),
            ("files", ("portrait.txt", b"safe caption", "text/plain")),
            ("files", ("notes.md", b"# ignored", "text/markdown")),
            ("files", ("unmatched.txt", b"ignored caption", "text/plain")),
        ],
    )
    assert response.status_code == 200, response.text
    folder = response.json()["folders"][0]
    assert [item["media_name"] for item in folder["media"]] == ["portrait.png"]
    assert folder["media"][0]["caption"] == "safe caption"
    assert not (Path(folder["path"]).parent / "portrait.png").exists()
    assert not (Path(folder["path"]) / "notes.md").exists()
    assert not (Path(folder["path"]) / "unmatched.txt").exists()

    unsupported = await client.post(
        f"/api/datasets/{dataset['id']}/folders/{folder_id}/uploads",
        files=[("files", ("notes.txt", b"no media", "text/plain"))],
    )
    assert unsupported.status_code == 422
    assert "No supported images or videos" in unsupported.json()["detail"]

    bad_name = await client.post(
        f"/api/datasets/{dataset['id']}/folders/{folder_id}/uploads",
        files=[("files", ("bad?.png", PNG_BYTES, "image/png"))],
    )
    assert bad_name.status_code == 422

    long_caption = "x" * 20_001
    too_long = await client.patch(
        f"/api/datasets/{dataset['id']}/folders/{folder_id}/media/portrait.png",
        json={"caption": long_caption},
    )
    assert too_long.status_code == 422
    assert "20000" in too_long.json()["detail"]

    missing = await client.patch(
        f"/api/datasets/{dataset['id']}/folders/{folder_id}/media/missing.png",
        json={"caption": "none"},
    )
    assert missing.status_code == 404


async def test_upload_size_limit_returns_413(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, max_upload_bytes=16)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            created = await client.post("/api/datasets", json={"name": "Tiny limit"})
            dataset = created.json()
            folder_id = dataset["folders"][0]["id"]
            response = await client.post(
                f"/api/datasets/{dataset['id']}/folders/{folder_id}/uploads",
                files=[("files", ("big.png", PNG_BYTES + b"x" * 100, "image/png"))],
            )
            assert response.status_code == 413
            assert "upload limit" in response.json()["detail"]
            detail = await client.get(f"/api/datasets/{dataset['id']}")
            assert detail.json()["folders"][0]["media"] == []


async def test_store_rejects_unknown_ids_and_path_traversal(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    container = app.state.container
    dataset = await create_dataset(client, "Store guard")
    store = container.dataset_store
    assert store.get("ds_missing") is None
    with pytest.raises(NotFoundError):
        store.media_file_path(dataset["id"], dataset["folders"][0]["id"], "missing.png")
    with pytest.raises(NotFoundError):
        store.media_file_path(dataset["id"], dataset["folders"][0]["id"], "../cat.png")
    assert store.delete("ds_missing") is False

    bad_options = DatasetOptions(resolutions=[64], frame_buckets=[1])
    assert bad_options.min_ar == 0.5
    with pytest.raises(UploadTooLargeError):
        files = [("too-big.png", io.BytesIO(b"x" * 100))]
        store.save_uploads(
            dataset["id"],
            dataset["folders"][0]["id"],
            files,
            max_bytes=16,
            updated_at="2026-01-01T00:00:00+00:00",
        )
