"""Managed dataset CRUD, folder management, uploads, captions and media preview."""

from __future__ import annotations

import mimetypes
from typing import Annotated

from fastapi import APIRouter, File, Request, Response, UploadFile, status
from fastapi.responses import FileResponse

from ...application.dto import (
    CaptionInput,
    DatasetCreateInput,
    DatasetUpdateInput,
    FolderInput,
    UploadItem,
)
from ..deps import container_of
from ..schemas import (
    DatasetListOut,
    DatasetOut,
    DatasetTomlOut,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("", response_model=DatasetListOut)
async def list_datasets(request: Request) -> DatasetListOut:
    return DatasetListOut(datasets=await container_of(request).datasets.list_datasets())


@router.post("", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
async def create_dataset(payload: DatasetCreateInput, request: Request) -> DatasetOut:
    dataset = await container_of(request).datasets.create_dataset(payload)
    return DatasetOut.from_entity(dataset)


@router.get("/{dataset_id}", response_model=DatasetOut)
async def get_dataset(dataset_id: str, request: Request) -> DatasetOut:
    dataset = await container_of(request).datasets.get_dataset(dataset_id)
    return DatasetOut.from_entity(dataset)


@router.patch("/{dataset_id}", response_model=DatasetOut)
async def update_dataset(
    dataset_id: str, payload: DatasetUpdateInput, request: Request
) -> DatasetOut:
    dataset = await container_of(request).datasets.update_dataset(dataset_id, payload)
    return DatasetOut.from_entity(dataset)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_dataset(dataset_id: str, request: Request) -> Response:
    await container_of(request).datasets.delete_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{dataset_id}/config", response_model=DatasetTomlOut)
async def dataset_config(dataset_id: str, request: Request) -> DatasetTomlOut:
    rendered = await container_of(request).datasets.dataset_toml(dataset_id)
    return DatasetTomlOut(dataset_id=dataset_id, toml=rendered)


@router.post(
    "/{dataset_id}/folders",
    response_model=DatasetOut,
    status_code=status.HTTP_201_CREATED,
)
async def add_folder(dataset_id: str, payload: FolderInput, request: Request) -> DatasetOut:
    dataset = await container_of(request).datasets.add_folder(dataset_id, payload)
    return DatasetOut.from_entity(dataset)


@router.patch("/{dataset_id}/folders/{folder_id}", response_model=DatasetOut)
async def update_folder(
    dataset_id: str, folder_id: str, payload: FolderInput, request: Request
) -> DatasetOut:
    dataset = await container_of(request).datasets.update_folder(dataset_id, folder_id, payload)
    return DatasetOut.from_entity(dataset)


@router.delete("/{dataset_id}/folders/{folder_id}", response_model=DatasetOut)
async def delete_folder(dataset_id: str, folder_id: str, request: Request) -> DatasetOut:
    dataset = await container_of(request).datasets.delete_folder(dataset_id, folder_id)
    return DatasetOut.from_entity(dataset)


@router.post("/{dataset_id}/folders/{folder_id}/uploads", response_model=DatasetOut)
async def upload_media(
    dataset_id: str,
    folder_id: str,
    request: Request,
    files: Annotated[
        list[UploadFile], File(description="Images, videos and optional .txt captions")
    ],
) -> DatasetOut:
    uploads = [
        UploadItem(filename=file.filename or "upload.bin", stream=file.file) for file in files
    ]
    dataset = await container_of(request).datasets.upload_media(dataset_id, folder_id, uploads)
    return DatasetOut.from_entity(dataset)


@router.patch("/{dataset_id}/folders/{folder_id}/media/{media_name}", response_model=DatasetOut)
async def update_caption(
    dataset_id: str,
    folder_id: str,
    media_name: str,
    payload: CaptionInput,
    request: Request,
) -> DatasetOut:
    dataset = await container_of(request).datasets.set_caption(
        dataset_id, folder_id, media_name, payload
    )
    return DatasetOut.from_entity(dataset)


@router.delete("/{dataset_id}/folders/{folder_id}/media/{media_name}", response_model=DatasetOut)
async def delete_media(
    dataset_id: str, folder_id: str, media_name: str, request: Request
) -> DatasetOut:
    dataset = await container_of(request).datasets.delete_media(dataset_id, folder_id, media_name)
    return DatasetOut.from_entity(dataset)


@router.get("/{dataset_id}/folders/{folder_id}/media/{media_name}")
async def get_media(
    dataset_id: str, folder_id: str, media_name: str, request: Request
) -> FileResponse:
    path = await container_of(request).datasets.media_path(dataset_id, folder_id, media_name)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path=path, media_type=media_type, headers={"Cache-Control": "no-cache"})
