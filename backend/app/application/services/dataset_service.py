"""Dataset management use cases: metadata, folders, uploads and captions."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from ...domain.entities import Dataset, DatasetFolder, DatasetOptions
from ...domain.errors import (
    NotFoundError,
    UnsupportedUploadError,
)
from ...domain.errors import ValidationError as DomainValidationError
from ...domain.ports import BinaryStream, Clock, DatasetStore, IdGenerator
from ...domain.services.path_guard import validate_display_name
from ..dto import (
    CaptionInput,
    DatasetCreateInput,
    DatasetOptionsInput,
    DatasetSummary,
    DatasetUpdateInput,
    FolderInput,
    UploadItem,
)
from .dataset_renderer import DatasetTomlRenderer

_MAX_CAPTION_LENGTH = 20_000
_MAX_DESCRIPTION_LENGTH = 500


class DatasetService:
    def __init__(
        self,
        store: DatasetStore,
        clock: Clock,
        ids: IdGenerator,
        renderer: DatasetTomlRenderer,
        max_upload_bytes: int,
    ) -> None:
        self._store: DatasetStore = store
        self._clock: Clock = clock
        self._ids: IdGenerator = ids
        self._renderer: DatasetTomlRenderer = renderer
        self._max_upload_bytes: int = max_upload_bytes

    async def list_datasets(self) -> list[DatasetSummary]:
        datasets = await asyncio.to_thread(self._store.list_all)
        return [DatasetSummary.from_entity(dataset) for dataset in datasets]

    async def get_dataset(self, dataset_id: str) -> Dataset:
        dataset = await asyncio.to_thread(self._store.get, dataset_id)
        if dataset is None:
            raise NotFoundError(f"Dataset '{dataset_id}' was not found")
        return dataset

    async def create_dataset(self, payload: DatasetCreateInput) -> Dataset:
        name = validate_display_name(payload.name, field="name", max_length=80)
        description = self._validate_description(payload.description)
        options = self._validate_options(payload.options) if payload.options else DatasetOptions()
        existing = await asyncio.to_thread(self._store.list_all)
        self._ensure_unique_name(name, existing)

        now = self._clock.now_iso()
        dataset = Dataset(
            id=self._ids.new_id("ds"),
            name=name,
            description=description,
            options=options,
            folders=[
                DatasetFolder(
                    id=self._ids.new_id("fd"),
                    name="images",
                    num_repeats=1,
                    path="",
                    media=[],
                )
            ],
            created_at=now,
            updated_at=now,
        )
        await asyncio.to_thread(self._store.add, dataset)
        return await self.get_dataset(dataset.id)

    async def update_dataset(self, dataset_id: str, payload: DatasetUpdateInput) -> Dataset:
        current = await self.get_dataset(dataset_id)
        name = validate_display_name(payload.name, field="name", max_length=80)
        description = self._validate_description(payload.description)
        options = self._validate_options(payload.options)
        existing = await asyncio.to_thread(self._store.list_all)
        self._ensure_unique_name(name, existing, exclude_id=dataset_id)
        updated = await asyncio.to_thread(
            self._store.update,
            dataset_id,
            name=name,
            description=description,
            options=options,
            updated_at=self._clock.now_iso(),
        )
        return updated if updated is not None else current

    async def delete_dataset(self, dataset_id: str) -> None:
        deleted = await asyncio.to_thread(self._store.delete, dataset_id)
        if not deleted:
            raise NotFoundError(f"Dataset '{dataset_id}' was not found")

    async def add_folder(self, dataset_id: str, payload: FolderInput) -> Dataset:
        dataset = await self.get_dataset(dataset_id)
        name, repeats = self._validate_folder(payload)
        self._ensure_unique_folder_name(name, dataset, exclude_id=None)
        updated = await asyncio.to_thread(
            self._store.add_folder,
            dataset_id,
            self._ids.new_id("fd"),
            name,
            repeats,
            self._clock.now_iso(),
        )
        return updated if updated is not None else dataset

    async def update_folder(self, dataset_id: str, folder_id: str, payload: FolderInput) -> Dataset:
        dataset = await self.get_dataset(dataset_id)
        name, repeats = self._validate_folder(payload)
        if not any(folder.id == folder_id for folder in dataset.folders):
            raise NotFoundError(f"Folder '{folder_id}' was not found")
        self._ensure_unique_folder_name(name, dataset, exclude_id=folder_id)
        updated = await asyncio.to_thread(
            self._store.update_folder,
            dataset_id,
            folder_id,
            name=name,
            num_repeats=repeats,
            updated_at=self._clock.now_iso(),
        )
        return updated if updated is not None else dataset

    async def delete_folder(self, dataset_id: str, folder_id: str) -> Dataset:
        dataset = await self.get_dataset(dataset_id)
        if not any(folder.id == folder_id for folder in dataset.folders):
            raise NotFoundError(f"Folder '{folder_id}' was not found")
        updated = await asyncio.to_thread(
            self._store.delete_folder, dataset_id, folder_id, self._clock.now_iso()
        )
        return updated if updated is not None else dataset

    async def upload_media(
        self, dataset_id: str, folder_id: str, uploads: Sequence[UploadItem]
    ) -> Dataset:
        if not uploads:
            raise UnsupportedUploadError(
                "Choose at least one image, video or .txt caption file.", "files"
            )
        directory = await self.get_dataset(dataset_id)
        if not any(folder.id == folder_id for folder in directory.folders):
            raise NotFoundError(f"Folder '{folder_id}' was not found")
        files: list[tuple[str, BinaryStream]] = [
            (upload.filename, upload.stream) for upload in uploads
        ]
        # The upload streams are binary and belong to the request; run them in a thread so
        # large files do not block the event loop while they are copied.
        updated = await asyncio.to_thread(
            self._store.save_uploads,
            dataset_id,
            folder_id,
            files,
            max_bytes=self._max_upload_bytes,
            updated_at=self._clock.now_iso(),
        )
        return updated if updated is not None else directory

    async def set_caption(
        self, dataset_id: str, folder_id: str, media_name: str, payload: CaptionInput
    ) -> Dataset:
        if len(payload.caption) > _MAX_CAPTION_LENGTH:
            raise DomainValidationError(
                f"Caption must be at most {_MAX_CAPTION_LENGTH} characters.", "caption"
            )
        updated = await asyncio.to_thread(
            self._store.set_caption,
            dataset_id,
            folder_id,
            media_name,
            payload.caption,
            updated_at=self._clock.now_iso(),
        )
        return updated

    async def delete_media(self, dataset_id: str, folder_id: str, media_name: str) -> Dataset:
        updated = await asyncio.to_thread(
            self._store.delete_media,
            dataset_id,
            folder_id,
            media_name,
            updated_at=self._clock.now_iso(),
        )
        return updated

    async def dataset_toml(self, dataset_id: str) -> str:
        dataset = await self.get_dataset(dataset_id)
        return self._renderer.render(dataset)

    async def media_path(self, dataset_id: str, folder_id: str, media_name: str) -> Path:
        return await asyncio.to_thread(
            self._store.media_file_path, dataset_id, folder_id, media_name
        )

    def _ensure_unique_name(
        self, name: str, existing: list[Dataset], exclude_id: str | None = None
    ) -> None:
        folded = name.casefold()
        for dataset in existing:
            if dataset.id != exclude_id and dataset.name.casefold() == folded:
                raise DomainValidationError(
                    f"A dataset named '{name}' already exists. Choose another name.", "name"
                )

    def _ensure_unique_folder_name(
        self, name: str, dataset: Dataset, exclude_id: str | None
    ) -> None:
        folded = name.casefold()
        for folder in dataset.folders:
            if folder.id != exclude_id and folder.name.casefold() == folded:
                raise DomainValidationError(
                    f"This dataset already has a folder named '{name}'.", "name"
                )

    def _validate_folder(self, payload: FolderInput) -> tuple[str, int]:
        name = validate_display_name(payload.name, field="name", max_length=60)
        if payload.num_repeats < 1 or payload.num_repeats > 1000:
            raise DomainValidationError("Repeats must be between 1 and 1000.", "num_repeats")
        return name, payload.num_repeats

    def _validate_description(self, description: str) -> str:
        text = description.strip()
        if len(text) > _MAX_DESCRIPTION_LENGTH:
            raise DomainValidationError(
                f"Description must be at most {_MAX_DESCRIPTION_LENGTH} characters.",
                "description",
            )
        if any(ord(character) < 32 and character not in {"\n", "\t"} for character in text):
            raise DomainValidationError("Description contains control characters.", "description")
        return text

    def _validate_options(self, options: DatasetOptionsInput) -> DatasetOptions:
        if not options.resolutions:
            raise DomainValidationError("Add at least one resolution bucket.", "resolutions")
        if len(options.resolutions) > 32:
            raise DomainValidationError("Use at most 32 resolution buckets.", "resolutions")
        for resolution in options.resolutions:
            if resolution < 64 or resolution > 8192:
                raise DomainValidationError(
                    "Resolutions must be side lengths between 64 and 8192 px.", "resolutions"
                )
        if options.min_ar <= 0 or options.max_ar <= 0:
            raise DomainValidationError("Aspect ratio limits must be greater than zero.", "min_ar")
        if options.min_ar > options.max_ar:
            raise DomainValidationError(
                "Min aspect ratio cannot exceed max aspect ratio.", "min_ar"
            )
        if options.num_ar_buckets < 1 or options.num_ar_buckets > 64:
            raise DomainValidationError(
                "Aspect ratio buckets must be between 1 and 64.", "num_ar_buckets"
            )
        if not options.frame_buckets:
            raise DomainValidationError("Add at least one frame bucket.", "frame_buckets")
        if len(options.frame_buckets) > 64:
            raise DomainValidationError("Use at most 64 frame buckets.", "frame_buckets")
        if options.frame_buckets[0] != 1:
            raise DomainValidationError(
                "Frame buckets must start with 1 so still images remain trainable.", "frame_buckets"
            )
        if any(
            current <= previous
            for previous, current in zip(
                options.frame_buckets, options.frame_buckets[1:], strict=False
            )
        ) or any(bucket < 1 or bucket > 1000 for bucket in options.frame_buckets):
            raise DomainValidationError(
                "Frame buckets must be unique, increasing numbers between 1 and 1000.",
                "frame_buckets",
            )
        if len(options.caption_prefix) > 200 or any(
            ord(character) < 32 and character not in {"\n", "\t"}
            for character in options.caption_prefix
        ):
            raise DomainValidationError(
                "Caption prefix must be at most 200 characters without control characters.",
                "caption_prefix",
            )
        if options.cache_shuffle_num < 0 or options.cache_shuffle_num > 100:
            raise DomainValidationError(
                "Caption shuffle count must be between 0 and 100.", "cache_shuffle_num"
            )
        if (
            not options.cache_shuffle_delimiter
            or len(options.cache_shuffle_delimiter) > 10
            or any(ord(character) < 32 for character in options.cache_shuffle_delimiter)
        ):
            raise DomainValidationError(
                "Shuffle delimiter must be 1-10 printable characters.", "cache_shuffle_delimiter"
            )
        return DatasetOptions(
            resolutions=list(options.resolutions),
            enable_ar_bucket=options.enable_ar_bucket,
            min_ar=float(options.min_ar),
            max_ar=float(options.max_ar),
            num_ar_buckets=options.num_ar_buckets,
            frame_buckets=list(options.frame_buckets),
            skip_empty_caption=options.skip_empty_caption,
            caption_prefix=options.caption_prefix,
            cache_shuffle_num=options.cache_shuffle_num,
            cache_shuffle_delimiter=options.cache_shuffle_delimiter,
            advanced_toml=self._validated_advanced_toml(options.advanced_toml),
        )

    def _validated_advanced_toml(self, text: str) -> str:
        if not text.strip():
            return ""
        self._renderer.validate_overrides(text)
        return text.strip()
