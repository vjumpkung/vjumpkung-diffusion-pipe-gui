"""Filesystem-backed managed dataset store.

Metadata lives in one atomic JSON document. Media files are the source of truth for a
folder's contents: captions are read from sibling ``<stem>.txt`` files when a dataset is
hydrated. All uploads and writes use temporary files followed by ``os.replace``.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

from pydantic import Field

from ...domain.base import FrozenStrictModel, StrictModel
from ...domain.entities import (
    Dataset,
    DatasetFolder,
    DatasetOptions,
    MediaFile,
)
from ...domain.errors import (
    NotFoundError,
    UnsupportedUploadError,
    UploadTooLargeError,
)
from ...domain.errors import ValidationError as DomainValidationError
from ...domain.ports import BinaryStream
from ...domain.services.path_guard import safe_upload_name, validate_safe_id

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})
_CHUNK_SIZE = 1024 * 1024


def _name_key(value: str) -> str:
    """Case- and Unicode-normalisation-insensitive key for filename comparisons."""
    return unicodedata.normalize("NFC", value).casefold()


class _FolderRecord(FrozenStrictModel):
    id: str
    name: str
    num_repeats: int


class _DatasetRecord(FrozenStrictModel):
    id: str
    name: str
    description: str
    options: DatasetOptions
    folders: list[_FolderRecord]
    created_at: str
    updated_at: str

    def to_dataset_metadata(self) -> Dataset:
        # Media and absolute paths are filled by ``LocalDatasetStore._hydrate``.
        return Dataset(
            id=self.id,
            name=self.name,
            description=self.description,
            options=self.options.model_copy(deep=True),
            folders=[
                DatasetFolder(
                    id=folder.id,
                    name=folder.name,
                    num_repeats=folder.num_repeats,
                    path="",
                    media=[],
                )
                for folder in self.folders
            ],
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class _DatasetDocument(StrictModel):
    schema_version: int = 1
    datasets: list[_DatasetRecord] = Field(default_factory=list)


class LocalDatasetStore:
    """Implements ``DatasetStore`` against ``<workspace>/datasets/library`` and a JSON index."""

    def __init__(self, workspace_root: Path, metadata_path: Path) -> None:
        self._workspace_root: Path = workspace_root.expanduser().resolve()
        self._library_root: Path = self._workspace_root / "datasets" / "library"
        self._metadata_path: Path = metadata_path
        self._lock: threading.RLock = threading.RLock()
        self._library_root.mkdir(parents=True, exist_ok=True)
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ public API
    def list_all(self) -> list[Dataset]:
        with self._lock:
            records = self._load_records()
            datasets = [self._hydrate(record) for record in records]
            return sorted(datasets, key=lambda item: item.updated_at, reverse=True)

    def get(self, dataset_id: str) -> Dataset | None:
        with self._lock:
            record = self._find_record(self._load_records(), dataset_id)
            return self._hydrate(record) if record is not None else None

    def add(self, dataset: Dataset) -> None:
        validate_safe_id(dataset.id, field="id")
        with self._lock:
            records = self._load_records()
            if self._find_record(records, dataset.id) is not None:
                raise DomainValidationError("A dataset with this id already exists", "id")
            dataset_dir = self._dataset_dir(dataset.id)
            dataset_dir.mkdir(parents=True, exist_ok=True)
            for folder in dataset.folders:
                validate_safe_id(folder.id, field="folder_id")
                self._folder_dir(dataset.id, folder.id).mkdir(parents=True, exist_ok=True)
            records.append(self._to_record(dataset))
            self._save_records(records)

    def update(
        self,
        dataset_id: str,
        *,
        name: str,
        description: str,
        options: DatasetOptions,
        updated_at: str,
    ) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            updated = record.model_copy(
                update={
                    "name": name,
                    "description": description,
                    "options": options.model_copy(deep=True),
                    "updated_at": updated_at,
                }
            )
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def delete(self, dataset_id: str) -> bool:
        with self._lock:
            records = self._load_records()
            index, record = self._find_indexed(records, dataset_id)
            if index is None or record is None:
                return False
            records.pop(index)
            self._save_records(records)
            shutil.rmtree(self._dataset_dir(dataset_id), ignore_errors=True)
            return True

    def add_folder(
        self, dataset_id: str, folder_id: str, name: str, num_repeats: int, updated_at: str
    ) -> Dataset:
        validate_safe_id(folder_id, field="folder_id")
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            if any(folder.id == folder_id for folder in record.folders):
                raise DomainValidationError("A folder with this id already exists", "folder_id")
            self._folder_dir(dataset_id, folder_id).mkdir(parents=True, exist_ok=True)
            folders = [
                *record.folders,
                _FolderRecord(id=folder_id, name=name, num_repeats=num_repeats),
            ]
            updated = record.model_copy(update={"folders": folders, "updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def update_folder(
        self,
        dataset_id: str,
        folder_id: str,
        *,
        name: str,
        num_repeats: int,
        updated_at: str,
    ) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            folder_index = self._folder_index(record, folder_id)
            folders = list(record.folders)
            folders[folder_index] = _FolderRecord(id=folder_id, name=name, num_repeats=num_repeats)
            updated = record.model_copy(update={"folders": folders, "updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def delete_folder(self, dataset_id: str, folder_id: str, updated_at: str) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            folder_index = self._folder_index(record, folder_id)
            if len(record.folders) <= 1:
                raise DomainValidationError(
                    "A dataset needs at least one folder. Add another folder first.", "folder_id"
                )
            folders = list(record.folders)
            folders.pop(folder_index)
            updated = record.model_copy(update={"folders": folders, "updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            shutil.rmtree(self._folder_dir(dataset_id, folder_id), ignore_errors=True)
            return self._hydrate(updated)

    def save_uploads(
        self,
        dataset_id: str,
        folder_id: str,
        files: Sequence[tuple[str, BinaryStream]],
        *,
        max_bytes: int,
        updated_at: str,
    ) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            folder = record.folders[self._folder_index(record, folder_id)]
            folder_dir = self._folder_dir(dataset_id, folder_id)
            folder_dir.mkdir(parents=True, exist_ok=True)

            existing_media = self._existing_media_names(folder_dir)
            canonical_stems: dict[str, str] = {}
            for on_disk_name in existing_media.values():
                stem = Path(on_disk_name).stem
                canonical_stems.setdefault(_name_key(stem), stem)

            media_uploads: dict[str, BinaryStream] = {}
            media_keys: set[str] = set()
            caption_uploads: dict[str, BinaryStream] = {}
            for raw_name, stream in files:
                base_name = (raw_name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
                extension = Path(base_name).suffix.lower()
                is_caption = extension == ".txt"
                supported_media = extension in IMAGE_EXTENSIONS or extension in VIDEO_EXTENSIONS
                if not is_caption and not supported_media:
                    # Unsupported files (notes, archives, dotfiles such as .DS_Store) are
                    # intentionally ignored so whole-folder uploads work.
                    continue
                try:
                    name = safe_upload_name(raw_name)
                except DomainValidationError:
                    # Names the workspace cannot store safely are skipped as well; the
                    # request fails below when nothing usable is left.
                    continue
                if is_caption:
                    stem = Path(name).stem
                    key = _name_key(stem)
                    if key in caption_uploads:
                        raise DomainValidationError(
                            f"Duplicate caption filename for '{stem}' in this upload.", "files"
                        )
                    caption_uploads[key] = stream
                    continue
                key = _name_key(name)
                existing_name = existing_media.get(key)
                if existing_name is not None and existing_name != name:
                    raise DomainValidationError(
                        f"A media file named '{existing_name}' already exists in this folder. "
                        f"Upload it as '{existing_name}' or choose a different name.",
                        "files",
                    )
                if key in media_keys:
                    raise DomainValidationError(
                        f"Duplicate media filename '{name}' in this upload.", "files"
                    )
                media_keys.add(key)
                media_uploads[name] = stream

            for name in media_uploads:
                stem = Path(name).stem
                canonical_stems.setdefault(_name_key(stem), stem)
            captions_to_write: dict[str, BinaryStream] = {}
            for key, stream in caption_uploads.items():
                matched_stem = canonical_stems.get(key)
                if matched_stem is not None:
                    captions_to_write[f"{matched_stem}.txt"] = stream

            if not media_uploads and not captions_to_write:
                if caption_uploads:
                    raise UnsupportedUploadError(
                        "No supported images or videos were included in the upload and no "
                        "caption matched existing media in this folder.",
                        "files",
                    )
                raise UnsupportedUploadError(
                    "No supported images or videos were included in the upload.", "files"
                )

            media_temps: dict[str, Path] = {}
            caption_temps: dict[str, Path] = {}
            try:
                for name, stream in media_uploads.items():
                    temporary = folder_dir / f".upload-{uuid4().hex}.tmp"
                    media_temps[name] = temporary
                    self._copy_upload(stream, temporary, max_bytes, name)
                for name, stream in captions_to_write.items():
                    temporary = folder_dir / f".upload-{uuid4().hex}.tmp"
                    caption_temps[name] = temporary
                    self._copy_upload(stream, temporary, max_bytes, name)
                for name, temporary in media_temps.items():
                    os.replace(temporary, folder_dir / name)
                for name, temporary in caption_temps.items():
                    os.replace(temporary, folder_dir / name)
            except BaseException:
                for temporary in (*media_temps.values(), *caption_temps.values()):
                    temporary.unlink(missing_ok=True)
                raise

            folders = list(record.folders)
            folders[self._folder_index(record, folder_id)] = folder
            updated = record.model_copy(update={"folders": folders, "updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def set_caption(
        self,
        dataset_id: str,
        folder_id: str,
        media_name: str,
        caption: str,
        *,
        updated_at: str,
    ) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            self._folder_index(record, folder_id)
            name = self._checked_media_name(media_name)
            folder_dir = self._folder_dir(dataset_id, folder_id)
            media_path = folder_dir / name
            if not media_path.is_file():
                raise NotFoundError(f"Media file '{name}' was not found")
            caption_path = folder_dir / f"{Path(name).stem}.txt"
            temporary = folder_dir / f".caption-{uuid4().hex}.tmp"
            temporary.write_text(caption, encoding="utf-8")
            os.replace(temporary, caption_path)
            updated = record.model_copy(update={"updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def delete_media(
        self, dataset_id: str, folder_id: str, media_name: str, *, updated_at: str
    ) -> Dataset:
        with self._lock:
            records = self._load_records()
            index, record = self._require_record(records, dataset_id)
            self._folder_index(record, folder_id)
            name = self._checked_media_name(media_name)
            folder_dir = self._folder_dir(dataset_id, folder_id)
            media_path = folder_dir / name
            if not media_path.is_file():
                raise NotFoundError(f"Media file '{name}' was not found")
            media_path.unlink()
            caption_path = folder_dir / f"{Path(name).stem}.txt"
            if caption_path.is_file() and not self._other_media_with_stem_exists(folder_dir, name):
                caption_path.unlink()
            updated = record.model_copy(update={"updated_at": updated_at})
            records[index] = updated
            self._save_records(records)
            return self._hydrate(updated)

    def media_file_path(self, dataset_id: str, folder_id: str, media_name: str) -> Path:
        with self._lock:
            record = self._find_record(self._load_records(), dataset_id)
            if record is None:
                raise NotFoundError(f"Dataset '{dataset_id}' was not found")
            self._folder_index(record, folder_id)
            try:
                name = self._checked_media_name(media_name)
            except DomainValidationError as error:
                raise NotFoundError("Media file was not found") from error
            path = self._folder_dir(dataset_id, folder_id) / name
            if not path.is_file():
                raise NotFoundError(f"Media file '{name}' was not found")
            return path

    # ------------------------------------------------------------------ internals
    def _dataset_dir(self, dataset_id: str) -> Path:
        validate_safe_id(dataset_id, field="id")
        return self._library_root / dataset_id

    def _folder_dir(self, dataset_id: str, folder_id: str) -> Path:
        return self._dataset_dir(dataset_id) / validate_safe_id(folder_id, field="folder_id")

    def _load_records(self) -> list[_DatasetRecord]:
        if not self._metadata_path.is_file():
            return []
        try:
            raw = cast(object, json.loads(self._metadata_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Could not read dataset store: {error}") from error
        if not isinstance(raw, dict):
            raise RuntimeError("Dataset store has an unexpected format")
        document = _DatasetDocument.model_validate(cast(dict[str, Any], raw))
        return list(document.datasets)

    def _save_records(self, records: list[_DatasetRecord]) -> None:
        document = _DatasetDocument(schema_version=1, datasets=records)
        temporary = self._metadata_path.with_name(self._metadata_path.name + ".tmp")
        temporary.write_text(
            json.dumps(document.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self._metadata_path)

    def _to_record(self, dataset: Dataset) -> _DatasetRecord:
        return _DatasetRecord(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            options=dataset.options.model_copy(deep=True),
            folders=[
                _FolderRecord(id=folder.id, name=folder.name, num_repeats=folder.num_repeats)
                for folder in dataset.folders
            ],
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
        )

    def _hydrate(self, record: _DatasetRecord) -> Dataset:
        folders: list[DatasetFolder] = []
        for folder in record.folders:
            folder_dir = self._folder_dir(record.id, folder.id)
            media = self._scan_folder(folder_dir)
            folders.append(
                DatasetFolder(
                    id=folder.id,
                    name=folder.name,
                    num_repeats=folder.num_repeats,
                    path=str(folder_dir),
                    media=media,
                )
            )
        return Dataset(
            id=record.id,
            name=record.name,
            description=record.description,
            options=record.options.model_copy(deep=True),
            folders=folders,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    def _scan_folder(self, folder_dir: Path) -> list[MediaFile]:
        if not folder_dir.is_dir():
            return []
        media: list[MediaFile] = []
        for child in sorted(folder_dir.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_file() or child.name.startswith("."):
                continue
            kind = self._media_kind(child.suffix.lower())
            if kind is None:
                continue
            caption_path = folder_dir / f"{child.stem}.txt"
            has_caption = caption_path.is_file()
            caption: str | None = None
            if has_caption:
                try:
                    caption = caption_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    caption = ""
            media.append(
                MediaFile(
                    media_name=child.name,
                    stem=child.stem,
                    kind=kind,
                    size=child.stat().st_size,
                    caption=caption,
                    has_caption=has_caption,
                )
            )
        return media

    def _media_kind(self, extension: str) -> Literal["image", "video"] | None:
        if extension in IMAGE_EXTENSIONS:
            return "image"
        if extension in VIDEO_EXTENSIONS:
            return "video"
        return None

    def _existing_media_names(self, folder_dir: Path) -> dict[str, str]:
        if not folder_dir.is_dir():
            return {}
        names: dict[str, str] = {}
        for child in folder_dir.iterdir():
            if child.is_file() and self._media_kind(child.suffix.lower()) is not None:
                names.setdefault(_name_key(child.name), child.name)
        return names

    def _other_media_with_stem_exists(self, folder_dir: Path, removed_name: str) -> bool:
        removed_stem = Path(removed_name).stem
        return any(
            child.name != removed_name
            and child.is_file()
            and child.stem == removed_stem
            and self._media_kind(child.suffix.lower()) is not None
            for child in folder_dir.iterdir()
        )

    def _copy_upload(
        self, stream: BinaryStream, target: Path, max_bytes: int, display_name: str
    ) -> None:
        written = 0
        with target.open("wb") as output:
            while True:
                chunk = stream.read(_CHUNK_SIZE)
                if not chunk:
                    break
                if not isinstance(chunk, bytes):
                    raise TypeError("Upload streams must be binary")
                written += len(chunk)
                if written > max_bytes:
                    output.close()
                    target.unlink(missing_ok=True)
                    raise UploadTooLargeError(display_name, max_bytes)
                output.write(chunk)

    def _checked_media_name(self, raw: str) -> str:
        if "/" in raw or "\\" in raw:
            raise DomainValidationError("Invalid media filename", "media_name")
        name = safe_upload_name(raw)
        if name != raw:
            raise DomainValidationError("Invalid media filename", "media_name")
        return name

    def _find_record(self, records: list[_DatasetRecord], dataset_id: str) -> _DatasetRecord | None:
        index, record = self._find_indexed(records, dataset_id)
        return record if index is not None else None

    def _find_indexed(
        self, records: list[_DatasetRecord], dataset_id: str
    ) -> tuple[int | None, _DatasetRecord | None]:
        for index, record in enumerate(records):
            if record.id == dataset_id:
                return index, record
        return None, None

    def _require_record(
        self, records: list[_DatasetRecord], dataset_id: str
    ) -> tuple[int, _DatasetRecord]:
        index, record = self._find_indexed(records, dataset_id)
        if index is None or record is None:
            raise NotFoundError(f"Dataset '{dataset_id}' was not found")
        return index, record

    def _folder_index(self, record: _DatasetRecord, folder_id: str) -> int:
        for index, folder in enumerate(record.folders):
            if folder.id == folder_id:
                return index
        raise NotFoundError(f"Folder '{folder_id}' was not found")
