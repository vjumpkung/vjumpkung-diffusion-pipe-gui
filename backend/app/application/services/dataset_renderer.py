"""Renders a managed dataset entity to the upstream diffusion-pipe dataset TOML shape."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from ...domain.entities import Dataset
from ...domain.errors import ValidationError as DomainValidationError
from ...domain.ports import TomlCodec


class DatasetTomlRenderer:
    def __init__(self, codec: TomlCodec) -> None:
        self._codec: TomlCodec = codec

    def render(self, dataset: Dataset) -> str:
        options = dataset.options
        document: dict[str, Any] = {
            "resolutions": list(options.resolutions),
            "enable_ar_bucket": options.enable_ar_bucket,
            "min_ar": options.min_ar,
            "max_ar": options.max_ar,
            "num_ar_buckets": options.num_ar_buckets,
            "frame_buckets": list(options.frame_buckets),
            "skip_empty_caption": options.skip_empty_caption,
        }
        if options.caption_prefix:
            document["caption_prefix"] = options.caption_prefix
        if options.cache_shuffle_num > 0:
            document["cache_shuffle_num"] = options.cache_shuffle_num
            document["cache_shuffle_delimiter"] = options.cache_shuffle_delimiter
        document["directory"] = [
            {"path": folder.path, "num_repeats": folder.num_repeats} for folder in dataset.folders
        ]
        if options.advanced_toml.strip():
            document = _deep_merge(document, self.validate_overrides(options.advanced_toml))
        return self._codec.dumps(document)

    def validate_overrides(self, text: str) -> dict[str, Any]:
        """Parse top-level dataset overrides while protecting managed directories."""
        try:
            parsed = self._codec.loads(text)
        except Exception as error:
            raise DomainValidationError(
                f"Advanced dataset overrides are not valid TOML: {str(error)[:220]}",
                "advanced_toml",
            ) from error
        for key, value in parsed.items():
            folded = str(key).lower()
            if (
                "directory" in folded
                or "path" in folded
                or folded == "dir"
                or folded.endswith("_dir")
                or "_dir_" in folded
            ):
                raise DomainValidationError(
                    f"Advanced dataset overrides cannot change '{key}'. Managed folders and "
                    "paths are owned by the dataset editor.",
                    "advanced_toml",
                )
            if isinstance(value, dict) or (
                isinstance(value, list) and any(isinstance(item, dict) for item in value)
            ):
                raise DomainValidationError(
                    "Advanced dataset overrides accept top-level values only, such as "
                    "size_buckets or subsample_ratio; nested tables and arrays of tables "
                    "are not supported.",
                    "advanced_toml",
                )
        return parsed


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(cast(dict[str, Any], merged[key]), value)
        else:
            merged[key] = deepcopy(value)
    return merged
