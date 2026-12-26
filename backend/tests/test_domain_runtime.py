"""Pure domain policy, progress parser and runtime detection tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.application.services.log_parser import TrainingLogParser
from app.domain.entities import JobProgress
from app.domain.errors import PathEscapeError, ValidationError
from app.domain.presets import list_presets
from app.domain.services.path_guard import (
    resolve_in_workspace,
    safe_upload_name,
    validate_relative_folder,
)
from app.infrastructure.runtime.runtime import RuntimeDetectionService
from tests.support import make_settings


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "/etc/passwd",
        "C:\\Windows\\system32",
        "../outside",
        "runs/../outside",
        "runs/./same",
        "runs/con",
        "runs/NUL.txt",
        "runs/trailing.",
        "runs/bad?name",
        "runs/bad:name",
    ],
)
def test_relative_folder_rejects_escapes_and_unsafe_segments(value: str) -> None:
    with pytest.raises(ValidationError):
        validate_relative_folder(value)


def test_relative_folder_normalises_separators_and_resolves_only_inside(tmp_path: Path) -> None:
    assert validate_relative_folder(" training_runs\\my-run ") == "training_runs/my-run"
    resolved = resolve_in_workspace(tmp_path, "training_runs/my-run")
    assert resolved == (tmp_path / "training_runs" / "my-run").resolve()
    with pytest.raises(PathEscapeError):
        resolve_in_workspace(tmp_path, "../other")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("cat.png", "cat.png"),
        ("../../cat.png", "cat.png"),
        ("folder\\sub\\dog.jpg", "dog.jpg"),
        ("a b-c_d.webp", "a b-c_d.webp"),
    ],
)
def test_upload_names_are_reduced_to_safe_basenames(raw: str, expected: str) -> None:
    assert safe_upload_name(raw) == expected


@pytest.mark.parametrize("raw", ["", ".", "..", ".hidden.png", "bad?.png", "CON.txt", "x."])
def test_upload_names_reject_hidden_reserved_and_invalid_names(raw: str) -> None:
    with pytest.raises(ValidationError):
        safe_upload_name(raw)


def test_every_preset_placeholder_is_backed_by_a_defined_field() -> None:
    def collect(value: object) -> set[str]:
        if isinstance(value, str) and value.startswith("${"):
            return {value[2:].rstrip("?}")}
        if isinstance(value, dict):
            found: set[str] = set()
            for item in value.values():
                found |= collect(item)
            return found
        if isinstance(value, list):
            found = set()
            for item in value:
                found |= collect(item)
            return found
        return set()

    for preset in list_presets():
        field_keys = {field.key for field in preset.fields}
        placeholders = collect(preset.model_template)
        assert placeholders <= field_keys, (preset.id, placeholders - field_keys)
        for field in preset.fields:
            if field.kind == "select":
                assert field.options and field.default in field.options
            if field.kind == "number" and field.required:
                float(field.default or "")
        assert preset.optimizer_defaults.betas is not None
        assert len(preset.optimizer_defaults.betas) == 2


def test_log_parser_reads_ranked_deepspeed_and_demo_lines() -> None:
    parser = TrainingLogParser()
    progress = JobProgress(max_steps=100, total_epochs=5)
    assert parser.parse(
        "[Rank 0] step=12, skipped=0, lr=[2e-05], mom=[(0.9, 0.99)], loss=0.4321, grad_norm=1.2",
        progress,
    )
    assert progress.step == 12
    assert progress.loss == 0.4321
    assert parser.parse("Started new epoch: 2", progress) is True
    assert progress.epoch == 2
    assert parser.parse(
        "[Step 0034/0080] epoch=3 loss=0.123456 lr=2.00e-05 grad_norm=0.9", progress
    )
    assert (progress.step, progress.epoch, progress.loss) == (34, 3, 0.123456)
    assert parser.parse("no metrics on this line", progress) is False
    cleaned = parser.clean("\x1b[32mStep 0005/0010\x1b[0m\r  epoch=1  ")
    assert "\x1b" not in cleaned
    assert "Step 0005/0010" in cleaned
    assert parser.looks_like_error("RuntimeError: CUDA out of memory")
    assert not parser.looks_like_error("[Step 0001/0010] loss=1.0 grad_norm=1.0")


def _fake_linux_runtime(tmp_path: Path) -> tuple[Path, Path]:
    dp_dir = tmp_path / "diffusion-pipe"
    (dp_dir / ".venv" / "bin").mkdir(parents=True)
    (dp_dir / "train.py").write_text("print('unused')\n", encoding="utf-8")
    python = dp_dir / ".venv" / "bin" / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    (dp_dir / ".venv" / "bin" / "deepspeed").write_text("#!/bin/sh\n", encoding="utf-8")
    return dp_dir, python


def test_runtime_detection_requires_all_deepspeed_components_on_linux(tmp_path: Path) -> None:
    dp_dir, python = _fake_linux_runtime(tmp_path)
    settings = make_settings(tmp_path, runtime_mode="deepspeed", dp_dir=dp_dir, dp_python=python)
    inspector = RuntimeDetectionService(settings, platform_name="linux")
    info = inspector.inspect()
    assert info.mode == "deepspeed"
    assert info.ready is True, (info.problem, info.hint)
    assert info.train_script == str(dp_dir / "train.py")
    assert info.launcher == str(dp_dir / ".venv" / "bin" / "deepspeed")

    missing = RuntimeDetectionService(
        make_settings(tmp_path, runtime_mode="deepspeed", dp_dir=tmp_path / "missing"),
        platform_name="linux",
    ).inspect()
    assert missing.ready is False
    assert "not found" in (missing.problem or "").lower()
    assert missing.hint

    windows = RuntimeDetectionService(settings, platform_name="win32").inspect()
    assert windows.mode == "deepspeed"
    assert windows.ready is False
    assert "Linux" in (windows.problem or "")
    assert "WSL" in (windows.hint or "")

    demo = RuntimeDetectionService(make_settings(tmp_path), platform_name="win32").inspect()
    assert demo.mode == "demo"
    assert demo.ready is True
    assert demo.problem is None
    assert "simulation" in demo.description.lower()
