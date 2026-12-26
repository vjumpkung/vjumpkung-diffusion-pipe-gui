"""Clearly labelled demo trainer used only when DIFFUSION_PIPE_GUI_RUNTIME=demo.

It accepts the same high-level flags as a real DeepSpeed launch, reads the generated
diffusion-pipe TOML, prints step/epoch/loss lines, and writes visibly marked simulation
artifacts. It never creates model weights and never claims to have trained a model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel

STEPS_PER_EPOCH = 4


class SimulatedConfig(BaseModel):
    model_config = {"extra": "ignore"}

    output_dir: str
    dataset: str = ""
    epochs: int = 1
    max_steps: int | None = None
    save_every_n_epochs: int = 1
    adapter_mode: Literal["lora", "full"] = "lora"
    model_type: str = "unknown"
    learning_rate: float = 2e-5
    rank: int | None = None


class SimulationProgress(BaseModel):
    step: int = 0
    epoch: int = 0


class SimulationInputs(BaseModel):
    config: dict[str, Any]
    config_path: str
    resume: str | None
    cache_only: bool
    delay: float


class SimulationSummary(BaseModel):
    completed_epochs: int
    completed_step: int
    total_steps: int
    artifacts: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diffusion Pipe GUI demo trainer (simulation only)"
    )
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("train_script", nargs="?")
    parser.add_argument("--deepspeed", action="store_true")
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache_only", action="store_true")
    parser.add_argument("--regenerate_cache", action="store_true")
    parser.add_argument("--trust_cache", action="store_true")
    parser.add_argument("--resume_from_checkpoint", nargs="?", const="__latest__", default=None)
    parser.add_argument("--master_port", type=int, default=29500)
    return parser.parse_args()


def extract_config(raw: dict[str, Any]) -> SimulatedConfig:
    raw_model = raw.get("model")
    model: dict[str, Any] = cast(dict[str, Any], raw_model) if isinstance(raw_model, dict) else {}
    raw_adapter = raw.get("adapter")
    adapter: dict[str, Any] = (
        cast(dict[str, Any], raw_adapter) if isinstance(raw_adapter, dict) else {}
    )
    raw_optimizer = raw.get("optimizer")
    optimizer: dict[str, Any] = (
        cast(dict[str, Any], raw_optimizer) if isinstance(raw_optimizer, dict) else {}
    )
    rank = adapter.get("rank") if adapter else None
    lr = optimizer.get("lr", 2e-5)
    return SimulatedConfig(
        output_dir=str(raw.get("output_dir", "")),
        dataset=str(raw.get("dataset", "")),
        epochs=int(raw.get("epochs", 1)),
        max_steps=int(raw["max_steps"]) if raw.get("max_steps") is not None else None,
        save_every_n_epochs=int(raw.get("save_every_n_epochs", 1)),
        adapter_mode="lora" if adapter else "full",
        model_type=str(model.get("type", "unknown")),
        learning_rate=float(lr) if isinstance(lr, int | float) else 2e-5,
        rank=int(rank) if isinstance(rank, int) else None,
    )


def latest_run_dir(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    directories = sorted(item for item in output_dir.iterdir() if item.is_dir())
    return directories[-1] if directories else None


def fresh_run_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H-%M-%S")
    candidate = output_dir / stamp
    suffix = 2
    while candidate.exists():
        candidate = output_dir / f"{stamp}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def read_progress(run_dir: Path) -> SimulationProgress:
    path = run_dir / "sim_progress.json"
    if not path.is_file():
        return SimulationProgress()
    try:
        return SimulationProgress.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return SimulationProgress()


def write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, BaseModel):
        text = payload.model_dump_json(indent=2)
    else:
        text = json.dumps(payload, indent=2)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_artifact(run_dir: Path, relative: str, step: int, epoch: int) -> str:
    target = run_dir / relative
    write_json(
        target,
        {
            "simulation_only": True,
            "message": "This file is a demo placeholder, not trained model weights.",
            "step": step,
            "epoch": epoch,
            "created_at": datetime.now(UTC).isoformat(),
        },
    )
    return relative


def emit(line: str = "") -> None:
    print(line, flush=True)


def run_simulation(inputs: SimulationInputs) -> int:
    config = extract_config(inputs.config)
    output_dir = Path(config.output_dir)
    if inputs.resume == "__latest__":
        run_dir = latest_run_dir(output_dir)
        if run_dir is None:
            emit("ERROR: --resume_from_checkpoint requested but no run folder exists.")
            return 2
    elif inputs.resume:
        run_dir = output_dir / inputs.resume
        if not run_dir.is_dir():
            emit(f"ERROR: checkpoint folder '{inputs.resume}' does not exist in {output_dir}.")
            return 2
    else:
        run_dir = fresh_run_dir(output_dir)

    emit("[demo] Diffusion Pipe GUI simulation runtime.")
    emit("[demo] No GPU training is performed. Artifacts are marked SIMULATION ONLY.")
    emit(f"[demo] Model type: {config.model_type}; adapter: {config.adapter_mode}")
    if config.rank is not None:
        emit(f"[demo] LoRA rank: {config.rank}")
    emit(f"[demo] Run directory: {run_dir}")
    source_config = Path(inputs.config_path)
    if source_config.is_file():
        shutil.copyfile(source_config, run_dir / "train.toml")
        dataset_path = Path(config.dataset)
        if dataset_path.is_file():
            shutil.copyfile(dataset_path, run_dir / "dataset.toml")

    progress = read_progress(run_dir) if inputs.resume else SimulationProgress()
    total_steps = (
        config.max_steps
        if config.max_steps is not None
        else max(1, config.epochs * STEPS_PER_EPOCH)
    )
    if inputs.cache_only:
        cache_dir = run_dir / "cache"
        cache_dir.mkdir(exist_ok=True)
        emit("[demo] Caching latents and text embeddings (simulated)...")
        time.sleep(min(0.05, inputs.delay))
        write_json(
            cache_dir / "SIMULATION_ONLY.json",
            {"simulation_only": True, "note": "No real latent cache was produced."},
        )
        emit("[demo] Cache-only pass complete. No training steps were run.")
        return 0

    if inputs.resume and progress.step > 0:
        emit(
            f"Resuming simulated training from checkpoint. Resuming at epoch: {progress.epoch}, step: {progress.step}"
        )
    emit("Global batch size = simulated micro-batches")
    emit(f"Total simulated steps: {total_steps}")

    artifacts: list[str] = []
    start_step = progress.step + 1 if inputs.resume else 1
    loss_value = 0.0
    last_epoch = 0
    for step in range(start_step, total_steps + 1):
        elapsed_ratio = step / total_steps
        # Map the configured epoch count across the whole simulated schedule so a
        # max_steps-truncated run still reports coherent "epoch E of N" progress.
        epoch = min(config.epochs, max(1, math.ceil(elapsed_ratio * config.epochs)))
        last_epoch = epoch
        loss_value = max(
            0.06,
            1.22 * math.exp(-2.4 * elapsed_ratio) + 0.035 * math.sin(step * 0.85) + 0.025,
        )
        grad_norm = 0.9 + 0.25 * math.sin(step * 0.31) + 0.2 * (1 - elapsed_ratio)
        if step == 1 or step == total_steps or step % max(1, total_steps // 10) == 0:
            emit(
                f"[Step {step:04d}/{total_steps:04d}] epoch={epoch} loss={loss_value:.4f} "
                f"lr={config.learning_rate:.2e} grad_norm={grad_norm:.2f}"
            )
        time.sleep(inputs.delay)
        write_json(run_dir / "sim_progress.json", SimulationProgress(step=step, epoch=epoch))
        if step % STEPS_PER_EPOCH == 0 or step == total_steps:
            should_save = epoch % max(1, config.save_every_n_epochs) == 0 or step == total_steps
            if should_save:
                relative = f"epoch{epoch}/SIMULATION_ONLY_adapter.json"
                save_artifact(run_dir, relative, step, epoch)
                artifacts.append(relative)
                emit(f"Saving simulated model to directory epoch{epoch}")

    final_relative = f"final/SIMULATION_ONLY_step{total_steps}.json"
    save_artifact(
        run_dir,
        final_relative,
        total_steps,
        last_epoch or config.epochs,
    )
    artifacts.append(final_relative)
    checkpoint_relative = f"global_step{total_steps}/SIMULATION_ONLY_checkpoint.json"
    save_artifact(run_dir, checkpoint_relative, total_steps, config.epochs)
    artifacts.append(checkpoint_relative)
    summary = SimulationSummary(
        completed_epochs=last_epoch or config.epochs,
        completed_step=total_steps,
        total_steps=total_steps,
        artifacts=artifacts,
    )
    write_json(run_dir / "SIMULATION_ONLY_summary.json", summary)
    write_json(
        run_dir / "sim_progress.json",
        SimulationProgress(step=total_steps, epoch=last_epoch or config.epochs),
    )
    emit("Saving simulated checkpoint. No model weights were written.")
    emit("TRAINING COMPLETE!")
    return 0


def main(argv: list[str] | None = None) -> int:
    _ = argv
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_file():
        emit(f"ERROR: config file not found: {config_path}")
        return 2
    with config_path.open("rb") as handle:
        raw: dict[str, Any] = tomllib.load(handle)
    try:
        delay = float(os.environ.get("DIFFUSION_PIPE_GUI_DEMO_STEP_DELAY", "0.12"))
    except ValueError:
        delay = 0.12
    inputs = SimulationInputs(
        config=raw,
        config_path=str(config_path),
        resume=cast(str | None, args.resume_from_checkpoint),
        cache_only=bool(args.cache_only),
        delay=max(0.0, min(5.0, delay)),
    )
    return run_simulation(inputs)


if __name__ == "__main__":
    sys.exit(main())
