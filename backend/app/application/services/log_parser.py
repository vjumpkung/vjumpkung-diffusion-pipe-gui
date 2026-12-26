"""Parses DeepSpeed/diffusion-pipe console lines into typed progress updates."""

from __future__ import annotations

import math
import re

from ...domain.entities import JobProgress

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_STEP_ASSIGNMENT = re.compile(r"\b(?:global_)?step\s*[=:]\s*(\d+)", re.IGNORECASE)
_STEP_RATIO = re.compile(r"\bStep\s+(\d+)\s*(?:/|of)\s*\d+", re.IGNORECASE)
_EPOCH_ASSIGNMENT = re.compile(r"\bepoch\s*[=:]\s*(\d+)", re.IGNORECASE)
_EPOCH_STARTED = re.compile(r"Started new epoch:\s*(\d+)", re.IGNORECASE)
_LOSS = re.compile(r"\bloss\s*[=:]\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", re.IGNORECASE)
_ERROR_HINT = re.compile(
    r"\b(error|exception|traceback|out of memory|assertionerror|failed|nccl|killed)\b",
    re.IGNORECASE,
)


class TrainingLogParser:
    def clean(self, raw_line: str) -> str:
        """Strip terminal colour codes and fold carriage-return progress bars onto one line."""
        without_ansi = _ANSI.sub("", raw_line)
        return without_ansi.replace("\r", " ").rstrip()

    def parse(self, line: str, progress: JobProgress) -> bool:
        """Update ``progress`` in place and report whether a visible value changed."""
        changed = False
        step_match = _STEP_ASSIGNMENT.search(line) or _STEP_RATIO.search(line)
        if step_match:
            step = int(step_match.group(1))
            if progress.step != step:
                progress.step = step
                changed = True
        epoch_match = _EPOCH_ASSIGNMENT.search(line) or _EPOCH_STARTED.search(line)
        if epoch_match:
            epoch = int(epoch_match.group(1))
            if progress.epoch != epoch:
                progress.epoch = epoch
                changed = True
        loss_match = _LOSS.search(line)
        if loss_match:
            try:
                loss = float(loss_match.group(1))
            except ValueError:
                loss = math.nan
            if math.isfinite(loss) and progress.loss != loss:
                progress.loss = loss
                changed = True
        return changed

    def looks_like_error(self, line: str) -> bool:
        return bool(_ERROR_HINT.search(line))
