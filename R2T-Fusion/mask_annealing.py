"""Mask-mixing schedules for the GT-to-prediction annealing ablation.

The returned value is lambda_e in

    used_mask = (1 - lambda_e) * gt_mask + lambda_e * predicted_mask

Epochs are zero-based.  The named schedules deliberately match the values
reported in the ablation protocol so that experiment metadata is unambiguous.
"""

from __future__ import annotations

import math


SCHEDULES = (
    "pred-only",
    "hard-switch-4",
    "linear-4",
    "discrete-4",
    "linear-8",
    "cosine-8",
)


def canonical_schedule_name(name: str) -> str:
    normalized = name.strip().lower().replace("_", "-")
    aliases = {
        "pred": "pred-only",
        "predonly": "pred-only",
        "hard4": "hard-switch-4",
        "hard-switch": "hard-switch-4",
        "linear4": "linear-4",
        "discrete4": "discrete-4",
        "linear8": "linear-8",
        "cosine8": "cosine-8",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in SCHEDULES:
        valid = ", ".join(SCHEDULES)
        raise ValueError(f"Unknown mask schedule {name!r}. Choose one of: {valid}")
    return normalized


def mask_mix_ratio(schedule: str, epoch: int) -> float:
    """Return the predicted-mask mixing ratio for a zero-based epoch."""
    schedule = canonical_schedule_name(schedule)
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative, got {epoch}")

    if schedule == "pred-only":
        return 1.0
    if schedule == "hard-switch-4":
        return 0.0 if epoch < 4 else 1.0
    if schedule == "linear-4":
        return min(epoch / 4.0, 1.0)
    if schedule == "discrete-4":
        return (0.0, 0.2, 0.4, 0.7, 1.0)[min(epoch, 4)]
    if schedule == "linear-8":
        return min(epoch / 8.0, 1.0)
    if schedule == "cosine-8":
        progress = min(epoch / 8.0, 1.0)
        return 0.5 * (1.0 - math.cos(math.pi * progress))
    raise AssertionError(f"Unhandled schedule: {schedule}")


def schedule_values(schedule: str, epochs: int) -> list[float]:
    if epochs < 0:
        raise ValueError(f"epochs must be non-negative, got {epochs}")
    return [mask_mix_ratio(schedule, epoch) for epoch in range(epochs)]

