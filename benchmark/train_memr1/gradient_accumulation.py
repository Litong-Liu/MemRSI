#!/usr/bin/env python3
"""Small, testable helpers for episode-level gradient accumulation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def partial_window_rescale_factor(
    configured_window_size: int,
    observed_window_size: int,
) -> float:
    """Return the correction needed when a final accumulation window is short.

    Episode losses are divided by ``configured_window_size`` during backward.
    A window containing only ``observed_window_size`` successful episodes must
    therefore be multiplied by configured/observed before clipping and stepping
    to recover the mean gradient of the observed episodes.
    """
    if configured_window_size < 1:
        raise ValueError("configured_window_size must be positive")
    if observed_window_size < 1:
        raise ValueError("observed_window_size must be positive")
    if observed_window_size > configured_window_size:
        raise ValueError("observed_window_size cannot exceed configured_window_size")
    return configured_window_size / observed_window_size


def rescale_partial_window_gradients(
    parameters: Iterable[Any],
    configured_window_size: int,
    observed_window_size: int,
) -> tuple[float, int]:
    """Correct in-place gradients for a short accumulation window.

    Returns ``(factor, number_of_gradient_tensors_scaled)``. Full windows are a
    strict no-op, including no tensor multiplication, so historical behavior is
    byte-for-byte unchanged at the optimizer boundary.
    """
    factor = partial_window_rescale_factor(
        configured_window_size, observed_window_size
    )
    if factor == 1.0:
        return factor, 0
    scaled = 0
    for parameter in parameters:
        gradient = getattr(parameter, "grad", None)
        if gradient is not None:
            gradient.mul_(factor)
            scaled += 1
    return factor, scaled
