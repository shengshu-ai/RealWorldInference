"""Optional EMA for policy waypoints before interpolation."""

from __future__ import annotations

from typing import Any

from utils import filter as filter_utils


class SourceFilters:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        quat_segments: list[tuple[int, int]],
        ignore_indices: list[int],
    ):
        self.enabled = bool(config.get("enabled", True))
        self.apply_to = str(config.get("apply_to", "rollout")).strip().lower()
        self.filter_type = str(config.get("type", "ema")).strip().lower()
        if self.apply_to != "rollout" or self.filter_type != "ema":
            raise ValueError("The direct executor supports rollout EMA only")
        alpha = config.get("alpha")
        self.alpha = float(0.7 if alpha is None else alpha)
        self.rollout = (
            filter_utils.QuaternionAwareEMAFilter(
                alpha=self.alpha, quat_segments=quat_segments, ignore_indices=ignore_indices,
            )
            if self.enabled else None
        )

    def reset(self) -> None:
        if self.rollout is not None:
            self.rollout.reset()
