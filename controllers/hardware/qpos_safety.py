"""Reusable position-limit enforcement for robot qpos commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


# Skip clamp warnings when excess is within this fraction of the joint span.
LOG_RELATIVE_EXCESS = 0.01


@dataclass(frozen=True)
class JointLimitViolation:
    """One clamped qpos element."""

    frame: int | None
    index: int
    name: str
    value: float
    clamped_value: float
    lower: float
    upper: float
    excess: float
    is_large: bool

    @property
    def is_loggable(self) -> bool:
        span = self.upper - self.lower
        if span <= 1e-12:
            return self.excess > 0.0
        return self.excess / span > LOG_RELATIVE_EXCESS


@dataclass(frozen=True)
class QposClampResult:
    """Result returned by :class:`QposSafetyGuard`."""

    qpos: np.ndarray
    violations: tuple[JointLimitViolation, ...]

    @property
    def clipped(self) -> bool:
        return bool(self.violations)

    @property
    def has_large_violation(self) -> bool:
        return any(v.is_large for v in self.violations)


class QposSafetyGuard:
    """Clamp qpos commands using a strict, named joint layout."""

    def __init__(
        self,
        *,
        names: Sequence[str],
        lower: np.ndarray,
        upper: np.ndarray,
        large_excess: np.ndarray,
        warning_interval_s: float,
    ):
        self.names = tuple(names)
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.large_excess = np.asarray(large_excess, dtype=np.float64)
        self.warning_interval_s = float(warning_interval_s)
        self.dim = len(self.names)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        expected_dim: int,
    ) -> "QposSafetyGuard":
        """Build and validate a guard from ``qpos_limits`` YAML data."""

        joints = config.get("joints")
        if not isinstance(joints, list):
            raise ValueError("qpos_limits.joints must be a list")
        if len(joints) != expected_dim:
            raise ValueError(
                f"qpos_limits.joints has {len(joints)} entries; "
                f"expected {expected_dim}"
            )

        by_index: dict[int, Mapping[str, Any]] = {}
        seen_names: set[str] = set()
        for entry in joints:
            if not isinstance(entry, Mapping):
                raise ValueError("every qpos_limits.joints entry must be a mapping")
            try:
                index = int(entry["index"])
                name = str(entry["name"])
            except KeyError as exc:
                raise ValueError(
                    f"qpos limit entry is missing {exc.args[0]!r}"
                ) from exc
            if index in by_index:
                raise ValueError(f"duplicate qpos limit index {index}")
            if name in seen_names:
                raise ValueError(f"duplicate qpos limit name {name!r}")
            by_index[index] = entry
            seen_names.add(name)

        expected_indices = set(range(expected_dim))
        if set(by_index) != expected_indices:
            missing = sorted(expected_indices - set(by_index))
            extra = sorted(set(by_index) - expected_indices)
            raise ValueError(
                f"qpos limit indices must cover 0..{expected_dim - 1}; "
                f"missing={missing}, extra={extra}"
            )

        names: list[str] = []
        lower: list[float] = []
        upper: list[float] = []
        large_excess: list[float] = []
        for index in range(expected_dim):
            entry = by_index[index]
            name = str(entry["name"])
            try:
                lo = float(entry["lower"])
                hi = float(entry["upper"])
                threshold = float(entry["large_excess"])
            except KeyError as exc:
                raise ValueError(
                    f"qpos limit {name!r} is missing {exc.args[0]!r}"
                ) from exc
            values = np.asarray([lo, hi, threshold], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"qpos limit {name!r} contains non-finite values")
            if lo >= hi:
                raise ValueError(
                    f"qpos limit {name!r} must have lower < upper, "
                    f"got [{lo}, {hi}]"
                )
            if threshold < 0:
                raise ValueError(
                    f"qpos limit {name!r} large_excess must be >= 0"
                )
            names.append(name)
            lower.append(lo)
            upper.append(hi)
            large_excess.append(threshold)

        warning_interval_s = float(config.get("warning_interval_s", 2.0))
        if not np.isfinite(warning_interval_s) or warning_interval_s < 0:
            raise ValueError(
                "qpos_limits.warning_interval_s must be a finite value >= 0"
            )

        return cls(
            names=names,
            lower=np.asarray(lower),
            upper=np.asarray(upper),
            large_excess=np.asarray(large_excess),
            warning_interval_s=warning_interval_s,
        )

    def clamp(self, qpos: np.ndarray) -> QposClampResult:
        """Clamp a ``(D,)`` command or ``(N,D)`` command batch."""

        arr = np.asarray(qpos, dtype=np.float64)
        if arr.ndim not in (1, 2) or arr.shape[-1] != self.dim:
            raise ValueError(
                f"qpos must have shape ({self.dim},) or (N,{self.dim}), "
                f"got {arr.shape}"
            )
        return self._clamp_columns(arr, np.arange(self.dim, dtype=np.int64))

    def clamp_subset(
        self,
        values: np.ndarray,
        qpos_indices: Sequence[int],
    ) -> QposClampResult:
        """Clamp selected qpos dimensions in a compact vector or batch."""

        indices = np.asarray(qpos_indices, dtype=np.int64)
        if indices.ndim != 1 or len(set(indices.tolist())) != len(indices):
            raise ValueError("qpos_indices must be a 1-D sequence of unique indices")
        if np.any(indices < 0) or np.any(indices >= self.dim):
            raise ValueError(
                f"qpos_indices must be within [0, {self.dim}), got {indices.tolist()}"
            )
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim not in (1, 2) or arr.shape[-1] != len(indices):
            raise ValueError(
                f"subset values must have shape ({len(indices)},) or "
                f"(N,{len(indices)}), got {arr.shape}"
            )
        return self._clamp_columns(arr, indices)

    def _clamp_columns(
        self,
        values: np.ndarray,
        qpos_indices: np.ndarray,
    ) -> QposClampResult:
        if not np.all(np.isfinite(values)):
            raise ValueError("qpos command contains NaN or Inf")

        lower = self.lower[qpos_indices]
        upper = self.upper[qpos_indices]
        thresholds = self.large_excess[qpos_indices]
        clipped = np.clip(values, lower, upper)
        mask = clipped != values
        violations: list[JointLimitViolation] = []

        rows, columns = np.where(mask if values.ndim == 2 else mask[None, :])
        source = values if values.ndim == 2 else values[None, :]
        bounded = clipped if clipped.ndim == 2 else clipped[None, :]
        for frame, column in zip(rows.tolist(), columns.tolist()):
            qpos_index = int(qpos_indices[column])
            value = float(source[frame, column])
            clamped_value = float(bounded[frame, column])
            excess = abs(value - clamped_value)
            violations.append(
                JointLimitViolation(
                    frame=frame if values.ndim == 2 else None,
                    index=qpos_index,
                    name=self.names[qpos_index],
                    value=value,
                    clamped_value=clamped_value,
                    lower=float(self.lower[qpos_index]),
                    upper=float(self.upper[qpos_index]),
                    excess=excess,
                    is_large=excess > float(thresholds[column]),
                )
            )

        return QposClampResult(
            qpos=clipped,
            violations=tuple(violations),
        )
