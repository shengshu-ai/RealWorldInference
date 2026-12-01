#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filters for recorded trajectories and streaming action samples."""

import numpy as np
import scipy.signal as signal
from typing import Optional, Union, List, Tuple

from utils.interpolation import slerp

class LowPassFilter:
    """Butterworth low-pass filter for smoothing actions and suppressing high-frequency noise.

    Use filter_trajectory for zero-phase filtering of recorded data or update
    for one sample at a time in a control loop.
    """

    def __init__(self, cutoff_freq: float, sampling_rate: float, order: int = 2, ignore_indices: Optional[List[int]] = None):
        """Configure the Butterworth filter.

        Args:
            cutoff_freq: Cutoff in Hz, typically 10% to 20% of the sampling rate.
            sampling_rate: Rate at which samples are published, in Hz.
            order: Filter order (default 2). Higher orders give a steeper roll-off
                and a longer delay.
            ignore_indices: Channel indices to pass through, such as [6, 13].
        """
        self.cutoff_freq = cutoff_freq
        self.sampling_rate = sampling_rate
        self.order = order
        self.ignore_indices = ignore_indices

        # Normalize the cutoff by the Nyquist frequency.
        nyquist = 0.5 * sampling_rate
        normal_cutoff = cutoff_freq / nyquist

        # Keep the cutoff below Nyquist.
        if normal_cutoff >= 1:
            normal_cutoff = 0.99

        # Use second-order sections for numerical stability.
        self.sos = signal.butter(order, normal_cutoff, btype='low', analog=False, output='sos')

        # Delay state for streaming updates.
        self._zi: Optional[np.ndarray] = None

    def filter_trajectory(self, trajectory: np.ndarray) -> np.ndarray:
        """Apply zero-phase filtering to a recorded trajectory.

        Forward and backward passes filter each channel along the time axis.

        Args:
            trajectory: Array of shape (N, D) or (N,), where N is the number of
                samples and D is the number of action channels.

        Returns:
            A filtered array with the same shape as the input.
        """
        trajectory = np.array(trajectory)

        # Handle empty input.
        if trajectory.size == 0:
            return trajectory

        # Handle a single-channel trajectory.
        if trajectory.ndim == 1:
            return signal.sosfiltfilt(self.sos, trajectory)

        # Filter each channel independently along the time axis (axis 0).
        filtered = signal.sosfiltfilt(self.sos, trajectory, axis=0)

        # Restore the original values for channels excluded from filtering.
        if self.ignore_indices is not None and trajectory.ndim > 1:
            # Use indices within the channel count.
            valid_indices = [i for i in self.ignore_indices if i < trajectory.shape[1]]
            if valid_indices:
                filtered[:, valid_indices] = trajectory[:, valid_indices]

        return filtered

    def update(self, current_value: np.ndarray) -> np.ndarray:
        """Filter one observation or command in a real-time control loop.

        Causal filtering introduces a phase delay.

        Args:
            current_value: Scalar or (D,) array containing the current action.

        Returns:
            The filtered sample with the same shape as the input.
        """
        current_value = np.array(current_value)

        # Select the channels to filter.
        filter_mask = None
        if self.ignore_indices is not None and current_value.ndim > 0:
            filter_mask = np.ones(current_value.shape[0], dtype=bool)
            valid_indices = [i for i in self.ignore_indices if i < current_value.shape[0]]
            filter_mask[valid_indices] = False

            # All channels pass through.
            if not np.any(filter_mask):
                return current_value

            # Extract the channels selected for filtering.
            value_to_filter = current_value[filter_mask]
        else:
            value_to_filter = current_value

        # Initialize the filter state on the first sample.
        if self._zi is None:
            # Start at the steady state for the current sample to suppress startup transients.
            zi_template = signal.sosfilt_zi(self.sos) # shape (n_sections, 2)

            if value_to_filter.ndim == 0:
                self._zi = zi_template * value_to_filter
            else:
                # Expand the delay state to cover each filtered channel.
                # zi shape: (n_sections, 2, D_filtered)
                self._zi = zi_template[:, :, np.newaxis] * value_to_filter[np.newaxis, np.newaxis, :]

        # Filter one sample.
        if value_to_filter.ndim == 0:
            filtered_val, self._zi = signal.sosfilt(self.sos, [value_to_filter], zi=self._zi)
            filtered_val = filtered_val[0]
        else:
            # sosfilt expects (samples, channels).
            # Add a sample axis for this single update.
            filtered_val, self._zi = signal.sosfilt(self.sos, value_to_filter[np.newaxis, :], zi=self._zi, axis=0)
            filtered_val = filtered_val[0]

        # Merge filtered channels with the original passthrough values.
        if filter_mask is not None:
            result = current_value.copy()
            result[filter_mask] = filtered_val
            return result
        else:
            return filtered_val


    def reset(self):
        """Clear the streaming filter state before starting a new trajectory or task."""
        self._zi = None

class EMAFilter:
    """Exponential moving average (EMA) for action sequences and streaming signals.

    An EMA requires less computation than a Butterworth filter and has a
    more gradual frequency roll-off.
    """

    def __init__(self, cutoff_freq: float, sampling_rate: float, alpha: Optional[float] = None, ignore_indices: Optional[List[int]] = None):
        """Configure the exponential moving average.

        Args:
            cutoff_freq: Cutoff frequency in Hz used to derive alpha.
            sampling_rate: Sampling rate in Hz.
            alpha: Optional smoothing factor (0 < alpha <= 1). An explicit alpha
                overrides cutoff_freq. Smaller values produce more smoothing and lag.
            ignore_indices: Channel indices to pass through.
        """
        self.sampling_rate = sampling_rate
        self.ignore_indices = ignore_indices

        if alpha is not None:
            self.alpha = alpha
        else:
            # Derive alpha from the cutoff frequency.
            # alpha = 2 * pi * fc / (fs + 2 * pi * fc)
            omega_c = 2 * np.pi * cutoff_freq
            self.alpha = omega_c / (sampling_rate + omega_c)

        # Clamp the smoothing factor to [0, 1].
        self.alpha = np.clip(self.alpha, 0.0, 1.0)

        # IIR coefficients for filtfilt (b, a)
        # y[n] = alpha * x[n] + (1 - alpha) * y[n-1]
        self.b = np.array([self.alpha])
        self.a = np.array([1, -(1 - self.alpha)])

        # Previous output for streaming updates.
        self._last_value: Optional[np.ndarray] = None

    def filter_trajectory(self, trajectory: np.ndarray) -> np.ndarray:
        """Apply zero-phase filtering to an entire trajectory.

        Args:
            trajectory: Action array of shape (N, D) or (N,).

        Returns:
            The filtered trajectory.
        """
        trajectory = np.array(trajectory)

        if trajectory.size == 0:
            return trajectory

        # Pass through sequences too short for forward-backward filtering.
        # filtfilt requires more than 3 * max(len(a), len(b)) samples (six here).
        if trajectory.shape[0] <= 6:
            return trajectory

        try:
            # Select the channels to filter.
            if self.ignore_indices is not None and trajectory.ndim > 1:
                # Copy the input to preserve passthrough channels.
                result = trajectory.copy()

                # Get the indices of the channels to smooth.
                filter_indices = [i for i in range(trajectory.shape[1]) if i not in self.ignore_indices]

                if not filter_indices:
                    return result

                # Filter only the selected columns.
                filtered_cols = signal.filtfilt(self.b, self.a, trajectory[:, filter_indices], axis=0)
                result[:, filter_indices] = filtered_cols
                return result
            else:
                # Filter forward and backward for zero phase.
                if trajectory.ndim == 1:
                    return signal.filtfilt(self.b, self.a, trajectory)

                # Axis 0 is the time axis.
                return signal.filtfilt(self.b, self.a, trajectory, axis=0)
        except Exception:
            return trajectory

    def update(self, current_value: np.ndarray) -> np.ndarray:
        """Update the moving average with one action sample and return the filtered value."""
        current_value = np.array(current_value)

        if self._last_value is None:
            self._last_value = current_value
            return current_value

        # EMA update for one sample.
        # self._last_value = self.alpha * current_value + (1 - self.alpha) * self._last_value

        if self.ignore_indices is not None and current_value.ndim > 0:
            # Build a mask for the channels to smooth.
            update_mask = np.ones(current_value.shape[0], dtype=bool)
            valid_indices = [i for i in self.ignore_indices if i < current_value.shape[0]]
            update_mask[valid_indices] = False

            # Update the selected channels using the equivalent incremental form.
            # new_val = alpha * curr + (1-alpha) * last
            # => new_val = last + alpha * (curr - last)

            # Compute the change from the previous output.
            delta = current_value - self._last_value

            # Apply the moving average to the selected channels.
            self._last_value[update_mask] += self.alpha * delta[update_mask]

            # Copy the current sample into each passthrough channel.
            self._last_value[~update_mask] = current_value[~update_mask]
        else:
            self._last_value = self.alpha * current_value + (1 - self.alpha) * self._last_value

        return self._last_value

    def reset(self):
        """Clear the stored moving average."""
        self._last_value = None


class QuaternionAwareEMAFilter:
    """
    Quaternion-aware EMA for single-step action filtering.

    - scalar dimensions (xyz / qpos): standard EMA
    - quaternion segments: SLERP(prev, current, alpha)
    - ignore_indices: passthrough dimensions, typically grippers
    """

    def __init__(
        self,
        cutoff_freq: float = 0.0,
        sampling_rate: float = 1.0,
        alpha: Optional[float] = 0.2,
        quat_segments: Optional[List[Tuple[int, int]]] = None,
        ignore_indices: Optional[List[int]] = None,
    ):
        self.sampling_rate = sampling_rate
        self.quat_segments = [tuple(seg) for seg in (quat_segments or [])]
        self.ignore_indices = ignore_indices or []

        if alpha is None:
            omega_c = 2 * np.pi * cutoff_freq
            self.alpha = omega_c / (sampling_rate + omega_c)
        else:
            self.alpha = float(alpha)
        self.alpha = float(np.clip(self.alpha, 0.0, 1.0))

        self._last_value: Optional[np.ndarray] = None

    def update(self, current_value: np.ndarray) -> np.ndarray:
        current = np.asarray(current_value, dtype=np.float64)

        if self._last_value is None or self._last_value.shape != current.shape:
            self._last_value = current.copy()
            return current.copy()

        if current.ndim == 0:
            self._last_value = self.alpha * current + (1.0 - self.alpha) * self._last_value
            return self._last_value.copy()

        result = self._last_value + self.alpha * (current - self._last_value)

        if current.ndim == 1:
            for start, length in self.quat_segments:
                end = start + length
                if length == 4 and 0 <= start and end <= current.shape[0]:
                    result[start:end] = slerp(self._last_value[start:end], current[start:end], self.alpha)

            valid_ignore = [i for i in self.ignore_indices if 0 <= i < current.shape[0]]
            if valid_ignore:
                result[valid_ignore] = current[valid_ignore]

        self._last_value = result.copy()
        return result

    def reset(self):
        self._last_value = None
