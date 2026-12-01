#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interpolation utilities for robot actions."""

from abc import ABC, abstractmethod
import inspect
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from typing import Optional, Dict, Any, Type, List, Tuple


# ===================== Quaternion SLERP utilities =====================


def quaternion_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Return the shortest rotation angle in radians for two quaternions.

    Both inputs must use the same component order. Normalize without changing
    the inputs, and account for q/-q representing the same rotation. The
    chord-based atan2 formula is stable near both zero and pi.
    """
    quats = np.asarray([q0, q1], dtype=np.float64)
    if quats.shape != (2, 4) or not np.all(np.isfinite(quats)):
        raise ValueError("Rotation jump check requires two finite 4D quaternions")
    scales = np.max(np.abs(quats), axis=1, keepdims=True)
    if np.any(scales == 0.0):
        raise ValueError("Rotation jump check received a zero-norm quaternion")
    quats = quats / scales
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    if np.dot(quats[0], quats[1]) < 0.0:
        quats[1] *= -1.0
    return float(4.0 * np.arctan2(
        np.linalg.norm(quats[1] - quats[0]),
        np.linalg.norm(quats[1] + quats[0]),
    ))


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Interpolate between two xyzw quaternions along the shortest rotation arc.

    The interpolation parameter t ranges from 0 to 1. For nearly coincident
    orientations, normalized linear interpolation avoids division by a small
    sin(theta). The result is a four-component unit quaternion.
    """
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = np.dot(q0, q1)

    if dot < 0.0:
        q1 = -q1
        dot = -dot

    dot = np.clip(dot, -1.0, 1.0)

    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / (np.linalg.norm(result) + 1e-12)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    a = np.sin((1.0 - t) * theta) / sin_theta
    b = np.sin(t * theta) / sin_theta
    result = a * q0 + b * q1
    return result / (np.linalg.norm(result) + 1e-12)


def _slerp_sequence(q0: np.ndarray, q1: np.ndarray, n_steps: int) -> np.ndarray:
    """Return n_steps equally spaced SLERP samples between two xyzw quaternions.

    The (n_steps, 4) array samples t in (0, 1], including the target
    orientation. The executor has already sent the starting orientation.
    """
    if n_steps <= 0:
        return np.empty((0, 4), dtype=np.float64)
    ts = np.linspace(0, 1, n_steps + 1)[1:]
    return np.stack([_slerp(q0, q1, t) for t in ts], axis=0)


# Public aliases used by the executor and other callers.
slerp = _slerp
slerp_sequence = _slerp_sequence


def _resolve_steps(default_steps: int, num_steps: Optional[int] = None) -> int:
    steps = default_steps if num_steps is None else int(num_steps)
    return max(1, steps)


class Interpolator(ABC):
    @abstractmethod
    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Return the interpolated samples between two actions."""
        raise NotImplementedError

class LinearInterpolation(Interpolator):
    """Interpolate linearly between actions using per-joint step limits."""

    def __init__(self, arm_steps_length: list, publish_rate: int = 1000, action_rate: int = 0):
        """Configure the per-joint step limits.

        Args:
            arm_steps_length: Seven step limits for one arm.
            publish_rate: Command publishing frequency in Hz (default 1000).
        """
        self.arm_steps_length = np.array(arm_steps_length)
        self.publish_rate = publish_rate

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Interpolate from the previous action to the current target.

        Both actions have shape (7,) or (14,). The result contains one action
        per row and has shape (N, 7) or (N, 14), respectively.
        """
        prev_action = np.array(prev_action)
        cur_action = np.array(cur_action)

        # Both actions must use the same layout.
        if prev_action.shape != cur_action.shape:
            raise ValueError(f"Action shape mismatch: {prev_action.shape} vs {cur_action.shape}")

        # Repeat the per-arm step limits for the dual-arm layout.
        if len(prev_action) == 7:
            steps = np.array(list(self.arm_steps_length) + list(self.arm_steps_length))
        elif len(prev_action) == 14:
            steps = np.array(list(self.arm_steps_length) + list(self.arm_steps_length))
        else:
            raise ValueError(f"Unsupported action dimension: {len(prev_action)}")

        diff = np.abs(cur_action - prev_action)
        step = np.ceil(diff / steps).astype(int)
        max_step = _resolve_steps(int(np.max(step)), num_steps)

        if max_step <= 1:
            return cur_action[np.newaxis, :]

        new_actions = np.linspace(prev_action, cur_action, max_step + 1)
        return new_actions[1:]

class IDMInterpolation(Interpolator):
    """IDM-style linear interpolation with independent joint speeds.

    Each joint reaches its target according to its own speed factor.
    """

    def __init__(self, arm_steps_length: list, publish_rate: int = 1000):
        """Configure the per-joint step limits.

        Args:
            arm_steps_length: Seven step limits for one arm.
            publish_rate: Command publishing frequency in Hz (default 1000).
        """
        self.arm_steps_length = np.array(arm_steps_length)
        self.publish_rate = publish_rate

        # Per-joint speed multipliers for the dual-arm layout (14 channels).
        self.speed_factors_14 = np.array([
            1, 1, 1, 1, 1, 1, 1.0,  # Left Arm: joints 1-6 + gripper
            1, 1, 1, 1, 1, 1, 1.0   # Right Arm: joints 1-6 + gripper
        ], dtype=np.float64)

        # Speed multipliers for the single-arm layout (7 channels).
        self.speed_factors_7 = np.array([
            1, 1, 1, 1, 1, 1, 1.0   # Arm: joints 1-6 + gripper
        ], dtype=np.float64)

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Interpolate each joint with its own speed factor."""
        prev_action = np.array(prev_action, dtype=np.float64)
        cur_action = np.array(cur_action, dtype=np.float64)

        # Check the action shapes before selecting the joint layout.
        if prev_action.shape != cur_action.shape:
            raise ValueError(f"Action shape mismatch: {prev_action.shape} vs {cur_action.shape}")

        dim = len(prev_action)
        if dim == 7:
            speed_factors = self.speed_factors_7
            base_steps = self.arm_steps_length.astype(np.float64)
        elif dim == 14:
            speed_factors = self.speed_factors_14
            # Apply the same per-arm step limits to both arms.
            base_steps = np.concatenate([self.arm_steps_length, self.arm_steps_length]).astype(np.float64)
        else:
            raise ValueError(f"Unsupported action dimension: {dim}")

        diff = cur_action - prev_action

        # Scale the maximum joint displacement per step by each speed factor.
        if len(base_steps) == len(speed_factors):
            max_step_dist = base_steps * speed_factors
        else:
            max_step_dist = base_steps * 1.0

        # Compute the required step count for each joint independently.
        with np.errstate(divide='ignore', invalid='ignore'):
            required_steps = np.abs(diff) / max_step_dist
        required_steps[~np.isfinite(required_steps)] = 0

        # Round up to a whole number of steps.
        per_joint_steps = np.ceil(required_steps).astype(int)
        per_joint_steps = np.maximum(1, per_joint_steps)

        # The slowest joint sets the duration unless num_steps specifies a shared step count.
        if num_steps is None:
            total_steps = _resolve_steps(int(np.max(per_joint_steps)), None)
        else:
            total_steps = _resolve_steps(int(np.max(per_joint_steps)), num_steps)
            per_joint_steps = np.where(np.abs(diff) > 0, total_steps, 1)

        if total_steps <= 1:
            return cur_action[np.newaxis, :]

        # Build the trajectory from independently timed joint motions.
        interpolated = []
        current = prev_action.copy()

        # Compute each joint increment.
        increments = np.zeros_like(diff)
        mask = per_joint_steps > 0
        increments[mask] = diff[mask] / per_joint_steps[mask]

        for i in range(total_steps):
            # Advance the joints that still have steps remaining.
            active_mask = (i < per_joint_steps)

            current[active_mask] += increments[active_mask]

            # Snap each joint to its target on its last step.
            finished_mask = (i == per_joint_steps - 1)
            if np.any(finished_mask):
                current[finished_mask] = cur_action[finished_mask]

            interpolated.append(current.copy())

        # Use the exact target for the final sample.
        interpolated[-1] = cur_action

        return np.array(interpolated)


class TimeBasedInterpolation(Interpolator):
    """Use a fixed number of linear interpolation steps between commands.

    All displacements take the same planned duration, which preserves timing
    when replaying fast trajectories.
    """
    def __init__(self, publish_rate: int, action_rate: int):
        """Configure the control and action rates.

        Args:
            publish_rate: Low-level control frequency in Hz, e.g. 1000.
            action_rate: Frequency of incoming commands in Hz, e.g. 30.
        """
        self.publish_rate = publish_rate
        self.action_rate = action_rate
        # Determine how many control samples fit in one action interval.
        self.steps = int(publish_rate / action_rate)
        if self.steps < 1:
            self.steps = 1

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a linear trajectory with a fixed number of samples."""
        prev_action = np.array(prev_action)
        cur_action = np.array(cur_action)

        if prev_action.shape != cur_action.shape:
             raise ValueError(f"Action shape mismatch: {prev_action.shape} vs {cur_action.shape}")

        steps = _resolve_steps(self.steps, num_steps)
        # Generate the requested number of samples.
        # Drop the first linspace sample because the executor already sent prev_action.
        new_actions = np.linspace(prev_action, cur_action, steps + 1)
        return new_actions[1:]


class PolynomialInterpolation(Interpolator):
    """Interpolate between actions with cubic polynomials.

    Each segment inherits the preceding endpoint velocity to keep velocity
    continuous at waypoint boundaries.
    """
    def __init__(self, publish_rate: int, action_rate: int):
        """Set the control and action rates.

        Args:
            publish_rate: Low-level control frequency in Hz.
            action_rate: Frequency of incoming action commands in Hz.
        """
        self.publish_rate = publish_rate
        self.action_rate = action_rate
        self.steps = int(publish_rate / action_rate)
        if self.steps < 1:
            self.steps = 1

        # Carry the endpoint velocity forward to the next segment.
        self.last_velocity = None

    def reset(self):
        """Clear the endpoint velocity from the previous segment."""
        self.last_velocity = None

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        end_velocity: Optional[np.ndarray] = None,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Generate a cubic trajectory between two actions.

        Args:
            prev_action: The previous action.
            cur_action: The current target.
            end_velocity: Desired endpoint velocity, defaulting to the mean
                velocity over the segment. Specify zero for a planned stop at
                the end of a chunk.
        """
        prev_action = np.array(prev_action, dtype=np.float64)
        cur_action = np.array(cur_action, dtype=np.float64)

        if prev_action.shape != cur_action.shape:
             raise ValueError(f"Action shape mismatch: {prev_action.shape} vs {cur_action.shape}")

        # Start the first segment at rest.
        if self.last_velocity is None:
            self.last_velocity = np.zeros_like(prev_action)

        # Sample times for the current segment.
        steps = _resolve_steps(self.steps, num_steps)
        T = steps / self.publish_rate  # Segment duration in seconds.
        t = np.linspace(0, T, steps + 1)[1:]  # Sample times in (0, T].

        # Initial position and velocity, and target position.
        x0 = prev_action
        v0 = self.last_velocity
        x1 = cur_action

        # Set the endpoint velocity.
        if end_velocity is not None:
            v1 = end_velocity
        else:
            # Use the segment mean velocity to seed the next segment.
            # Matching endpoint velocities give linear motion at constant speed.
            v1 = (x1 - x0) / T
        # Cubic coefficients from the endpoint positions and velocities.
        # f(t) = a*t^3 + b*t^2 + c*t + d
        # d = x0
        # c = v0
        # a = (2*(x0-x1) + T*(v0+v1)) / T^3
        # b = (3*(x1-x0) - T*(2*v0+v1)) / T^2

        d = x0
        c = v0
        a = (2 * (x0 - x1) + T * (v0 + v1)) / (T ** 3)
        b = (3 * (x1 - x0) - T * (2 * v0 + v1)) / (T ** 2)

        # Evaluate the trajectory for all joints.
        # Broadcast the time column (steps, 1) against the per-joint coefficients.
        t_col = t[:, np.newaxis]

        new_actions = (a * (t_col ** 3) +
                       b * (t_col ** 2) +
                       c * t_col +
                       d)

        # Save the endpoint velocity for the next segment.
        # v(t) = 3*a*t^2 + 2*b*t + c
        self.last_velocity = (3 * a * (T ** 2) +
                              2 * b * T +
                              c)

        return new_actions


class MinimumJerkInterpolation(Interpolator):
    """Generate a minimum-jerk trajectory between two actions.

    A quintic polynomial gives zero velocity and acceleration at both
    endpoints. When segments are chained, motion stops at each waypoint.
    """
    def __init__(self, publish_rate: int, action_rate: int):
        """Set the control and action rates.

        Args:
            publish_rate: Low-level control frequency in Hz.
            action_rate: Frequency of incoming action commands in Hz.
        """
        self.publish_rate = publish_rate
        self.action_rate = action_rate
        self.steps = int(publish_rate / action_rate)
        if self.steps < 1:
            self.steps = 1

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Generate the minimum-jerk trajectory between the two actions."""
        prev_action = np.array(prev_action, dtype=np.float64)
        cur_action = np.array(cur_action, dtype=np.float64)

        if prev_action.shape != cur_action.shape:
             raise ValueError(f"Action shape mismatch: {prev_action.shape} vs {cur_action.shape}")

        steps = _resolve_steps(self.steps, num_steps)
        # Normalized sample times in (0, 1].
        t = np.linspace(0, 1, steps + 1)[1:]
        t_col = t[:, np.newaxis]

        # Quintic minimum-jerk profile with zero endpoint velocities and accelerations.
        # r(t) = x0 + (xf - x0) * (10t^3 - 15t^4 + 6t^5)

        dist = cur_action - prev_action
        poly = 10 * (t_col ** 3) - 15 * (t_col ** 4) + 6 * (t_col ** 5)

        new_actions = prev_action + dist * poly

        return new_actions


class EefInterpolation(PolynomialInterpolation):
    """Interpolate EEF positions, head and gripper channels with cubics and rotations with SLERP.

    PolynomialInterpolation produces an (N, D) trajectory. Quaternion
    columns identified by quat_segments are then filled with SLERP samples.
    The caller supplies these segments, usually from the action layout.
    """

    def __init__(
        self,
        publish_rate: int,
        action_rate: int,
        quat_segments: List[Tuple[int, int]],
    ):
        """Configure the rates and quaternion columns for EEF interpolation.

        Args:
            publish_rate: Low-level control frequency in Hz.
            action_rate: Frequency of incoming action commands in Hz.
            quat_segments: List of (start_index, length) pairs from the action
                layout identifying the four columns of each quaternion.
        """
        super().__init__(publish_rate=publish_rate, action_rate=action_rate)
        if not quat_segments:
            raise ValueError(
                "EefInterpolation requires a non-empty quat_segments list; "
                "executors should derive it from their action layout and pass "
                "it through the interpolation config."
            )
        self.quat_segments: List[Tuple[int, int]] = [tuple(s) for s in quat_segments]

    def interpolate(
        self,
        prev_action: np.ndarray,
        cur_action: np.ndarray,
        end_velocity: Optional[np.ndarray] = None,
        num_steps: Optional[int] = None,
    ) -> np.ndarray:
        """Return an (N, D) trajectory combining scalar cubics and quaternion SLERP.

        Args:
            prev_action: Previous action of shape (D,).
            cur_action: Target action of shape (D,).
            end_velocity: Endpoint velocity passed to PolynomialInterpolation.
        """
        steps = super().interpolate(prev_action, cur_action, end_velocity=end_velocity, num_steps=num_steps)
        n_steps = len(steps)
        if n_steps == 0:
            return steps

        prev_arr = np.asarray(prev_action, dtype=np.float64)
        cur_arr = np.asarray(cur_action, dtype=np.float64)

        for qstart, qlen in self.quat_segments:
            q0 = prev_arr[qstart: qstart + qlen]
            q1 = cur_arr[qstart: qstart + qlen]
            steps[:, qstart: qstart + qlen] = _slerp_sequence(q0, q1, n_steps)

        return steps


class EefCubicRotationInterpolation(EefInterpolation):
    """Existing scalar cubic interpolation plus C1 orientation interpolation.

    Quaternion segments use xyzw. With R(t) = R0 Exp(r(t)), a cubic r(t)
    inherits the previous endpoint's body angular velocity. Its endpoint
    derivative is phi/T, parallel to phi = Log(R0^-1 R1), so the endpoint
    body angular velocity is also phi/T and can seed the next segment.
    stop_at_end=True instead sets the endpoint angular velocity to zero.

    C1 applies to uninterrupted segment boundaries and explicitly planned
    stops, not pauses or unexpected buffer exhaustion. This is not an acceleration limit or a shortest-path guarantee:
    inherited angular velocity can cause an excursion, like the scalar cubic.
    """

    def __init__(self, publish_rate: int, action_rate: int,
                 quat_segments: List[Tuple[int, int]]):
        if not all(np.isfinite(rate) and rate > 0 for rate in (publish_rate, action_rate)):
            raise ValueError("Interpolation rates must be finite and positive")
        super().__init__(publish_rate, action_rate, quat_segments)
        indices = [i for start, length in self.quat_segments for i in range(start, start + length)]
        if (any(start < 0 or length != 4 for start, length in self.quat_segments)
                or len(set(indices)) != len(indices)):
            raise ValueError("Cubic rotation interpolation requires disjoint 4D quat_segments")
        self._quat_indices = np.asarray(indices, dtype=np.intp).reshape(-1, 4)
        self.reset_rotation()

    def reset_rotation(self):
        """Forget orientation history without changing scalar last_velocity."""
        self.last_angular_velocity: Optional[np.ndarray] = None
        self._last_rotation_targets: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self.reset_rotation()

    def _rotation_segment(self, prev_action, cur_action, num_steps, stop_at_end=False):
        """Compute a segment and its endpoint state without mutating history."""
        prev = np.asarray(prev_action, dtype=np.float64)
        target = np.asarray(cur_action, dtype=np.float64)
        if (prev.ndim != 1 or prev.shape != target.shape
                or not np.all(np.isfinite(prev)) or not np.all(np.isfinite(target))):
            raise ValueError("Cubic rotation interpolation requires matching finite action vectors")
        if np.max(self._quat_indices) >= len(prev):
            raise ValueError("Quaternion segment exceeds action dimension")
        quats = np.stack((prev[self._quat_indices], target[self._quat_indices]))
        scales = np.max(np.abs(quats), axis=-1, keepdims=True)
        if np.any(scales == 0.0):
            raise ValueError("Cubic rotation interpolation received a zero-norm quaternion")
        quats = quats / scales
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
        starts, targets = quats

        steps = _resolve_steps(self.steps, num_steps)
        duration = steps / self.publish_rate
        start_rotations = Rotation.from_quat(starts)
        phi = (start_rotations.inv() * Rotation.from_quat(targets)).as_rotvec()
        end_omega = np.zeros_like(phi) if stop_at_end else phi / duration
        start_omega = np.zeros_like(end_omega)
        if self._last_rotation_targets is not None:
            for i, start in enumerate(starts):
                # A changed anchor means the previously generated end was not
                # reached. Do not reuse its as-yet-unexecuted endpoint velocity.
                if quaternion_angle(self._last_rotation_targets[i], start) <= 1e-9:
                    start_omega[i] = self.last_angular_velocity[i]

        u = (np.arange(1, steps + 1, dtype=np.float64) / steps)[:, None, None]
        # Hermite: r(0)=0, r(T)=phi, r'(0)=start_omega, r'(T)=phi/T.
        rotvecs = (2 * u ** 2 - u ** 3) * phi + u * (1 - u) ** 2 * duration * start_omega
        if stop_at_end:
            # Hermite with r'(T)=0: decelerate only the explicitly final segment.
            rotvecs = (3 * u ** 2 - 2 * u ** 3) * phi + u * (1 - u) ** 2 * duration * start_omega
        samples = np.empty((steps, len(starts), 4), dtype=np.float64)
        for i, start_rotation in enumerate(start_rotations):
            samples[:, i] = (start_rotation * Rotation.from_rotvec(rotvecs[:, i])).as_quat()
        samples[-1] = targets
        predecessors = np.concatenate((starts[None], samples[:-1]), axis=0)
        signs = np.where(np.sum(predecessors * samples, axis=-1) < 0.0, -1.0, 1.0)
        samples *= np.cumprod(signs, axis=0)[..., None]
        return samples, end_omega, samples[-1].copy()

    def interpolate_rotations(self, prev_action, cur_action, num_steps=None, *, stop_at_end=False):
        """Return (steps, quaternion_segments, 4) without changing scalar state.

        Used to restart only the orientation of a paused dense segment.
        stop_at_end retains a final segment's zero terminal angular velocity.
        """
        samples, end_omega, targets = self._rotation_segment(
            prev_action, cur_action, num_steps, stop_at_end=stop_at_end,
        )
        self.last_angular_velocity = end_omega
        self._last_rotation_targets = targets
        return samples

    def interpolate(self, prev_action, cur_action, end_velocity=None, num_steps=None, *, stop_at_end=False):
        """Optionally end at zero angular velocity; scalar end_velocity is unchanged."""
        rotations, end_omega, targets = self._rotation_segment(
            prev_action, cur_action, num_steps, stop_at_end=stop_at_end,
        )
        if end_velocity is not None:
            end_velocity = np.asarray(end_velocity, dtype=np.float64)
            if end_velocity.shape != np.shape(prev_action) or not np.all(np.isfinite(end_velocity)):
                raise ValueError("end_velocity must match the finite action vector")
        # Call the original scalar algorithm unchanged; avoid computing SLERP
        # samples that would immediately be overwritten by the rotation cubic.
        samples = PolynomialInterpolation.interpolate(
            self, prev_action, cur_action, end_velocity=end_velocity, num_steps=len(rotations),
        )
        samples[:, self._quat_indices] = rotations
        self.last_angular_velocity = end_omega
        self._last_rotation_targets = targets
        return samples


# ===================== Interpolator factory =====================


def build_interpolator_from_config(
    config: Dict[str, Any],
    *,
    default_class: str = "PolynomialInterpolation",
) -> Interpolator:
    """Build an interpolator from the action.interpolation configuration.

    The optional class key names an interpolator in this module. When it
    is absent, default_class selects the implementation. Remaining keys are
    passed as keyword arguments supported by that class's constructor.

    Example:
        interp_cfg = cfg["action"].get("interpolation", {})
        interpolator = build_interpolator_from_config(interp_cfg)
    """
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError(f"interpolation config must be a dict, got {type(config)}")

    class_name = config.get("class", default_class)
    if not isinstance(class_name, str):
        raise TypeError(f"interpolation.class must be a string, got {type(class_name)}")

    # Resolve the class name in this module.
    module = sys.modules[__name__]
    cls = getattr(module, class_name, None)
    if cls is None or not isinstance(cls, type):
        raise ValueError(
            f"Unknown interpolation class '{class_name}'. "
            "Make sure the class is defined in utils.interpolation "
            "and the name in config matches exactly."
        )

    # Use the constructor signature to filter options shared by multiple configurations.
    # For example, a config can contain both action_rate and arm_steps_length.
    kwargs = {k: v for k, v in config.items() if k != "class"}

    sig = inspect.signature(cls.__init__)
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )
    if not has_var_keyword:
        valid_params = {
            name for name, p in sig.parameters.items()
            if name != "self"
        }
        ignored = set(kwargs) - valid_params
        if ignored:
            import logging as _logging
            _logging.getLogger(__name__).debug(
                "Interpolation class '%s' ignoring unused config keys: %s",
                class_name, ignored,
            )
        kwargs = {k: v for k, v in kwargs.items() if k in valid_params}

    return cls(**kwargs)
